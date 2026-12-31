"""Injection at the policy boundary. No writes to the robot or critic."""
from dataclasses import dataclass
import math
import torch

DT = .02
DROPS = (1, 2, 3, 4, 6, 10)
TAUS = (20, 40, 80, 160, 320)
KINDS = ("izh", "phase", "gru", "snn")
WARMUP = 50  # fixed neutral policy ticks for matched controllers


@dataclass(frozen=True)
class Case:
    name: str
    hold: int = 0
    tau_ms: int = 0
    kick: bool = False


def cases(profile):
    bank = [Case("clean"), *(Case(f"hold{m}", hold=m) for m in DROPS)]
    if profile == "smoke":
        return [bank[0], bank[4], Case("ou80", tau_ms=80)]
    if profile == "primary":
        return bank
    bank += [Case(f"ou{t}", tau_ms=t) for t in TAUS]
    bank += [Case("kick", kick=True), Case("kick_hold4", hold=4, kick=True)]
    if profile == "pilot":
        return bank
    if profile == "stress":
        return bank + [Case(s) for s in ("white", "bias", "drift", "impulse", "encoder",
                                          "quantize", "tilt", "delay3", "freeze", "transient")]
    raise ValueError(f"Unknown profile {profile}")


def starts(n, seed, profile, device):
    cases(profile)
    if type(n) is not int or n < 1:
        raise ValueError("Invalid batch size")
    # Draw independently from all simulator / policy random streams.
    rng = torch.Generator(device="cpu").manual_seed(seed + 903)
    if profile == "primary":
        return torch.randint(250, 1001, (n,), generator=rng).to(device)
    return torch.full((n,), 60 if profile == "smoke" else 300, device=device, dtype=torch.long)


class SensorStream:
    """Input is [omega_b, gravity_b, q-q0, dq] in rad/s, unit, rad, rad/s.

    Step k means the measurement immediately BEFORE action k. Reset starts
    at k=0 and is sampled exactly once. Eval holds are [start,start+m).
    The training mixture assigns each episode clean/hold/OU/hold+OU.
    """
    def __init__(self, case, start, seed, robust=False):
        if start.ndim != 1 or start.dtype != torch.long or not len(start) or (start < 1).any():
            raise ValueError("A valid past packet is required")
        if case not in cases("stress") or (robust and case != Case("clean")):
            raise ValueError("Training randomization cannot be stacked with evaluation faults")
        if case.name == "delay3" and (start < 3).any():
            raise ValueError("Three prior packets required")
        self.case, self.robust = case, robust
        self.n, self.device = len(start), start.device
        self.k = torch.zeros_like(start)
        self.start = start.clone()
        self.m = torch.full_like(start, case.hold)
        self.noise = torch.full_like(start, bool(case.tau_ms), dtype=torch.bool)
        self.rho = math.exp(-20 / (case.tau_ms or 80))
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 431)
        self.plan = torch.Generator(device=self.device).manual_seed(seed + 729)
        self.last = torch.zeros(self.n, 30, device=self.device)
        self.z = self.last[:, :3].clone()
        self.bias = torch.zeros_like(self.z)
        self.delay = self.last.repeat(3, 1, 1) if case.name == "delay3" else None
        self.age = torch.zeros_like(start)
        self.options = start.new_tensor(DROPS)
        self.reset(torch.ones_like(start, dtype=torch.bool))

    def reset(self, done):
        if done.shape != self.k.shape or done.dtype != torch.bool:
            raise ValueError("reset mask must be bool [N]")
        self.k.masked_fill_(done, 0)
        self.age.masked_fill_(done, 0)
        self.last.masked_fill_(done[:, None], 0.)
        if self.delay is not None:
            self.delay.masked_fill_(done[None, :, None], 0.)
        self.z.masked_fill_(done[:, None], 0.)
        self.bias.masked_fill_(done[:, None], 0.)
        if self.robust:
            # One burst, between 2 and 15 s. No censoring via episode_length_buf.
            def draw(low, high):
                return torch.randint(low, high, (self.n,), generator=self.plan, device=self.device)
            family = draw(0, 4)
            self.start = torch.where(done, draw(100, 751), self.start)
            self.m = torch.where(done, self.options[draw(0, len(DROPS))] * (family % 2), self.m)
            self.noise = torch.where(done, family >= 2, self.noise)

    def sample(self, clean):
        if clean.shape != self.last.shape or clean.dtype != self.last.dtype or clean.device != self.device:
            raise ValueError("Expected float32 [N,30] on the stream device")
        name, k = self.case.name, self.k
        elapsed = k - self.start
        active = elapsed >= 0
        y = clean.clone()
        if self.robust or self.case.tau_ms or name in ("white", "drift"):
            xi = torch.randn(self.n, 3, generator=self.generator, device=self.device)
            if name == "white":
                y[:, :3] += .03 * xi * active[:, None]
            elif name == "drift":
                self.bias += active[:, None] * (.01 * math.sqrt(DT)) * xi
                y[:, :3] += self.bias
            else:
                r = self.rho
                self.z = torch.where((k == 0)[:, None], xi,
                                     r * self.z + math.sqrt(1 - r*r) * xi)
                y[:, :3] += .03 * self.z * (self.noise & (active | self.robust))[:, None]
        elif name == "bias":
            y[:, 0] += .08 * active
        elif name == "impulse":
            y[:, 0] += 3. * (elapsed == 0)
        elif name == "encoder":
            y[:, 6] += .08 * active
        elif name == "quantize":
            y[:, 6:18] = torch.where(active[:, None], .01 * torch.round(y[:, 6:18] / .01),
                                     y[:, 6:18])
        elif name == "tilt":
            c, s = math.cos(.08), math.sin(.08)
            y[:, 4] = torch.where(active, c*clean[:, 4]-s*clean[:, 5], clean[:, 4])
            y[:, 5] = torch.where(active, s*clean[:, 4]+c*clean[:, 5], clean[:, 5])
        elif name == "transient":
            # Digital sensor-word upset proxy. No particle, flux or dose model.
            bits = y[:, 0].contiguous().view(torch.int32)
            y[:, 0] = (bits ^ ((elapsed == 0).int() << 31)).view(torch.float32)
        hold = active & ((elapsed < self.m) | (name == "freeze"))
        self.age = torch.where(hold, self.age + 1, 0)
        if self.delay is not None:
            y = torch.where((active & (k >= 3))[:, None], self.delay[0], y)
            self.delay = torch.cat((self.delay[1:], clean.unsqueeze(0)), dim=0)
            self.age = 3 * (active & (k >= 3)).long()
        self.last = torch.where(hold[:, None], self.last, y)
        self.k = k + 1
        return self.last.clone()


def observation45(packet, command, previous):
    if packet.shape != (len(packet), 30) or command.shape != (len(packet), 3) or previous.shape != (len(packet), 12):
        raise ValueError("Mismatched policy inputs")
    return torch.cat((.25 * packet[:, :3], packet[:, 3:6], command, packet[:, 6:18],
                      .05 * packet[:, 18:30], previous), -1)


def tonic_observation(obs, stream):
    """Keep 88 channels. Preserve contacts, command, local actions and CPG."""
    policy = obs["policy"]
    if policy.shape != (stream.n, 88) or "critic" not in obs or obs["critic"].shape != policy.shape:
        raise ValueError("Expected INTELS tonic policy 88")
    result = obs.clone() if hasattr(obs, "clone") else obs.copy()
    result["policy"] = torch.cat((stream.sample(policy[:, :30]), policy[:, 30:]), -1)
    return result
