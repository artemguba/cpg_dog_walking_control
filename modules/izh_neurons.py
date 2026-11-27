"""Batched conductance-coupled Izhikevich half-centres.

All neural times are milliseconds.  This is a new research adaptation, not
the oscillator from visual_postural_cpgrl and not a trained robot controller.
The readout estimates phase from observed burst onsets.  It never substitutes
an imposed sinusoidal oscillator when the neural network is silent.
"""
from dataclasses import dataclass
import math

import torch


@dataclass
class IzhConfig:
    topology: str = "full"
    coupling_strength: float = 0.10
    mutual_inhibition: float = 1.0
    a: float = 0.005
    b: float = 0.2
    c: float = -50.0
    d: float = 2.0
    threshold: float = 30.0
    tau_syn_ms: float = 20.0
    e_inh: float = -80.0
    current_gain: float = 5.0 / (math.tau * 3.0)
    burst_gap_ms: float = 40.0
    phase_timeout_cycles: float = 1.5
    seed: int = 0

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in ("coupling_strength", "mutual_inhibition", "d", "current_gain"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("a", "tau_syn_ms", "burst_gap_ms", "phase_timeout_cycles"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.c >= self.threshold:
            raise ValueError("reset voltage must be below the spike threshold")


def module_adjacency(topology, *, device="cpu", dtype=torch.float32):
    """Undirected module graph in the FL, FR, RL, RR order."""
    names = {"P4": "chain", "C4": "ring", "K1,3": "star", "K4": "full"}
    topology = names.get(topology, topology)
    edges = {
        "none": [],
        "chain": [(0, 1), (1, 3), (3, 2)],
        "ring": [(0, 1), (1, 3), (3, 2), (2, 0)],
        "star": [(0, 1), (0, 2), (0, 3)],
        "full": [(i, j) for i in range(4) for j in range(i + 1, 4)],
    }
    if topology not in edges:
        raise ValueError(f"unknown topology {topology!r}")
    a = torch.zeros((4, 4), device=device, dtype=dtype)
    for i, j in edges[topology]:
        a[i, j] = a[j, i] = 1.0
    return a


class IzhNeuralCore:
    """Two intrinsically bursting neurons per module, eight neurons total.

    State equations are dv/dt = .04*v² + 5*v + 140 - u + I - g*(v-Einh),
    du/dt = a*(b*v-u); g decays exponentially.  Threshold crossings reset
    v to c and increment u by d.  Heun integrates v/u; conductance decay is
    exact.  Threshold detection/reset occurs at the substep endpoint, so h
    refinement remains necessary.  There is no h-dependent impulse scaling.

    The caller owns the delivery clock: integrate emits events, and deliver
    applies their counts later.  Every synapse, including each local half-
    centre synapse, uses that delivery clock.  Tensor dt may differ by env;
    the scheduler must supply finite, nonnegative values, with zero for idle
    environments.  No host synchronization is performed per neural step.
    """
    neurons_per_module = 2
    num_modules = 4
    num_neurons = 8

    def __init__(self, config=None, num_envs=1, device="cpu", dtype=torch.float32):
        self.cfg = config or IzhConfig()
        if not isinstance(self.cfg, IzhConfig):
            raise TypeError("config must be IzhConfig")
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.num_envs, self.device, self.dtype = num_envs, torch.device(device), dtype
        self.adjacency = module_adjacency(self.cfg.topology, device=self.device, dtype=dtype)
        self.weights = self._build_weights()
        shape = (num_envs, 8)
        self.v = torch.empty(shape, device=self.device, dtype=dtype)
        self.u = torch.empty_like(self.v)
        self.syn = torch.zeros_like(self.v)
        self.spike_trace = torch.zeros_like(self.v)
        self.current = torch.zeros((num_envs, 4), device=self.device, dtype=dtype)
        self.time_ms = torch.zeros(num_envs, device=self.device, dtype=torch.float64)
        self.last_spike_ms = torch.full(shape, -torch.inf, device=self.device, dtype=torch.float64)
        self.last_onset_ms = torch.full((num_envs, 4), -torch.inf, device=self.device, dtype=torch.float64)
        self.period_ms = torch.full_like(self.last_onset_ms, torch.nan)
        self.spike_count = torch.zeros(shape, device=self.device, dtype=torch.int64)
        self.burst_count = torch.zeros((num_envs, 4), device=self.device, dtype=torch.int64)
        self.numerical_failure = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.cfg.seed)
        self.reset(torch.arange(num_envs, device=self.device))

    def _build_weights(self):
        # Positive entries are inhibitory conductance pulses [target, source].
        # A-cell trot targets are FL/RR in one group, FR/RL in the other.
        # Same-group edges inhibit the other cell; opposite-group edges
        # inhibit the corresponding cell.  Uniform same-cell inhibition
        # would frustrate a prescribed two-group gait on K4.
        w = torch.zeros((8, 8), device=self.device, dtype=self.dtype)
        targets = (0, 1, 1, 0)
        for i in range(4):
            w[2*i, 2*i+1] = self.cfg.mutual_inhibition
            w[2*i+1, 2*i] = self.cfg.mutual_inhibition
            degree = self.adjacency[i].sum()
            for j in range(4):
                # Construction happens once; Python branching is not in the
                # simulation loop.  The matrix is tiny even on a GPU.
                if self.adjacency[i, j] != 0:
                    opposite = targets[i] != targets[j]
                    gain = self.cfg.coupling_strength / degree
                    w[2*i, 2*j + (0 if opposite else 1)] = gain
                    w[2*i+1, 2*j + (1 if opposite else 0)] = gain
        return w

    def reset(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return
        # Swap A/B initial states in the opposite trot group.  This seeds a
        # neural initial condition; it does not impose a continuing phase.
        base = torch.tensor([[-65., -64.], [-64., -65.], [-64., -65.], [-65., -64.]],
                            device=self.device, dtype=self.dtype).reshape(8)
        noise = torch.rand((ids.numel(), 4, 1), device=self.device,
                           dtype=self.dtype, generator=self.generator) * .2 - .1
        self.v[ids] = base + noise.expand(-1, -1, 2).reshape(-1, 8)
        self.u[ids] = self.cfg.b * self.v[ids]
        self.syn[ids] = 0
        self.spike_trace[ids] = 0
        self.current[ids] = 0
        self.time_ms[ids] = 0
        self.last_spike_ms[ids] = -torch.inf
        self.last_onset_ms[ids] = -torch.inf
        self.period_ms[ids] = torch.nan
        self.spike_count[ids] = 0
        self.burst_count[ids] = 0
        self.numerical_failure[ids] = False

    def set_omega(self, omega):
        """Map a nonnegative policy frequency parameter to tonic current.

        This is a declared linear current gain, not a claim that the measured
        burst frequency equals omega/(2*pi).  The nonlinear network requires
        calibration and a newly trained policy.  Zero command removes drive.
        """
        omega = torch.as_tensor(omega, device=self.device, dtype=self.dtype)
        if omega.shape != (self.num_envs, 4):
            raise ValueError("omega must have shape (num_envs, 4)")
        self.current = torch.clamp(omega, min=0) * self.cfg.current_gain

    @torch.no_grad()
    def integrate(self, dt_ms):
        if isinstance(dt_ms, (int, float)):
            if not math.isfinite(dt_ms) or dt_ms < 0:
                raise ValueError("dt_ms must be finite and nonnegative")
            dt = torch.full((self.num_envs,), dt_ms, device=self.device, dtype=torch.float64)
        else:
            dt = torch.as_tensor(dt_ms, device=self.device, dtype=torch.float64)
            if dt.shape != (self.num_envs,):
                raise ValueError("dt_ms tensor must have shape (num_envs,)")
        h = dt.to(self.dtype).unsqueeze(1)
        active = (dt > 0).unsqueeze(1)
        mid_g = self.syn * torch.exp(-h / (2 * self.cfg.tau_syn_ms))
        drive = self.current.repeat_interleave(2, dim=1)
        f = .04 * self.v.square() + 5 * self.v + 140 - self.u + drive - mid_g * (self.v - self.cfg.e_inh)
        fu = self.cfg.a * (self.cfg.b * self.v - self.u)
        pv, pu = self.v + h*f, self.u + h*fu
        f2 = .04 * pv.square() + 5*pv + 140 - pu + drive - mid_g*(pv-self.cfg.e_inh)
        fu2 = self.cfg.a * (self.cfg.b*pv-pu)
        v = self.v + .5*h*(f+f2)
        u = self.u + .5*h*(fu+fu2)
        events = (v >= self.cfg.threshold) & active
        # No current/voltage clamping or silent nan replacement: an unstable
        # h must be observed as a failed numerical trajectory by the harness.
        self.v = torch.where(events, self.cfg.c, v)
        self.u = u + events.to(self.dtype)*self.cfg.d
        self.syn = self.syn * torch.exp(-h/self.cfg.tau_syn_ms)
        self.spike_trace = self.spike_trace*torch.exp(-h/30.) + events.to(self.dtype)
        self.time_ms = self.time_ms + dt
        now = self.time_ms.unsqueeze(1)
        onset = events & ((now-self.last_spike_ms) >= self.cfg.burst_gap_ms)
        a_onset = onset[:, ::2]
        elapsed = now-self.last_onset_ms
        measured = torch.where(torch.isfinite(self.last_onset_ms), elapsed, torch.nan)
        self.period_ms = torch.where(a_onset, measured, self.period_ms)
        self.last_onset_ms = torch.where(a_onset, now, self.last_onset_ms)
        self.last_spike_ms = torch.where(events, now, self.last_spike_ms)
        self.spike_count += events
        self.burst_count += a_onset
        finite = torch.isfinite(self.v).all(1) & torch.isfinite(self.u).all(1) & torch.isfinite(self.syn).all(1)
        self.numerical_failure |= ~finite
        return events

    @torch.no_grad()
    def deliver(self, events):
        """Apply fixed physical conductance jumps for queued spike counts."""
        counts = torch.as_tensor(events, device=self.device, dtype=self.dtype)
        if counts.shape != (self.num_envs, 8):
            raise ValueError("events must have shape (num_envs, 8)")
        self.syn = self.syn + counts @ self.weights.T

    def phase_readout(self):
        """Observed A-cell burst phase, rate, validity; all shape (N, 4).

        At least two burst onsets are required.  Extrapolation from the last
        measured period is capped at one cycle; after timeout it is marked
        invalid.  Thus a missing burst cannot produce indefinitely repeated
        leg trajectories.  The application must handle invalid readout
        explicitly; this module provides no hidden analytic fallback.
        """
        age = self.time_ms.unsqueeze(1)-self.last_onset_ms
        period = self.period_ms
        valid = torch.isfinite(period) & (period > 0) & (age <= self.cfg.phase_timeout_cycles*period)
        valid &= self.current > 0
        finite = torch.isfinite(self.v).all(1) & torch.isfinite(self.u).all(1) & torch.isfinite(self.syn).all(1)
        valid &= (finite & ~self.numerical_failure).unsqueeze(1)
        safe_period = torch.where(torch.isfinite(period) & (period > 0), period, torch.ones_like(period))
        fraction = torch.nan_to_num(age/safe_period, nan=0., posinf=1., neginf=0.).clamp(0., 1.-1e-6)
        theta = (math.tau*fraction).to(self.dtype)
        rate = torch.where(valid & (age < safe_period), math.tau*1000./safe_period, 0.).to(self.dtype)
        return theta, rate, valid

    def readout(self):
        theta, rate, valid = self.phase_readout()
        return {"theta":theta,"theta_dot":rate,"valid":valid,
                "spike_trace":self.spike_trace.reshape(self.num_envs,4,2),
                "period_ms":self.period_ms,"burst_count":self.burst_count,
                "numerical_failure":self.numerical_failure}
