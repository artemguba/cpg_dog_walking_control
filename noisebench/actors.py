"""Matched 45-channel Go2 actors. Outputs are Gaussian means BEFORE the tanh.

The simulator applies 0.5*tanh(sample) to joint offsets in rad, in leg-major
FL, FR, RL, RR order with hip, thigh, calf within each leg. No Isaac imports.
"""
import math

import torch
from torch import nn


def _spike(x):
    """Binary in the forward pass, fast-sigmoid surrogate in the backward pass."""
    surrogate = 0.5 * x / (1.0 + x.abs())
    return (x >= 0).to(x.dtype) + (surrogate - surrogate.detach())


class Actor(nn.Module):
    """All four variants use the same value network, output head and parameter count.

    At 50 Hz the SNN updates three parallel recurrent LIF populations once per
    observation. The CPG variants take externally integrated, autonomous phases.
    No oscillator is generated inside the actor. Its input is [sin(4), cos(4)]
    with a zero pair for an invalid leg. Direct actors never read this argument.
    """

    def __init__(self, kind, hidden=64):
        super().__init__()
        if kind not in ("izh", "phase", "gru", "snn"):
            raise ValueError(f"Unknown actor kind {kind!r}")
        if type(hidden) is not int or hidden < 2:
            raise ValueError("hidden must be an integer >= 2")
        self.kind, self.hidden = kind, hidden
        self.log_std = nn.Parameter(torch.full((12,), math.log(0.35)))
        self.critic = nn.Sequential(nn.Linear(45, hidden), nn.Tanh(),
                                    nn.Linear(hidden, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 1))
        # 12 raw residuals and four bounded per-leg gains, initialized at gain 1.
        self.head = nn.Linear(hidden, 16)
        with torch.no_grad():
            self.head.weight[:12].mul_(0.05)
            self.head.weight[12:].zero_()
            self.head.bias.zero_()

        # Match the three GRU gates (each 45H + H² + 2H) without dummy weights.
        if kind == "gru":
            self.cell = nn.GRUCell(45, hidden)
        elif kind == "snn":
            self.drive = nn.Linear(45, 3 * hidden)
            self.feedback = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(3))
            beta = math.exp(-0.020 / 0.050)
            self.leak_logit = nn.Parameter(torch.full((3, hidden), math.log(beta / (1 - beta))))
            # At rest a constant input below 1-beta cannot cross threshold.
            # Spread biases across that boundary so the initial population is
            # neither silent nor synchronized, even before PPO exploration.
            nn.init.uniform_(self.drive.bias, 0.05, 0.50)
        else:
            # Each block first combines measurements with the previous block's
            # output, then applies its own nonlinear transform. In the first
            # block the phase features are repeated/truncated to hidden size.
            self.drive = nn.ModuleList(nn.Linear(45, hidden) for _ in range(3))
            self.mix = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(3))
            self.register_buffer("phase_index", torch.arange(hidden) % 8)

    def initial(self, n):
        if self.kind == "gru":
            return {"h": self.log_std.new_zeros(n, self.hidden)}
        if self.kind == "snn":
            return {k: self.log_std.new_zeros(n, 3, self.hidden) for k in ("v", "spike")}
        return {}

    @staticmethod
    def reset(state, done):
        """Clear terminated rows and cut their gradients, preserving other rows."""
        if done.ndim != 1 or done.dtype != torch.bool:
            raise ValueError("done must be a boolean vector")
        result = {}
        for key, x in state.items():
            if x.shape[0] != done.shape[0]:
                raise ValueError("State and reset batch sizes differ")
            mask = done.reshape(-1, *([1] * (x.ndim - 1)))
            result[key] = x.masked_fill(mask, 0)
        return result

    @staticmethod
    def rhythm_valid(rhythm):
        if rhythm.ndim != 2 or rhythm.shape[1] != 8:
            raise ValueError("Expected sin(4), cos(4) in a [batch, 8] tensor")
        norms = rhythm[:, :4].square() + rhythm[:, 4:].square()
        return ((norms - 1).abs() <= 1e-3).all(dim=1)

    @staticmethod
    def _prior(rhythm):
        # Linearized sagittal IK around x=0, z=-0.30 m and L=0.213 m.
        # Target x=-0.045*cos(theta), vertical lift=0.035*positive(sin(theta)).
        # Half the negative calf correction compensates thigh flexion. Divide
        # by 0.5 rad for raw policy units (small-offset tanh approximation).
        lift = 0.035 * rhythm[:, :4].relu() / math.sqrt(0.213**2 - 0.15**2)
        thigh = 0.30 * rhythm[:, 4:] + lift
        return torch.stack((torch.zeros_like(lift), thigh, -2 * lift), dim=-1)

    def forward(self, obs45, state, rhythm):
        if obs45.ndim != 2 or obs45.shape[1] != 45:
            raise ValueError("Expected a [batch, 45] policy observation")
        n = len(obs45)
        value = self.critic(obs45).squeeze(-1)
        if self.kind == "gru":
            z = self.cell(obs45, state["h"])
            next_state = {"h": z}
        elif self.kind == "snn":
            if any(state[k].shape != (n, 3, self.hidden) for k in ("v", "spike")):
                raise ValueError("LIF state must be [batch, 3, hidden]")
            recurrent = torch.stack([f(state["spike"][:, i]) for i, f in enumerate(self.feedback)], 1)
            voltage = state["v"] * self.leak_logit.sigmoid()
            voltage = voltage + self.drive(obs45).reshape(n, 3, self.hidden) + recurrent
            spikes = _spike(voltage - 1.0)
            next_state = {"v": voltage * (1.0 - spikes.detach()), "spike": spikes}
            z = spikes.mean(dim=1)
        else:
            if rhythm is None or rhythm.shape != (n, 8):
                raise ValueError("CPG requires one eight-channel phase row per environment")
            valid = self.rhythm_valid(rhythm)
            rhythm = rhythm.masked_fill(~valid[:, None], 0)
            z = rhythm.index_select(1, self.phase_index)
            for drive, mix in zip(self.drive, self.mix):
                z = mix((z + drive(obs45)).tanh()).tanh()
            next_state = {}

        out = self.head(z)
        residual = out[:, :12].reshape(n, 4, 3)
        gain = 1.0 + out[:, 12:].tanh().unsqueeze(-1)
        if self.kind in ("izh", "phase"):
            residual = (residual + self._prior(rhythm)).masked_fill(~valid[:, None, None], 0)
        return (gain * residual).reshape(n, 12), value, next_state
