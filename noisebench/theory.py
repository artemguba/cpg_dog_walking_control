"""N0: linear covariance check. N1: isolated Go2 Izh current perturbations.

For K_i,k = 2*pi/T_i * (t_i^- - t_i^+)/(2*delta) the finite-amplitude
linear predictor of burst advance is K @ error. For stationary OU, Cov =
K @ C @ K.T. The hard-reset controller can violate this approximation.
We test two scales and report failures and held-out error, never interpret
surrogate gradients or assume a smooth infinitesimal phase response.

The tonic Go2 task holds neural current I=5. Its observations can influence
motor commands but do not change that current. N1 deliberately intervenes
on BOTH cells of FL, in model current units. No robot, sensor or policy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

DT = 0.020
TAUS = (20, 40, 80, 160, 320)
LEGS = ("FL", "FR", "RL", "RR")
T0_MS, END_MS, STEPS = 900, 1750, 16
DELTAS = (0.05, 0.025)
SIGMA = 0.025
SEED = 31122026
NEURAL_SEED = 50001


def stationary_ou(rng, n, length, tau_ms, sigma):
    """Stationary initial distribution. One exact OU transition per 20 ms."""
    if n < 1 or length < 1 or not (np.isfinite(tau_ms) and tau_ms > 0
                                   and np.isfinite(sigma) and sigma >= 0):
        raise ValueError("Invalid OU dimensions or scale")
    q = -DT * 1000 / tau_ms
    rho, scale = np.exp(q), sigma * np.sqrt(-np.expm1(2 * q))
    x = rng.standard_normal((n, length))
    x[:, 0] *= sigma
    for j in range(1, length):
        x[:, j] = x[:, j-1] * rho + x[:, j] * scale
    return x


def covariance(kernel, tau_ms, sigma):
    kernel = np.asarray(kernel, dtype=float)
    if (kernel.ndim != 2 or not kernel.size or not np.isfinite(kernel).all()
            or not np.isfinite(tau_ms) or tau_ms <= 0
            or not np.isfinite(sigma) or sigma < 0):
        raise ValueError("Require finite [output, time] kernel and valid OU parameters")
    indices = np.arange(kernel.shape[1])
    c = sigma**2 * np.exp(-1000 * DT * np.abs(np.subtract.outer(indices, indices)) / tau_ms)
    return kernel @ c @ kernel.T


def linear_check(n=8192):
    """N0 control: prescribed 2 Hz sine kernel, NOT fitted to the Izh model."""
    kernel = DT * np.sin(4 * np.pi * DT * np.arange(500))
    rows = []
    for tau in TAUS:
        noise = stationary_ou(np.random.default_rng([SEED, 0, tau]), n, len(kernel), tau, .1)
        exact = float(covariance(kernel[None], tau, .1)[0, 0])
        mc = float((noise @ kernel).var(ddof=1))
        rows.append(dict(tau_ms=tau, n=n, analytic_rad2=exact, mc_rad2=mc,
                         relative_error=mc / exact - 1))
    return rows


def design(samples):
    if samples < 2:
        raise ValueError("Need at least two held-out replicates per correlation time")
    rows = [np.zeros(STEPS)]
    labels = [("reference", 0, -1, 0.)]
    for delta in DELTAS:
        for tick, impulse in enumerate(np.eye(STEPS)):
            for sign in (-1, 1):
                rows.append(sign * delta * impulse)
                labels.append(("pulse", 0, tick, sign * delta))
    for tau in TAUS:
        rows.extend(stationary_ou(np.random.default_rng([SEED, 1, tau]),
                                  samples, STEPS, tau, SIGMA))
        labels.extend(("ou", tau, j, 0.) for j in range(samples))
    return np.stack(rows), labels


def simulate(errors, engine="native", *, native_device="cpu"):
    """Batched INTELS stepper. Keep each injected current for four 5 ms frames."""
    import torch
    from intels00.neural import FRAME_S, _synchronous
    from modules.izh_neurons import IzhConfig
    from modules.multiclock_cpg import MultiClockCPG

    if engine not in ("native", "cpp", "cuda"):
        raise ValueError("Unknown INTELS engine")
    if (errors.ndim != 2 or errors.shape[1] != STEPS or not np.isfinite(errors).all()
            or np.min(errors) < -5.0 or np.max(errors) > 5.0):
        raise ValueError("Require finite [trial, 16] errors with I in [0,10]")
    n = len(errors)
    device = "cuda:0" if engine == "cuda" else "cpu" if engine == "cpp" else native_device
    with torch.inference_mode():
        cpg = MultiClockCPG(device=device, num_envs=n, backend="izh", topology="full",
                            h_s=.00005, g_s=.0001, dt=FRAME_S, coupling_strength=.1,
                            izh_config=IzhConfig(seed=NEURAL_SEED))
        core = cpg._izh
        # Same first native initial condition across pulse, OU and reference arms.
        for value in (core.v, core.u):
            value[1:].copy_(value[:1].clone())
        initial = core.v[0].cpu().numpy().copy()
        core.current.fill_(5.)
        drive = torch.as_tensor(5. + errors.T, dtype=core.dtype, device=device)
        frame = cpg.clock._duration_ticks(FRAME_S, "frame")
        frames = END_MS // 5
        if engine == "native":
            steps = _synchronous(cpg, frame, frame * frames, Counter())
        else:
            from intels00.fast.live import enable_live
            enable_live(cpg, engine)
        trace = torch.empty((frames, n, 4), dtype=torch.float64, device=device)
        for k in range(frames):
            tick, offset = divmod(k * 5 - T0_MS, 20)
            if offset == 0:
                if 0 <= tick < STEPS:
                    core.current[:, 0].copy_(drive[tick])
                elif tick == STEPS:
                    core.current.fill_(5.)
            if engine == "native":
                next(steps)
            else:
                cpg.advance(FRAME_S)
            trace[k].copy_(core.last_onset_ms)
        if engine == "native" and next(steps, False) is not False:
            raise RuntimeError("Unexpected extra frame")
        if not (torch.all(cpg.clock.integration_count == frames * 100)
                and torch.all(cpg.clock.delivery_count == frames * 50)
                and torch.all(cpg.clock.ticks == frames * frame)):
            raise RuntimeError("Clock mismatch")
        if core.numerical_failure.any():
            raise FloatingPointError("Nonfinite Izh state; discard this run")
        return trace.cpu().numpy(), initial, (drive.T.double() - 5.).cpu().numpy()


def score(trace):
    """Match the first two A-burst onsets strictly after the pulse window opens.

    Reject a phase slip >= half a measured period. Never match to a nearer cycle.
    Later onsets are not used; the raw traces retain the full event record.
    """
    shifts = np.full((trace.shape[1], 4), np.nan)
    periods = np.empty(4)
    for i, leg in enumerate(LEGS):
        reference = np.unique(trace[:, 0, i])
        past = reference[np.isfinite(reference) & (reference <= T0_MS + 1e-7)]
        future = reference[reference > T0_MS + 1e-7][:2]
        if len(past) < 2 or len(future) < 2 or future[-1] <= T0_MS + STEPS * DT * 1000:
            raise RuntimeError(f"No valid baseline event window for {leg}")
        periods[i] = past[-1] - past[-2]
        for j in range(len(shifts)):
            times = np.unique(trace[:, j, i])
            candidates = times[times > T0_MS + 1e-7][:2]
            if len(candidates) == 2 and np.max(np.abs(future - candidates)) < .5 * periods[i]:
                shifts[j, i] = future[-1] - candidates[-1]
    return shifts, periods


def response(errors, labels, shifts_ms, periods):
    shifts = shifts_ms * (2 * np.pi / periods)
    projection = np.eye(4) - np.ones((4, 4)) / 4
    records, kernels = [], []
    for delta in DELTAS:
        minus = [labels.index(("pulse", 0, k, -delta)) for k in range(STEPS)]
        plus = [i + 1 for i in minus]
        denominator = (errors[plus] - errors[minus]).diagonal()
        if np.any(denominator <= 0):
            raise ValueError("Current increments not resolved")
        kernel = ((shifts[plus] - shifts[minus]) / denominator[:, None]).T
        kernels.append(kernel)
        for tau in TAUS:
            idx = np.array([label[1] == tau for label in labels])
            valid = idx & np.isfinite(shifts).all(axis=1)
            row = dict(delta=delta, tau_ms=tau, trials=int(idx.sum()), matched=int(valid.sum()),
                       missing_kernel_entries=int((~np.isfinite(kernel)).sum()),
                       predicted_rel_mse_rad2=None, measured_rel_mse_rad2=None,
                       prediction_rmse_rad=None, zero_predictor_rmse_rad=None,
                       relative_prediction_rmse_rad=None, relative_zero_rmse_rad=None)
            if valid.any():
                relative = shifts[valid] @ projection
                row["measured_rel_mse_rad2"] = float(np.mean(relative**2))
                row["relative_zero_rmse_rad"] = float(np.sqrt(np.mean(relative**2)))
                row["zero_predictor_rmse_rad"] = float(np.sqrt(np.mean(shifts[valid]**2)))
            if np.isfinite(kernel).all():
                cov = covariance(kernel, tau, SIGMA)
                row["predicted_rel_mse_rad2"] = float(np.trace(projection @ cov @ projection.T) / 4)
                if valid.any():
                    residual = shifts[valid] - errors[valid] @ kernel.T
                    row["prediction_rmse_rad"] = float(np.sqrt(np.mean(residual**2)))
                    row["relative_prediction_rmse_rad"] = float(np.sqrt(np.mean((residual @ projection)**2)))
            records.append(row)
    return np.stack(kernels), records


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(path, linear, kernels, records):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 3.8), layout="constrained")
    a, b, c = fig.subplots(1, 3)
    a.plot(TAUS, [r["analytic_rad2"] for r in linear], label="Analytic", color="#163460")
    a.scatter(TAUS, [r["mc_rad2"] for r in linear], label="Monte Carlo", color="#c85a28")
    a.set(title="N0  |  Prescribed sine kernel", ylabel="Variance (rad²)")
    for i, (delta, color) in enumerate(zip(DELTAS, ("#163460", "#c85a28"))):
        b.plot(np.arange(STEPS)*20, kernels[i, 0], ".-", color=color, label=f"±{delta}")
        rows = [r for r in records if r["delta"] == delta]
        c.plot(TAUS, [r["predicted_rel_mse_rad2"] for r in rows], ".-", color=color,
               label=f"Linear ±{delta}")
    b.set(title="N1  |  FL current pulse", xlabel="Pulse onset after 900 ms (ms)",
          ylabel="FL advance / current (rad/unit)")
    c.scatter(TAUS, [r["measured_rel_mse_rad2"] for r in rows], marker="x", color="black",
              label="Izh (matched)")
    c.set(title="N1  |  Relative burst error", ylabel="Mean square (rad²)")
    for axis in (a, c):
        axis.set(xlabel="OU correlation time (ms)", xscale="log")
        axis.set_xticks(TAUS, labels=TAUS)
        axis.minorticks_off()
    for axis in (a, b, c):
        axis.legend(frameon=False, fontsize=8)
        axis.grid(alpha=.2)
    fig.savefig(path, dpi=160)


def run(output, engine="native", samples=16):
    import torch

    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new or empty results directory")
    errors, labels = design(samples)
    linear = linear_check()
    trace, initial, applied = simulate(errors, engine)
    shifts, periods = score(trace)
    kernels, records = response(applied, labels, shifts, periods)
    trials = []
    for i, (kind, tau, j, pulse) in enumerate(labels):
        trial = dict(trial=i, kind=kind, tau_ms=tau, tick_or_replicate=j, pulse=pulse)
        for leg, value in zip(LEGS, shifts[i]):
            trial[leg + "_advance_ms"] = float(value) if np.isfinite(value) else None
        trials.append(trial)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "linear.csv", linear)
    write_csv(output / "trials.csv", trials)
    write_csv(output / "validation.csv", records)
    np.savez_compressed(output / "neural.npz", frame_end_ms=np.arange(5, END_MS + 1, 5),
                        last_onset_ms=trace, requested_error=errors, applied_error=applied,
                        advance_ms=shifts, kernel_rad_per_unit=kernels)
    plot(output / "response.png", linear, kernels, records)
    summary = dict(scope="isolated Izh, FL current into both cells; no sensor or robot",
                   engine=engine, torch=torch.__version__, numpy=np.__version__, dtype="float32",
                   h_ms=.05, g_ms=.1, frame_ms=5, control_ms=20, topology="full", coupling=.1,
                   I=5, seed=SEED, initial_seed=NEURAL_SEED, initial_v=initial.tolist(),
                   n0=dict(n=8192, steps=500, frequency_hz=2, sigma_rad_s=.1),
                   event="second A burst after start, positive = earlier; first two within T/2",
                   period_ms=periods.tolist(), legs=LEGS, onset_ms=T0_MS, steps=STEPS, sigma=SIGMA,
                   deltas=DELTAS, trials=len(labels), unmatched=int((~np.isfinite(shifts).all(1)).sum()),
                   held_out_per_tau=samples, max_abs_relative_linear_error=max(
                       abs(r["relative_error"]) for r in linear),
                   limits="One initial state. No smoothness assumed. Missing matches excluded "
                          "from empirical errors only; analytic OU assumes continuous-valued input.")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                         encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", choices=("native", "cpp", "cuda"), default="native")
    parser.add_argument("--samples", type=int, default=16, help="N1 OU trials per tau")
    args = parser.parse_args()
    from .parity import host_kernel
    with host_kernel(args.engine):
        print(json.dumps(run(args.output, args.engine, args.samples), indent=2))
