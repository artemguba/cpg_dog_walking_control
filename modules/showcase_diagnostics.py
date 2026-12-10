"""Read existing rollout telemetry without Isaac, retraining or changing a controller."""
import json
from pathlib import Path

import numpy as np

from modules.training_capture import sha256


def analyse_trace(trace, metadata):
    times = np.asarray(trace["time_s"], dtype=float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Need at least two strictly increasing finite model timestamps")
    n = len(times)
    for key, width in (("phase_valid", 4), ("phase", 4), ("spikes", 8), ("contacts", 4)):
        if np.asarray(trace[key]).shape != (n, width):
            raise ValueError(f"Invalid shape for {key}")
    vx = np.asarray(trace["vx"], dtype=float)
    resets = np.asarray(trace["episode_resets"])
    if vx.shape != (n,) or resets.shape != (n,):
        raise ValueError("Velocity and reset counts must match the model timestamps")
    if not np.isfinite(resets).all() or np.any(np.diff(resets) < 0):
        raise ValueError("Reset counter must be finite and nondecreasing")
    reset_row = np.r_[False, np.diff(resets) > 0]
    usable = ~reset_row & np.isfinite(vx)
    if not usable.any():
        raise ValueError("No valid velocity samples outside automatic resets")
    valid = np.asarray(trace["phase_valid"], dtype=bool)
    counts = np.asarray(trace["spikes"], dtype=float)
    known_counts = np.isfinite(counts)
    observed_counts = np.nansum(counts, axis=0)
    contacts = np.asarray(trace["contacts"], dtype=float)
    adjacent = (~reset_row[1:])[:, None] & np.isfinite(contacts[1:]) & np.isfinite(contacts[:-1])
    changes = ((contacts[1:] > .5) != (contacts[:-1] > .5)) & adjacent
    all_valid = valid.all(axis=1)
    duration = float(times[-1] - times[0])
    result = {
        "model_duration_s": duration,
        "speed_command_m_s": metadata["speed_m_s"],
        "mean_vx_m_s": float(vx[usable].mean()),
        "mean_abs_vx_m_s": float(np.abs(vx[usable]).mean()),
        "speed_rmse_m_s": float(np.sqrt(np.mean((vx[usable] - metadata["speed_m_s"]) ** 2))),
        "all_four_phase_valid_fraction": float(all_valid.mean()),
        "phase_valid_fraction_FL_FR_RL_RR": valid.mean(axis=0).tolist(),
        "observed_spikes_by_neuron": [float(value) if known_counts[:, i].any() else None for i, value in enumerate(observed_counts)],
        "known_spike_bin_fraction_by_neuron": known_counts.mean(axis=0).tolist(),
        "contact_transitions_FL_FR_RL_RR": changes.sum(axis=0).tolist(),
        "episode_resets": int(resets[-1] - resets[0]),
        "numerical_failure_observed": bool(np.asarray(trace["numerical_failure"]).any()),
        "standing_guard_enabled": metadata.get("hold_standing_until_cpg_valid", metadata["controller"].get("hold_standing_until_cpg_valid")),
        "missing_diagnostics": [], "findings": [],
    }
    for key in ("standing_hold", "command_valid"):
        if key in trace:
            value = np.asarray(trace[key])
            if value.shape != (n,):
                raise ValueError(f"Invalid shape for {key}")
            result[key + "_fraction"] = float(value[usable].mean())
        else:
            result["missing_diagnostics"].append(key)
    if "neural_time_ms" in trace:
        neural_time = np.asarray(trace["neural_time_ms"], dtype=float)
        if neural_time.shape != (n,) or not np.isfinite(neural_time).all():
            raise ValueError("Invalid neural clock telemetry")
        same_episode = ~reset_row[1:]
        clock_errors = np.abs(np.diff(neural_time)[same_episode] - 1000. * np.diff(times)[same_episode])
        result["neural_clock_max_interval_error_ms"] = float(clock_errors.max()) if len(clock_errors) else None
    for key, width in (("neural_current", 4), ("omega", 4), ("joint_target", 12), ("joint_pos", 12)):
        if key not in trace:
            result["missing_diagnostics"].append(key)
            continue
        values = np.asarray(trace[key], dtype=float)
        if values.shape != (n, width) or not np.isfinite(values[usable]).all():
            raise ValueError(f"Invalid values or shape for {key}")
        result[key + "_mean"] = values[usable].mean(axis=0).tolist()
        # Ignore jumps between automatic resets: compute ranges per episode.
        starts = np.r_[0, np.flatnonzero(reset_row)]
        ends = np.r_[starts[1:], n]
        ranges = [np.ptp(values[start:end], axis=0) for start, end in zip(starts, ends) if end > start]
        result[key + "_max_episode_range"] = np.max(ranges, axis=0).tolist()

    if result["numerical_failure_observed"]:
        result["findings"].append("Обнаружен численный сбой CPG; оценивать походку как успешную нельзя.")
    if result.get("neural_clock_max_interval_error_ms") is not None and result["neural_clock_max_interval_error_ms"] > 1e-3:
        result["findings"].append("Нейронные часы расходятся с модельным временем между сбросами.")
    if result["mean_abs_vx_m_s"] < .03 and abs(metadata["speed_m_s"]) >= .1:
        result["findings"].append("Скорость мала относительно ненулевого задания; выполнение команды не подтверждено.")
    if result.get("standing_hold_fraction", 0.) > .5:
        result["findings"].append("В записи преобладает защитное удержание стойки.")
    elif result["all_four_phase_valid_fraction"] < .5:
        result["findings"].append("Четыре фазы одновременно доступны менее половины отсчётов. При включённой защите это приводит к стойке; старый формат не записывал её состояние.")
    if result["mean_abs_vx_m_s"] >= .1 and np.all(changes.sum(axis=0) >= 2):
        result["findings"].append("Телеметрия показывает движение и смену опор. Если лапы в видео неподвижны, возможен сбой обновления поз при рендеринге. Эти признаки сами по себе не доказывают правильную рысь.")
    if result["missing_diagnostics"]:
        result["findings"].append("Для точного разделения причин нужны действия policy, нейронный ток и суставные цели из расширенной записи.")
    if not result["findings"]:
        result["findings"].append("Явного отказа по этим признакам нет; это не подтверждает рысь или успешное обучение.")
    return result


def diagnose_job(directory, stage="after", recording_directory=None):
    directory = Path(directory)
    recording = Path(recording_directory) if recording_directory is not None else directory / stage
    metadata = json.loads((recording / "metadata.json").read_text(encoding="utf-8"))
    if metadata["stage"] != stage:
        raise ValueError("Recording stage does not match the requested directory")
    path = recording / "telemetry.npz"
    if sha256(path) != metadata["telemetry_sha256"]:
        raise ValueError("Telemetry hash differs from the original recording")
    manifest = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    expected = manifest["initial_sha256" if stage == "before" else "final_sha256"]
    if metadata["checkpoint_sha256"] != expected:
        raise ValueError("Recording checkpoint differs from the training manifest")
    with np.load(path, allow_pickle=False) as data:
        trace = {key: data[key] for key in data.files}
    return {"scope": "one recorded rollout; descriptive diagnostics, not gait reliability statistics",
            "probe": metadata.get("probe"),
            "stage": stage, "checkpoint_sha256": expected, **analyse_trace(trace, metadata)}
