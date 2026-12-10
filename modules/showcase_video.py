"""Encode real simulator frames and compose an annotated before/after film."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modules.training_capture import sha256, write_json


def find_ffmpeg():
    candidate = os.environ.get("CPG_FFMPEG") or shutil.which("ffmpeg")
    if candidate:
        return candidate
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as error:
        raise RuntimeError("ffmpeg is missing. Install: python -m pip install imageio-ffmpeg==0.8.2") from error


class RGBWriter:
    def __init__(self, path, width, height, fps):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width, self.height, self.frames = width, height, 0
        self.log = self.path.with_suffix(".ffmpeg.log").open("wb")
        self.process = subprocess.Popen([
            find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(self.path),
        ], stdin=subprocess.PIPE, stderr=self.log)

    def write(self, frame):
        array = np.asarray(frame)
        if array.shape != (self.height, self.width, 3) or array.dtype != np.uint8:
            raise ValueError(f"Expected RGB uint8 frame {(self.height, self.width, 3)}, got {array.shape}/{array.dtype}")
        try:
            self.process.stdin.write(np.ascontiguousarray(array).tobytes())
        except BrokenPipeError as error:
            raise RuntimeError(f"ffmpeg stopped; see {self.path.with_suffix('.ffmpeg.log')}") from error
        self.frames += 1

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        code = self.process.wait()
        self.log.close()
        if code:
            raise RuntimeError(f"ffmpeg exited with {code}; see {self.path.with_suffix('.ffmpeg.log')}")
        if not self.frames:
            raise RuntimeError("No video frames were written")

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        try:
            self.close()
        except Exception:
            if kind is None:
                raise


class RGBReader:
    def __init__(self, path, width, height):
        self.width, self.height = width, height
        self.process = subprocess.Popen([
            find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self):
        count = self.width * self.height * 3
        chunks = bytearray()
        while len(chunks) < count:
            part = self.process.stdout.read(count - len(chunks))
            if not part:
                raise EOFError("Video ended before the declared frame count")
            chunks.extend(part)
        return Image.frombytes("RGB", (self.width, self.height), bytes(chunks))

    def close(self):
        self.process.stdout.close()
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait()


def video_step_stride(policy_s, fps):
    if not math.isfinite(policy_s) or policy_s <= 0 or fps <= 0:
        raise ValueError("Positive policy period and fps are required")
    ratio = 1.0 / (policy_s * fps)
    if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-8):
        raise ValueError("Video fps must divide the policy rate, e.g. 25 fps for a 50 Hz policy")
    return round(ratio)


def spike_bin(current, previous, reset):
    current, previous = np.asarray(current), np.asarray(previous)
    if current.shape != (8,) or previous.shape != (8,):
        raise ValueError("Eight cumulative spike counts are required")
    if reset:
        return np.full(8, np.nan, dtype=np.float32)
    delta = current - previous
    if np.any(delta < 0):
        raise ValueError("Spike counters decreased without an environment reset")
    return delta.astype(np.float32)


def validate_trace(trace):
    times = np.asarray(trace["time_s"])
    if times.ndim != 1 or len(times) < 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Telemetry timestamps must be finite and strictly increasing")
    for key, width in (("spikes", 8), ("contacts", 4), ("phase", 4), ("phase_valid", 4)):
        if trace[key].shape != (len(times), width):
            raise ValueError(f"Invalid telemetry shape for {key}")
    for key in ("vx", "episode_resets", "numerical_failure", "frame_step"):
        if len(trace[key]) != len(times):
            raise ValueError(f"Invalid telemetry length for {key}")


@lru_cache(maxsize=12)
def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    raise RuntimeError("A Cyrillic font is required. Install fonts-dejavu-core or set up DejaVu Sans.")


BG, TEXT, MUTED, GRID = (15, 20, 28), (239, 244, 250), (155, 172, 190), (35, 46, 60)
COLORS = ((98, 171, 235), (87, 206, 162))


def draw_panel(canvas, rgb, trace, index, x, title, subtitle, color, policy_s):
    draw = ImageDraw.Draw(canvas)
    draw.text((x, 124), title, font=font(29, True), fill=color)
    draw.text((x, 161), subtitle, font=font(16), fill=MUTED)
    canvas.paste(rgb.resize((912, 513), Image.Resampling.LANCZOS), (x, 190))
    valid = int(np.asarray(trace["phase_valid"][index]).sum())
    vx = float(trace["vx"][index])
    status = f"vₓ = {vx:+.2f} м/с     Фазы CPG: {valid}/4     Сбросы: {int(trace['episode_resets'][index])}"
    draw.text((x, 715), status, font=font(19), fill=TEXT)
    if bool(trace["numerical_failure"][index]):
        draw.rectangle((x, 659, x + 912, 703), fill=(120, 35, 35))
        draw.text((x + 14, 664), "ЧИСЛЕННЫЙ СБОЙ CPG", font=font(23, True), fill=TEXT)

    now = float(trace["time_s"][index])
    start = max(0., now - 3.0)
    begin = int(np.searchsorted(trace["time_s"], start, side="left"))
    indices = range(begin, index + 1)
    left, width = x + 65, 847
    bin_width = max(1, math.ceil(policy_s / 3. * width))
    missing = (104, 114, 125)
    draw.text((x, 754), f"Спайки CPG · {policy_s * 1000:g} мс/бин · окно 3 с", font=font(19), fill=MUTED)
    neurons = ("FL A", "FL B", "FR A", "FR B", "RL A", "RL B", "RR A", "RR B")
    for neuron, label in enumerate(neurons):
        y = 787 + neuron * 15
        draw.text((x, y - 2), label, font=font(12), fill=MUTED)
        draw.rectangle((left, y, left + width, y + 11), fill=GRID)
        for sample in indices:
            value = float(trace["spikes"][sample, neuron])
            if np.isfinite(value) and value <= 0:
                continue
            intensity = .35 + .65 * min(value, 3.0) / 3.0
            fill = (tuple(round(GRID[c] + (color[c] - GRID[c]) * intensity) for c in range(3))
                    if np.isfinite(value) else missing)
            px = left + int((float(trace["time_s"][sample]) - start) / 3.0 * width)
            draw.rectangle((max(left, px - bin_width), y, min(px, left + width), y + 11), fill=fill)
    cursor = left + int((now - start) / 3.0 * width)
    draw.line((cursor, 784, cursor, 904), fill=MUTED, width=1)
    draw.text((left, 910), f"{start:.1f} с", font=font(12), fill=MUTED)
    draw.text((x + 835, 910), f"{start + 3.:.1f} с", font=font(12), fill=MUTED)
    draw.text((x, 937), "Опора лап · порог 1 Н", font=font(18), fill=MUTED)
    for foot, label in enumerate(("FL", "FR", "RL", "RR")):
        y = 968 + foot * 16
        draw.text((x, y - 2), label, font=font(12), fill=MUTED)
        draw.rectangle((left, y, left + width, y + 11), fill=GRID)
        for sample in indices:
            value = float(trace["contacts"][sample, foot])
            if not np.isfinite(value) or value > .5:
                px = left + int((float(trace["time_s"][sample]) - start) / 3.0 * width)
                draw.rectangle((max(left, px - bin_width), y, min(px, left + width), y + 11),
                               fill=color if np.isfinite(value) else missing)
    draw.line((cursor, 965, cursor, 1028), fill=MUTED, width=1)


def compose_frame(before_rgb, after_rgb, before, after, before_index, after_index, metadata):
    canvas = Image.new("RGB", (1920, 1080), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((32, 24), "СПАЙКОВЫЙ CPG УПРАВЛЯЕТ GO2", font=font(36, True), fill=TEXT)
    c = metadata["controller"]
    caption = (f"Ижикевич · 8 нейронов · {c['cpg_topology']}     "
               f"h = {c['neural_h_s'] * 1000:g} мс     g = {c['spike_g_s'] * 1000:g} мс     "
               f"Задание: {metadata['speed_m_s']:g} м/с")
    if c.get("cpg_fixed_current") is not None:
        caption += f"     I = {c['cpg_fixed_current']:g}"
    draw.text((32, 77), caption, font=font(22), fill=MUTED)
    draw.text((1640, 77), f"t = {before['time_s'][before_index]:.2f} с", font=font(22), fill=TEXT)
    draw_panel(canvas, before_rgb, before, before_index, 32, "ДО ОБУЧЕНИЯ", "Политика перед первым действием этого запуска", COLORS[0], metadata["policy_s"])
    draw_panel(canvas, after_rgb, after, after_index, 976, "ПОСЛЕ ОБУЧЕНИЯ", f"После {metadata['completed_iterations']} итераций PPO", COLORS[1], metadata["policy_s"])
    draw.text((32, 1045), "Модельное время · без ускорения CPG · серые пропуски телеметрии при автосбросе · яркость спайков: 1 / 2 / ≥3", font=font(17), fill=MUTED)
    return canvas


def compose_movie(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError("Before/after comparison requires a completed training manifest")
    metas = [json.loads((directory / stage / "metadata.json").read_text(encoding="utf-8")) for stage in ("before", "after")]
    if any(meta.get("probe") is not None or not meta.get("video_available", True) for meta in metas):
        raise ValueError("Diagnostic interventions/telemetry-only trials cannot be presented as the original before/after film")
    traces = []
    for stage in ("before", "after"):
        with np.load(directory / stage / "telemetry.npz", allow_pickle=False) as data:
            trace = {key: data[key] for key in data.files}
        validate_trace(trace)
        traces.append(trace)
    for key in ("fps", "frame_count", "seed", "speed_m_s", "controller", "warmup_s", "policy_s", "capture_stride", "resolution"):
        if metas[0][key] != metas[1][key]:
            raise ValueError(f"Before and after recordings differ in {key}")
    for stage, meta, expected in zip(("before", "after"), metas, (manifest["initial_sha256"], manifest["final_sha256"])):
        if meta["checkpoint_sha256"] != expected:
            raise ValueError(f"Wrong checkpoint in {stage} recording")
        if sha256(directory / stage / "robot.mp4") != meta["video_sha256"]:
            raise ValueError(f"Changed video in {stage} recording")
        if sha256(directory / stage / "telemetry.npz") != meta["telemetry_sha256"]:
            raise ValueError(f"Changed telemetry in {stage} recording")
        trace = traces[0 if stage == "before" else 1]
        expected_steps = (meta["frame_count"] - 1) * meta["capture_stride"] + 1
        if len(trace["time_s"]) != expected_steps or not np.array_equal(trace["frame_step"], np.arange(expected_steps)):
            raise ValueError(f"Missing policy intervals in {stage} telemetry")
        if not np.allclose(trace["time_s"], trace["frame_step"] * meta["policy_s"], atol=1e-10, rtol=0):
            raise ValueError(f"Video and telemetry clocks differ in {stage}")
        if video_step_stride(meta["policy_s"], meta["fps"]) != meta["capture_stride"]:
            raise ValueError(f"Video capture stride differs in {stage}")
        if meta["controller"] != manifest["controller"]:
            raise ValueError(f"Controller differs from training in {stage}")
    readers = [RGBReader(directory / stage / "robot.mp4", 960, 540) for stage in ("before", "after")]
    output = directory / "go2_cpg_before_after.mp4"
    metadata = {**metas[0], "completed_iterations": manifest["completed_iterations"]}
    try:
        with RGBWriter(output, 1920, 1080, metadata["fps"]) as writer:
            for frame in range(metadata["frame_count"]):
                indices = [frame * metadata["capture_stride"]] * 2
                picture = compose_frame(readers[0].read(), readers[1].read(), traces[0], traces[1], *indices, metadata)
                writer.write(picture)
                if frame == metadata["frame_count"] // 2:
                    picture.save(directory / "preview.png")
    finally:
        for reader in readers:
            reader.close()
    write_json(directory / "video.json", {"output": str(output.resolve()), "sha256": sha256(output),
               "fps": metadata["fps"], "frames": metadata["frame_count"], "resolution": [1920, 1080],
               "playback": "model_time", "telemetry_bin_s": metadata["policy_s"],
               "training_manifest": "training.json", "numerical_acceleration": False})
    return output
