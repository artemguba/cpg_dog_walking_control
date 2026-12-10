"""Media/clock checks use explicitly labelled fixtures, never simulated robot results."""
from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from modules.showcase_video import (RGBReader, RGBWriter, compose_movie, find_ffmpeg, font,
                                    spike_bin, validate_trace, video_step_stride)
from modules.training_capture import sha256, write_json
from scripts.run_go2_showcase import main as run_showcase, media_check, training_command
from scripts.render_go2_showcase import main as render_main


def make_fixture(root):
    """Produce unmistakable test footage for composition/codec verification."""
    controller = {"cpg_topology": "full", "neural_h_s": .00005, "spike_g_s": .0001}
    write_json(root / "training.json", {"status": "completed", "completed_iterations": 123,
               "initial_sha256": "fixture_initial", "final_sha256": "fixture_final", "controller": controller})
    for stage, checkpoint, color in (("before", "fixture_initial", (35, 75, 120)),
                                     ("after", "fixture_final", (35, 105, 75))):
        directory = root / stage
        directory.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (960, 540), color)
        draw = ImageDraw.Draw(image)
        draw.text((80, 170), "TEST FIXTURE / НЕ ДАННЫЕ ISAAC SIM", font=font(30, True), fill="white")
        draw.text((80, 225), "Проверка оформления и кодирования MP4", font=font(26), fill="white")
        with RGBWriter(directory / "robot.mp4", 960, 540, 25) as writer:
            for _ in range(3):
                writer.write(image)
        trace = {"time_s": np.arange(5) * .02, "spikes": np.ones((5, 8), np.float32),
                 "contacts": np.ones((5, 4), np.float32), "phase": np.zeros((5, 4)),
                 "phase_valid": np.ones((5, 4), bool), "vx": np.full(5, .15),
                 "episode_resets": np.array([0, 0, 1, 1, 1]), "numerical_failure": np.zeros(5, bool),
                 "frame_step": np.arange(5)}
        trace["spikes"][[0, 2]] = np.nan
        trace["contacts"][2] = np.nan
        np.savez_compressed(directory / "telemetry.npz", **trace)
        write_json(directory / "metadata.json", {"stage": stage, "fps": 25, "frame_count": 3,
                   "seed": 1, "speed_m_s": .4, "controller": controller, "warmup_s": 1.,
                   "policy_s": .02, "capture_stride": 2, "resolution": [960, 540],
                   "checkpoint_sha256": checkpoint, "video_sha256": sha256(directory / "robot.mp4"),
                   "telemetry_sha256": sha256(directory / "telemetry.npz")})


class ShowcaseClockTests(unittest.TestCase):
    def test_renderer_requests_offscreen_kit_and_perspective_video(self):
        with patch.object(sys, "argv", ["render_go2_showcase.py", "--check-render", "--output", "unused"]), patch(
            "modules.kit_startup.kit_first", return_value=nullcontext()
        ) as startup, patch("scripts.render_go2_showcase.record") as record:
            render_main()
        self.assertTrue(startup.call_args.kwargs["force_headless"])
        self.assertIn("--video", startup.call_args.args[0])
        self.assertIn("--enable_cameras", startup.call_args.args[0])
        self.assertTrue(record.call_args.args[0].check_render)

    def test_video_frames_are_exact_policy_steps(self):
        self.assertEqual(video_step_stride(.02, 25), 2)
        self.assertEqual(video_step_stride(.02, 50), 1)
        for fps in (0, 30, 60):
            with self.assertRaises(ValueError):
                video_step_stride(.02, fps)

    def test_reset_interval_is_missing_and_never_reported_as_silence(self):
        previous = np.arange(8, dtype=np.int64) + 10
        np.testing.assert_array_equal(spike_bin(previous + 3, previous, False), np.full(8, 3.))
        self.assertTrue(np.isnan(spike_bin(np.zeros(8), previous, True)).all())
        with self.assertRaisesRegex(ValueError, "decreased"):
            spike_bin(np.zeros(8), previous, False)

    def test_trace_rejects_nonmonotonic_model_time(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            validate_trace({"time_s": np.array([0., .02, .02])})

    def test_training_command_keeps_existing_probe_and_captures_initial_policy(self):
        command = training_command({"iterations": 1000, "num_envs": 256, "seed": 1, "device": "cuda:0"}, Path("demo"))
        self.assertEqual(command[:2], ["bash", "scripts/train_go2_probe.sh"])
        self.assertIn("--training-manifest", command)
        self.assertNotIn("env.neural_h_s", " ".join(command))

    def test_camera_failure_prevents_training(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory) / "job"
            calls = []

            def failing_camera(command, log, environment):
                calls.append(command)
                self.assertNotIn("DISPLAY", environment)
                self.assertNotIn("WAYLAND_DISPLAY", environment)
                self.assertEqual(environment["HEADLESS"], "1")
                self.assertEqual(environment["LIVESTREAM"], "0")
                raise RuntimeError("camera unavailable")

            with patch.dict(os.environ, {"DISPLAY": "localhost:10.0", "WAYLAND_DISPLAY": "wayland-0"}), patch(
                "scripts.run_go2_showcase.media_check"
            ), patch(
                "scripts.run_go2_showcase.run_logged", side_effect=failing_camera
            ), patch(
                "scripts.run_go2_showcase.subprocess.check_output", return_value="fixture_commit\n"
            ), self.assertRaisesRegex(RuntimeError, "camera unavailable"):
                run_showcase(["--output", str(output)])
            self.assertEqual(len(calls), 1)
            self.assertIn("--check-render", calls[0])
            self.assertEqual(json.loads((output / "job.json").read_text())["status"], "failed")
            self.assertFalse((output / "training.json").exists())

    def test_render_retry_uses_saved_settings_and_never_retrains(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)
            settings = {"iterations": 200, "num_envs": 8, "seconds": .4, "warmup_seconds": 0.,
                        "fps": 25, "speed": .3, "seed": 7, "device": "cuda:0"}
            write_json(output / "job.json", {"settings": settings})
            write_json(output / "training.json", {"status": "completed"})
            with patch("scripts.run_go2_showcase.media_check"), patch(
                "scripts.run_go2_showcase.run_logged"
            ) as logged, patch("modules.showcase_video.compose_movie", return_value=output / "film.mp4"), patch(
                "scripts.run_go2_showcase.subprocess.check_output", return_value="fixture_commit\n"
            ), patch("scripts.run_go2_showcase.diagnose_job", return_value={"mean_vx_m_s": 0.,
                "all_four_phase_valid_fraction": 0., "contact_transitions_FL_FR_RL_RR": [0, 0, 0, 0]}
            ):
                run_showcase(["--render-only", str(output)])
            self.assertEqual(logged.call_count, 2)
            for call in logged.call_args_list:
                command = call.args[0]
                self.assertIn("scripts/render_go2_showcase.py", command)
                self.assertEqual(command[command.index("--seed") + 1], "7")
                self.assertEqual(command[command.index("--seconds") + 1], "0.4")


class ShowcaseMediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            find_ffmpeg()
        except RuntimeError as error:
            raise unittest.SkipTest(str(error))

    def test_actual_mp4_encoder_and_decoder(self):
        with tempfile.TemporaryDirectory() as directory:
            media_check(Path(directory))
            self.assertGreater((Path(directory) / "encoder_check.mp4").stat().st_size, 100)

    def test_full_composition_and_telemetry_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_fixture(root)
            output = compose_movie(root)
            reader = RGBReader(output, 1920, 1080)
            try:
                for _ in range(3):
                    self.assertEqual(np.asarray(reader.read()).shape, (1080, 1920, 3))
                with self.assertRaises(EOFError):
                    reader.read()
            finally:
                reader.close()
            with Image.open(root / "preview.png") as preview:
                self.assertEqual(preview.size, (1920, 1080))
            meta = json.loads((root / "video.json").read_text())
            self.assertEqual(meta["sha256"], sha256(output))
            # A changed trace must be refused even if the robot MP4 is unchanged.
            with (root / "after/telemetry.npz").open("ab") as stream:
                stream.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "Changed telemetry"):
                compose_movie(root)

    def test_mismatched_clocks_cannot_be_composed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_fixture(root)
            path = root / "after/metadata.json"
            meta = json.loads(path.read_text())
            meta["policy_s"] = .01
            write_json(path, meta)
            with self.assertRaisesRegex(ValueError, "differ in policy_s"):
                compose_movie(root)


if __name__ == "__main__":
    unittest.main()
