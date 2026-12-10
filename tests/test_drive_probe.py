"""Verify intervention currents through the actual CPG mapping and protect original results."""
from contextlib import nullcontext, redirect_stdout, redirect_stderr
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from modules.cpg import CPGCfg
from modules.drive_probe import apply_drive_probe, current_to_policy_action
from modules.multiclock_cpg import MultiClockCPG
from modules.showcase_video import compose_movie
from modules.training_capture import write_json
from scripts.render_go2_showcase import main as render_main
from scripts.run_go2_drive_probe import main as probe_main, probe_command


class DriveProbeTests(unittest.TestCase):
    def test_requested_currents_reach_actual_neurons_without_synthetic_phase(self):
        cpg = MultiClockCPG(num_envs=2, backend="izh", topology="full", h_s=.00005, g_s=.0001)
        raw = torch.arange(48, dtype=torch.float32).reshape(2, 24) / 100.
        initial = raw.clone()
        for current in (0., 2., 5., 8.):
            value = current_to_policy_action(current, current_gain=cpg._izh.cfg.current_gain,
                omega_range=CPGCfg.omega_range, action_scale=.5)
            changed = apply_drive_probe(raw, value)
            cpg.latch_actions(changed[:, :12] * .5)
            torch.testing.assert_close(cpg._izh.current, torch.full((2, 4), current))
            torch.testing.assert_close(changed[:, :8], raw[:, :8], rtol=0, atol=0)
            torch.testing.assert_close(changed[:, 12:], raw[:, 12:], rtol=0, atol=0)
            self.assertFalse(cpg.valid.any())
            self.assertEqual(int(cpg._izh.spike_count.sum()), 0)
        torch.testing.assert_close(raw, initial, rtol=0, atol=0)

    def test_out_of_range_or_invalid_current_cannot_silently_change_the_mapping(self):
        settings = {"current_gain": 5. / (math.tau * 3), "omega_range": (0., math.tau * 6), "action_scale": .5}
        self.assertAlmostEqual(current_to_policy_action(5., **settings), 0.)
        for current in (-1., 11., math.nan):
            with self.assertRaises(ValueError):
                current_to_policy_action(current, **settings)

    def test_probe_does_not_hide_nonfinite_policy_output(self):
        actions = torch.zeros(1, 24)
        actions[0, 9] = torch.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            apply_drive_probe(actions, 0.)

    def test_telemetry_only_entrypoint_does_not_enable_cameras(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(sys, "argv", [
            "render_go2_showcase.py", "--manifest", "unused.json", "--telemetry-only", "--probe-current", "5",
            "--output", str(Path(directory) / "new")
        ]), patch("modules.kit_startup.kit_first", return_value=nullcontext()) as kit, patch(
            "scripts.render_go2_showcase.record"
        ) as record:
            render_main()
        self.assertNotIn("--video", kit.call_args.args[0])
        self.assertNotIn("--enable_cameras", kit.call_args.args[0])
        self.assertTrue(kit.call_args.kwargs["force_headless"])
        self.assertEqual(record.call_args.args[0].probe_current, 5.)

    def test_intervention_refuses_to_overwrite_an_original_recording(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(sys, "argv", [
            "render_go2_showcase.py", "--manifest", "unused.json", "--probe-current", "5", "--output", directory
        ]), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            render_main()
        self.assertEqual(error.exception.code, 2)

    def test_modified_input_cannot_be_montaged_as_original_policy_performance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "training.json", {"status": "completed"})
            write_json(root / "before/metadata.json", {"probe": None})
            write_json(root / "after/metadata.json", {"probe": {"kind": "fixed_tonic_current"}})
            with self.assertRaisesRegex(ValueError, "Diagnostic interventions"):
                compose_movie(root)

    def test_paired_commands_share_checkpoint_clocks_and_seed_and_never_request_training(self):
        settings = {"seconds": 2., "warmup_seconds": 1., "seed": 1, "speed": .4, "device": "cuda:0"}
        baseline = probe_command(Path("job"), Path("baseline"), settings)
        changed = probe_command(Path("job"), Path("fixed"), settings, 5.)
        for flag in ("--manifest", "--seconds", "--warmup-seconds", "--seed", "--speed", "--device"):
            self.assertEqual(baseline[baseline.index(flag) + 1], changed[changed.index(flag) + 1])
        self.assertNotIn("--probe-current", baseline)
        self.assertIn("--probe-current", changed)
        self.assertNotIn("train", baseline)
        self.assertIn("--telemetry-only", baseline)

    def test_paired_driver_keeps_distinct_results_and_completes_without_ppo(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            job = root / "trained"
            write_json(job / "training.json", {"status": "completed", "controller": {
                "cpg_backend": "izh", "physics_s": .005, "decimation": 4}})
            write_json(job / "job.json", {"settings": {"seed": 7, "speed": .4}})
            result = {"all_four_phase_valid_fraction": 0., "standing_hold_fraction": 1.,
                      "mean_vx_m_s": 0., "contact_transitions_FL_FR_RL_RR": [0, 0, 0, 0], "neural_current_mean": [1.] * 4}
            with patch("scripts.run_go2_drive_probe.run_logged") as launched, patch(
                "scripts.run_go2_drive_probe.diagnose_job", return_value=result
            ):
                probe_main(["--job", str(job), "--output", str(root / "probe")])
            self.assertEqual(launched.call_count, 2)
            report = json.loads((root / "probe/probe_job.json").read_text())
            self.assertEqual(report["status"], "completed")
            self.assertEqual(set(report["trials"]), {"baseline", "fixed_current"})
            self.assertEqual(report["settings"]["seed"], 7)


if __name__ == "__main__":
    unittest.main()
