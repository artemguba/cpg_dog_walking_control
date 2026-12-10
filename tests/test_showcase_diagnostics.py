"""Distinguish unavailable neural readout, actual holds and missing old telemetry."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from modules.showcase_diagnostics import analyse_trace, diagnose_job
from modules.training_capture import sha256, write_json


def fixture():
    trace = {"time_s": np.arange(5) * .02, "phase_valid": np.ones((5, 4), dtype=bool),
             "phase": np.zeros((5, 4)), "spikes": np.ones((5, 8)), "contacts": np.ones((5, 4)),
             "vx": np.zeros(5), "episode_resets": np.zeros(5, int), "numerical_failure": np.zeros(5, bool)}
    trace["spikes"][0] = np.nan
    return trace, {"speed_m_s": .4, "stage": "after", "controller": {}}


class ShowcaseDiagnosticsTests(unittest.TestCase):
    def test_neural_clock_is_checked_independently_of_spike_presence(self):
        trace, meta = fixture()
        trace["neural_time_ms"] = 1000. + trace["time_s"] * 1000.
        self.assertAlmostEqual(analyse_trace(trace, meta)["neural_clock_max_interval_error_ms"], 0.)
        trace["neural_time_ms"][:] = 1000.
        report = analyse_trace(trace, meta)
        self.assertAlmostEqual(report["neural_clock_max_interval_error_ms"], 20.)
        self.assertTrue(any("Нейронные часы" in text for text in report["findings"]))

    def test_motion_in_telemetry_is_not_diagnosed_as_stationary_body(self):
        trace, meta = fixture()
        trace["vx"][:] = .35
        trace["contacts"] = np.repeat(np.array([1., 0., 1., 0., 1.])[:, None], 4, axis=1)
        report = analyse_trace(trace, meta)
        self.assertFalse(any("Скорость мала" in text for text in report["findings"]))
        self.assertTrue(any("рендеринге" in text for text in report["findings"]))

    def test_one_missing_module_is_not_four_valid_phases(self):
        trace, meta = fixture()
        trace["phase_valid"][:, 1] = False
        report = analyse_trace(trace, meta)
        self.assertEqual(report["all_four_phase_valid_fraction"], 0.)
        self.assertEqual(report["phase_valid_fraction_FL_FR_RL_RR"], [1., 0., 1., 1.])
        self.assertIsNone(report["standing_guard_enabled"])
        self.assertIn("standing_hold", report["missing_diagnostics"])
        self.assertNotIn("standing_hold_fraction", report)
        self.assertTrue(any("При включённой защите" in text for text in report["findings"]))

    def test_reset_jumps_are_not_counted_as_joint_motion_or_forward_velocity(self):
        trace, meta = fixture()
        trace["episode_resets"] = np.array([0, 0, 1, 1, 1])
        trace["vx"][2] = 100.
        trace["joint_pos"] = np.repeat(np.array([0., .01, 12., 12.01, 12.02])[:, None], 12, axis=1)
        report = analyse_trace(trace, meta)
        self.assertEqual(report["mean_vx_m_s"], 0.)
        self.assertEqual(report["episode_resets"], 1)
        np.testing.assert_allclose(report["joint_pos_max_episode_range"], .02, atol=1e-10)

    def test_measured_hold_and_unknown_spike_bins_keep_their_meaning(self):
        trace, meta = fixture()
        trace["standing_hold"] = np.ones(5, bool)
        trace["command_valid"] = np.zeros(5, bool)
        trace["spikes"][:, 0] = np.nan
        meta["controller"]["hold_standing_until_cpg_valid"] = True
        report = analyse_trace(trace, meta)
        self.assertEqual(report["standing_hold_fraction"], 1.)
        self.assertEqual(report["command_valid_fraction"], 0.)
        self.assertIsNone(report["observed_spikes_by_neuron"][0])
        self.assertEqual(report["known_spike_bin_fraction_by_neuron"][0], 0.)
        self.assertTrue(any("преобладает защитное" in text for text in report["findings"]))

    def test_wrong_checkpoint_and_modified_telemetry_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "after"
            stage.mkdir()
            trace, meta = fixture()
            path = stage / "telemetry.npz"
            np.savez_compressed(path, **trace)
            meta.update(telemetry_sha256=sha256(path), checkpoint_sha256="actual")
            write_json(stage / "metadata.json", meta)
            write_json(root / "training.json", {"final_sha256": "wrong"})
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                diagnose_job(root)
            write_json(root / "training.json", {"final_sha256": "actual"})
            self.assertEqual(diagnose_job(root)["stage"], "after")
            with path.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                diagnose_job(root)


if __name__ == "__main__":
    unittest.main()
