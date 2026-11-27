import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from modules.hg_eval import Criteria, evaluate_episode, event_metrics, slice_verdict
from scripts.run_go2_hg_sweep import cells_to_run, record_rollout, summarize_slices


def trot_trace():
    t = np.arange(1600) * 0.005
    period = 0.32
    shift = period * np.array([0.0, 0.5, 0.5, 0.0])
    cycles = (t[:, None] - shift) / period
    trace = np.zeros((len(t), 16))
    trace[:, :4] = 40 * ((cycles % 1) < 0.43)
    trace[:, 4] = 0.4
    trace[:, 6:10] = (cycles % 1) * 2 * np.pi
    trace[:, 10] = 1
    trace[:, 12:] = np.floor(cycles) * period + shift
    return trace


class SweepTests(unittest.TestCase):
    def evaluate(self, trace, backend="izh", ending="completed"):
        return evaluate_episode(trace, 0.005, 1.0, 0.4, backend, ending, Criteria())

    def test_actual_trot_passes_for_both_readouts(self):
        for backend in ("phase", "izh"):
            result = self.evaluate(trot_trace(), backend)
            self.assertIs(result["cpg"]["ok"], True)
            self.assertIs(result["gait"]["ok"], True)
            self.assertAlmostEqual(result["cpg"]["period_s"][0], 0.32)

    def test_neural_rhythm_does_not_establish_trot(self):
        trace = trot_trace()
        trace[:, :4] = 50  # Standing with all feet in contact.
        result = self.evaluate(trace)
        self.assertIs(result["cpg"]["ok"], True)
        self.assertIs(result["gait"]["ok"], False)
        fallen = self.evaluate(trace[:100], ending="fall")
        self.assertIsNone(fallen["cpg"]["ok"])
        self.assertIs(fallen["gait"]["ok"], False)

    def test_extra_footfalls_fail_even_if_some_are_well_aligned(self):
        normal = np.arange(12) * 0.32
        extra = np.arange(24) * 0.16
        self.assertFalse(event_metrics([normal, normal + .16, normal + .16, extra], Criteria())["ok"])

    def test_disagreement_after_refining_h_leaves_g_unresolved(self):
        trace = trot_trace()
        control = self.evaluate(trace)
        trace[:, :4] = 50
        run = self.evaluate(trace)
        h = slice_verdict("h", run, control, control, control, Criteria())
        g = slice_verdict("g", run, control, control, control, Criteria())
        self.assertIs(h["gait"], False)
        self.assertIsNone(g["gait"])
        self.assertEqual(g["gait_reason"], "integration_refinement_unresolved")
        self.assertIs(g["cpg"], True)

    def test_missing_cells_are_unknown_in_both_series(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as path:
            output = Path(path)
            summarize_slices(output, 2, Criteria())
            rows = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(rows), 13)
            self.assertEqual(len({(r["h_ms"], r["g_ms"]) for r in rows}), 12)
            self.assertEqual(len(cells_to_run()), 20)
            self.assertTrue(all(r["gait_unknown"] == 2 and r["gait_preserved"] is None for r in rows))

    def test_recorder_excludes_autoreset_from_first_episode(self):
        force = torch.ones(2, 4, 3)
        base = SimpleNamespace(
            cpg=SimpleNamespace(_izh=None, _theta=torch.zeros(2, 4),
                                valid=torch.ones(2, dtype=torch.bool)),
            _contact_sensor=SimpleNamespace(data=SimpleNamespace(net_forces_w=force)),
            _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=torch.zeros(2, 3))),
            _feet_ids=list(range(4)), _apply_action=lambda: None,
            physics_dt=.005, num_envs=2, device="cpu", episode_length_buf=torch.zeros(2),
            reset_terminated=torch.zeros(2, dtype=torch.bool),
        )

        class Env:
            i = 0

            def reset(self):
                return None, {}

            def step(self, action):
                base._apply_action()
                base._apply_action()
                done = torch.tensor([self.i == 0, False])
                base.reset_terminated = done
                force[0] = 500
                self.i += 1
                return None, None, done, {}

        trace, ends, endings = record_rollout(Env(), base, lambda _: None, 3, 2, torch)
        self.assertEqual(ends.tolist(), [2, 6])
        self.assertEqual(endings, ["fall", "completed"])
        self.assertTrue((trace[:ends[0], 0, :4] < 2).all())
        self.assertTrue((trace[ends[0]:, 0, :4] > 800).all())
