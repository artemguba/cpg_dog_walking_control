"""CPU contract tests for the Go2 rhythm features; Isaac is not imported."""
import math
import unittest

import torch

from .rhythm import PHASE_HZ, Rhythm


class RhythmTests(unittest.TestCase):
    def test_baselines_never_receive_clock(self):
        for kind in ("gru", "snn"):
            r = Rhythm(kind, 3, "cpu", 0, True)
            self.assertIsNone(r.cpg)
            r.reset(torch.arange(3))
            r.advance()
            r.reset(torch.empty(0, dtype=torch.long))
            self.assertTrue(torch.equal(r.read(), torch.zeros(3, 8)))

    def test_phase_trot_timing_and_partial_reset(self):
        r = Rhythm("phase", 4, "cpu", 11, True)
        r.reset(torch.arange(4))
        start = r.read()
        theta = math.pi * torch.tensor([[.5, 1.5, 1.5, .5]])
        torch.testing.assert_close(start, torch.cat([theta.sin(), theta.cos()], 1).expand(4, -1))
        r.advance()
        self.assertTrue((r.cpg.clock.integration_count == 4).all())
        self.assertTrue((r.cpg.clock.delivery_count == 4).all())
        theta += math.tau * PHASE_HZ * .02
        after = r.read()
        torch.testing.assert_close(after, torch.cat([theta.sin(), theta.cos()], 1).expand(4, -1))
        r.reset(torch.tensor([3, 0, 3]))
        self.assertTrue(torch.equal(r.read()[[0, 3]], start[[0, 3]]))
        self.assertTrue(torch.equal(r.read()[1:3], after[1:3]))
        self.assertEqual(r.cpg.clock.ticks.tolist(), [0, 20000000, 20000000, 0])
        r.cpg.phase_valid[0, 1] = False
        r.cpg._theta[1, 2] = torch.nan
        self.assertTrue(torch.equal(r.read()[:2], torch.zeros(2, 8)))

    def test_phase_restoring_coupling(self):
        r = Rhythm("phase", 1, "cpu", 1, False)
        r.reset(torch.arange(1))
        r.cpg._theta[0, 0] += .2
        r.cpg._held_theta.copy_(r.cpg._theta)
        r.advance()
        delta = float(r.cpg._theta[0, 0] - r.cpg._theta[0, 3])
        self.assertLess(delta, .2)
        self.assertGreater(delta, 0.)

    def test_izh_seeded_features_and_clocks(self):
        state = torch.get_rng_state()
        with torch.inference_mode():
            r = Rhythm("izh", 3, "cpu", 50001, False)
            r.reset(torch.arange(3))
        other = Rhythm("izh", 3, "cpu", 50001, False)
        other.reset(torch.tensor([2, 0, 1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        core = r.cpg._izh
        self.assertTrue(torch.equal(core.v, other.cpg._izh.v))
        self.assertTrue((r.read() == 0).all())
        self.assertTrue((core.current == 5.).all())
        for _ in range(11):
            r.advance()
        self.assertTrue((r.cpg.clock.integration_count == 4400).all())
        self.assertTrue((r.cpg.clock.delivery_count == 2200).all())
        self.assertTrue((r.cpg._r == 1.5).all())
        self.assertTrue((core.burst_count >= 2).all())
        self.assertTrue(r.cpg.valid.all())
        before = r.read()
        phase = core.phase_readout()[0]
        self.assertTrue(torch.equal(before, torch.cat([phase.sin(), phase.cos()], 1)))
        r.reset(torch.empty(0, dtype=torch.long))
        self.assertTrue(torch.equal(r.read(), before))
        r.reset(torch.tensor([2, 0]))
        self.assertTrue(torch.equal(r.read()[1], before[1]))
        self.assertTrue((r.read()[[2, 0]] == 0).all())
        self.assertTrue((core.current == 5.).all())
        self.assertEqual(r.cpg.clock.ticks.tolist(), [0, 220000000, 0])
        r.advance()
        self.assertEqual(r.cpg.clock.ticks.tolist(), [20000000, 240000000, 20000000])

    def test_invalid_args(self):
        with self.assertRaises(ValueError):
            Rhythm("izh", 1, "cpu", 1, True)
        with self.assertRaises(ValueError):
            Rhythm("other", 1, "cpu", 1, False)
        phase = Rhythm("phase", 2, "cpu", 1, False)
        with self.assertRaises(IndexError):
            phase.reset(torch.tensor([-1]))
        with self.assertRaises(TypeError):
            phase.reset(torch.tensor([False, True]))


if __name__ == "__main__":
    unittest.main()
