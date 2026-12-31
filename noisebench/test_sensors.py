"""Causality, field layout and ensemble checks at the two actor boundaries."""
import math
import unittest

import torch

from noisebench.sensors import (
    Case, DROPS, DT, TAUS, SensorStream, cases, observation45, starts, tonic_observation,
)


def stream(name, times=(4, 7), seed=8, robust=False):
    case = next(c for c in cases("stress") if c.name == name)
    return SensorStream(case, torch.as_tensor(times), seed, robust=robust)


def sample(k, n=2):
    """Every field, time and row is distinguishable."""
    return (torch.arange(30 * n, dtype=torch.float32) + 1000 * (k + 1)).reshape(n, 30)


class SensorTests(unittest.TestCase):
    def test_exact_hold_both_endpoints_and_packet_age(self):
        self.assertEqual(DROPS, (1, 2, 3, 4, 6, 10))
        for m in DROPS:
            s = stream("hold" + str(m), times=(1, 300))
            for k in range(302 + m):
                clean = sample(k)
                got = s.sample(clean)
                for i, t in enumerate((1, 300)):
                    age = k - t + 1 if t <= k < t + m else 0
                    self.assertEqual(int(s.age[i]), age)
                    self.assertTrue(torch.equal(got[i], sample(k - age)[i]))
                self.assertTrue(torch.equal(clean, sample(k)))
                got.fill_(-1.)  # consumer cannot corrupt the held packet

    def test_partial_reset_is_local_for_all_faults(self):
        for case in cases("stress"):
            s, ref = stream(case.name), stream(case.name)
            for k in range(9):
                self.assertTrue(torch.equal(s.sample(sample(k)), ref.sample(sample(k))))
            s.reset(torch.tensor([True, False]))
            self.assertEqual(s.k.tolist(), [0, 9])
            self.assertEqual(int(s.age[0]), 0)
            for k in range(9, 17):
                a, b = s.sample(sample(k)), ref.sample(sample(k))
                self.assertTrue(torch.equal(a[1], b[1]), case.name)
                if k < 13:
                    self.assertTrue(torch.equal(a[0], sample(k)[0]), case.name)
                if k == 13 and case.name == "delay3":
                    self.assertTrue(torch.equal(a[0], sample(10)[0]))

    def test_delayed_frozen_and_mechanical_arms(self):
        for name in ("clean", "delay3", "freeze", "kick", "kick_hold4"):
            s = stream(name)
            for k in range(18):
                got = s.sample(sample(k))
                for i, t in enumerate((4, 7)):
                    source = k
                    if name == "delay3" and k >= t:
                        source = k - 3
                    if (name == "freeze" and k >= t) or (name == "kick_hold4" and t <= k < t + 4):
                        source = t - 1
                    self.assertTrue(torch.equal(got[i], sample(source)[i]), name)
                    self.assertEqual(int(s.age[i]), k - source)

    def test_45_packet_and_88_tonic_policy_layout(self):
        s = stream("hold3", (2, 4))
        for k in range(8):
            cmd = torch.full((2, 3), 0.2 * k)
            prev = torch.full((2, 12), 0.3 * k)
            clean = sample(k)
            expected = clean.clone()
            for i, t in enumerate((2, 4)):
                if t <= k < t + 3:
                    expected[i] = sample(t - 1)[i]
            packed = observation45(expected, cmd, prev)
            self.assertEqual(packed.shape, (2, 45))
            for a, b in ((packed[:, :3], expected[:, :3] * .25), (packed[:, 3:6], expected[:, 3:6]),
                         (packed[:, 6:9], cmd), (packed[:, 9:21], expected[:, 6:18]),
                         (packed[:, 21:33], expected[:, 18:30] * .05), (packed[:, 33:], prev)):
                self.assertTrue(torch.equal(a, b))
            x = torch.cat((clean, torch.full((2, 58), k + .5)), dim=1)
            obs = {"policy": x.clone(), "critic": x + 123.}
            result = tonic_observation(obs, s)
            self.assertTrue(torch.equal(obs["policy"], x))
            self.assertTrue(torch.equal(result["critic"], x + 123.))
            self.assertTrue(torch.equal(result["policy"][:, :30], expected))
            self.assertTrue(torch.equal(result["policy"][:, 30:], x[:, 30:]))

    def test_stationary_ou_and_white_on_first_active_tick(self):
        # 24,576 independent scalar pairs per tau. No burn-in granted here.
        n = 8192
        x = torch.zeros(n, 30)
        for tau in (0, *TAUS):
            s = stream(f"ou{tau}" if tau else "white", torch.ones(n, dtype=torch.long))
            self.assertTrue(torch.equal(s.sample(x), x))
            y0, y1 = s.sample(x), s.sample(x)
            self.assertTrue(torch.equal(y0[:, 3:], x[:, 3:]))
            a, b = y0[:, :3].reshape(-1) / .03, y1[:, :3].reshape(-1) / .03
            for z in (a, b):
                self.assertAlmostEqual(float(z.mean()), 0., delta=.035)
                self.assertAlmostEqual(float(z.std()), 1., delta=.035)
            rho = math.exp(-1000 * DT / tau) if tau else 0.
            self.assertAlmostEqual(float(torch.corrcoef(torch.stack((a, b)))[0, 1]), rho, delta=.04)

    def test_drift_diffusion_scales_with_time(self):
        n = 4096
        x = torch.zeros(n, 30)
        s = stream("drift", torch.ones(n, dtype=torch.long))
        self.assertTrue(torch.equal(s.sample(x), x))
        for k in range(1, 17):
            y = s.sample(x)
            if k in (1, 16):
                self.assertTrue(torch.equal(y[:, 3:], x[:, 3:]))
                ratio = float(y[:, :3].std()) / (.01 * math.sqrt(k * DT))
                self.assertAlmostEqual(ratio, 1., delta=.05)

    def test_targeted_changes_and_sign_bit(self):
        x = sample(0) / 1234.
        x[:, 0] = torch.tensor([.75, -1.25])
        x[:, 3:6] = torch.tensor([0., 0., -1.])
        for name in ("transient", "impulse", "encoder", "bias", "quantize", "tilt"):
            s = stream(name, times=(1, 1))
            self.assertTrue(torch.equal(s.sample(x), x))
            for tick in (1, 2):
                y, expected = s.sample(x), x.clone()
                if name == "transient" and tick == 1:
                    expected[:, 0].neg_()
                    diff = y.view(torch.int32) ^ x.view(torch.int32)
                    self.assertEqual(diff[:, 0].tolist(), [-2**31, -2**31])
                elif name == "impulse" and tick == 1:
                    expected[:, 0] += 3.
                elif name == "bias":
                    expected[:, 0] += .08
                elif name == "encoder":
                    expected[:, 6] += .08
                elif name == "quantize":
                    expected[:, 6:18] = (x[:, 6:18] * 100).round() / 100
                elif name == "tilt":
                    expected[:, 4] = math.sin(.08)
                    expected[:, 5] = -math.cos(.08)
                torch.testing.assert_close(y, expected, rtol=0., atol=2e-7)

    def test_global_rng_and_robust_streams(self):
        global_before = torch.random.get_rng_state()
        n = 1024
        t = starts(n, 21, "primary", "cpu")
        self.assertTrue(torch.equal(t, starts(n, 21, "primary", "cpu")))
        self.assertTrue(((250 <= t) & (t <= 1000)).all())
        self.assertFalse(torch.equal(t, starts(n, 22, "primary", "cpu")))
        s, ref = (stream("clean", t, robust=True) for _ in range(2))
        self.assertTrue(((s.start >= 100) & (s.start <= 750)).all())
        self.assertEqual(set(s.m.tolist()), {0, *DROPS})
        self.assertEqual(set((2 * s.noise.long() + (s.m > 0)).tolist()), {0, 1, 2, 3})
        x = torch.zeros(n, 30)
        self.assertTrue(torch.equal(s.sample(x), ref.sample(x)))
        done = torch.arange(n) % 2 == 0
        s.reset(done)
        for field in ("m", "noise", "start", "k"):
            self.assertTrue(torch.equal(getattr(s, field)[~done], getattr(ref, field)[~done]))
        self.assertTrue(torch.equal(s.sample(x)[~done], ref.sample(x)[~done]))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), global_before))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            starts(10, 1, "typo", "cpu")
        with self.assertRaises(ValueError):
            stream("delay3", (2, 4))
        with self.assertRaises(ValueError):
            observation45(sample(0), torch.zeros(2, 3), torch.zeros(2, 11))
        for t in (torch.tensor([0]), torch.tensor([1.]), torch.tensor([[2]])):
            with self.assertRaises(ValueError):
                SensorStream(Case("clean"), t, 1)
        with self.assertRaises(ValueError):
            stream("white", robust=True)
        with self.assertRaises(ValueError):
            SensorStream(Case("hold4", hold=5), torch.tensor([1]), 1)
        s = stream("clean")
        with self.assertRaises(ValueError):
            s.sample(torch.zeros(2, 45))
        with self.assertRaises(ValueError):
            s.reset(torch.zeros(2))
        with self.assertRaises(ValueError):
            tonic_observation({"policy": torch.zeros(2, 45)}, s)
        with self.assertRaises(ValueError):
            tonic_observation({"policy": torch.zeros(2, 88)}, s)


if __name__ == "__main__":
    unittest.main()
