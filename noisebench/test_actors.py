import io
import unittest

import torch

from noisebench.actors import Actor


KINDS = ("izh", "phase", "gru", "snn")


class ActorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        theta = torch.randn(7, 4)
        self.rhythm = torch.cat((theta.sin(), theta.cos()), dim=1)
        self.obs = torch.randn(7, 45)

    def test_equal_budgets_and_checkpoint_round_trip(self):
        for width in (16, 64):
            budgets = set()
            for name in KINDS:
                net = Actor(name, width)
                budgets.add(sum(p.numel() for p in net.parameters() if p.requires_grad))
                mean, value, state = net(self.obs, net.initial(7), self.rhythm)
                self.assertEqual((mean.shape, value.shape, net.log_std.shape), ((7, 12), (7,), (12,)))
                self.assertEqual(set(state), {"gru": {"h"}, "snn": {"v", "spike"}}.get(name, set()))
                stream = io.BytesIO()
                torch.save(net.state_dict(), stream)
                stream.seek(0)
                other = Actor(name, width)
                other.load_state_dict(torch.load(stream, weights_only=True))
                actual = other(self.obs, other.initial(7), self.rhythm)
                torch.testing.assert_close(actual, (mean, value, state), rtol=0, atol=0)
            self.assertEqual(len(budgets), 1)

    def test_partial_reset_cuts_only_terminated_gradients(self):
        done = torch.tensor([True, False, False, True, True, False, True])
        for name in KINDS:
            net = Actor(name, 16).double()
            state = net.initial(7)
            for x in state.values():
                self.assertEqual(x.dtype, torch.float64)
                x.fill_(1).requires_grad_()
            new = net.reset(state, done)
            for key, x in new.items():
                self.assertTrue((x[done] == 0).all() and (x[~done] == 1).all())
                self.assertTrue((state[key] == 1).all())
                x.sum().backward()
                self.assertTrue((state[key].grad == x).all())

    def test_cpg_decoder_and_invalid_phase_guard(self):
        models = []
        for name in ("phase", "izh"):
            torch.manual_seed(121)
            models.append(Actor(name))
        outputs = [m(self.obs, {}, self.rhythm) for m in models]
        torch.testing.assert_close(*outputs, rtol=0, atol=0)
        rhythm = self.rhythm.clone()
        rhythm[0, [0, 4]] = 0
        rhythm[1, 2] = torch.nan
        rhythm[2, 4] = torch.inf
        rhythm[3].mul_(2)
        for net in models:
            mean, value, _ = net(self.obs, {}, rhythm)
            self.assertTrue(torch.isfinite(value).all())
            self.assertTrue((mean[:4] == 0).all())
            torch.testing.assert_close(mean[4:], outputs[0][0][4:])
            mean.sum().backward()
            self.assertTrue(torch.isfinite(net.head.weight.grad).all())
            # At the lift apex there should be calf flexion on the correct legs.
            with torch.no_grad():
                net.head.weight.zero_()
            trot = torch.tensor([[1., -1., -1., 1., 0., 0., 0., 0.]])
            action = net(self.obs[:1], {}, trot)[0].reshape(4, 3)
            self.assertTrue((action[:, 0] == 0).all())
            self.assertTrue((action[[0, 3], 1] > 0).all())
            self.assertTrue((action[[0, 3], 2] < 0).all())
            self.assertTrue((action[[1, 2]] == 0).all())

    def test_direct_actors_ignore_rhythm_and_respond_to_history(self):
        for name in ("gru", "snn"):
            net = Actor(name, 16)
            fresh = net.initial(7)
            obs = self.obs * 3
            first = net(obs, fresh, None)
            torch.testing.assert_close(first, net(obs, fresh, self.rhythm * float("nan")))
            second = net(obs, first[2], self.rhythm)
            self.assertFalse(torch.equal(first[0], second[0]))
            if name == "snn":
                spikes = first[2]["spike"]
                self.assertEqual(set(spikes.unique().tolist()), {0., 1.})
                self.assertTrue((first[2]["v"][spikes.bool()] == 0).all())

    def test_unrolled_gradients_include_recurrent_feedback(self):
        for name in KINDS:
            net = Actor(name, 16)
            state = net.initial(7)
            xs = [torch.randn_like(self.obs, requires_grad=True) for _ in range(6)]
            for x in xs:
                mean, value, state = net(2 * x, state, self.rhythm)
            loss = mean.square().mean() + value.square().mean() + net.log_std.exp().mean()
            loss.backward()
            for key, p in net.named_parameters():
                self.assertIsNotNone(p.grad, (name, key))
                self.assertTrue(torch.isfinite(p.grad).all(), (name, key))
                self.assertGreater(float(p.grad.abs().max()), 0., (name, key))
            if name in ("gru", "snn"):
                self.assertGreater(float(xs[0].grad.abs().max()), 0.)

    @torch.no_grad()
    def test_snn_activity_at_nominal_rest(self):
        obs = torch.zeros(1, 45)
        obs[:, 5] = -1
        obs[:, 6] = 0.4
        for seed in range(5):
            torch.manual_seed(seed)
            net = Actor("snn")
            state = net.initial(1)
            events = []
            for _ in range(50):
                _, _, state = net(obs, state, None)
                events.append(state["spike"])
            rate = torch.stack(events).mean().item()
            self.assertTrue(0.01 < rate < 0.5, (seed, rate))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Actor("bogus")
        with self.assertRaises(ValueError):
            Actor("snn", hidden=-1)
        net = Actor("phase")
        with self.assertRaises(ValueError):
            net(self.obs[:, :43], {}, self.rhythm)
        with self.assertRaises(ValueError):
            net(self.obs, {}, self.rhythm[:5])
        with self.assertRaises(ValueError):
            net.reset({}, torch.zeros(7))


if __name__ == "__main__":
    unittest.main()
