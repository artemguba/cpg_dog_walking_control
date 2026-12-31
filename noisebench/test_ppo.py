"""CPU contract tests for recurrent PPO, independent of Isaac Lab."""
import json
import math

import pytest
import torch

from noisebench.ppo import GAMMA, LAMBDA, _gae, _log_prob, _surrogate_loss, train


class Toy:
    """Reusable env buffers, asynchronous terminal/reset and destructive actions."""

    def __init__(self):
        self.x, self.r = torch.zeros(2, 45), torch.zeros(2, 8)
        self.r[:, 4:] = 1.
        self.done = torch.zeros(2, dtype=torch.bool)
        self.reward = torch.zeros(2)
        self.k = 0

    def reset(self):
        return self.x, self.r

    def step(self, raw):
        assert raw.shape == (2, 12) and not raw.requires_grad
        self.k += 1
        self.x.fill_(self.k / 10.)
        self.done[:] = torch.tensor([self.k % 2 == 0, self.k % 3 == 0])
        self.reward.copy_(1. - (raw.tanh() - .25).square().mean(-1))
        raw.fill_(math.nan)
        return self.x, self.r, self.reward, self.done


class Probe(torch.nn.Module):
    """Trace replay order and confirm gradients reach recurrent weights."""

    kind, hidden = "probe", 1

    def __init__(self):
        super().__init__()
        self.log_std = torch.nn.Parameter(torch.zeros(12))
        self.mix = torch.nn.Parameter(torch.tensor(.2))
        self.trace = []

    def initial(self, n):
        return {"h": torch.zeros(n)}

    def reset(self, state, done):
        return {"h": torch.where(done, 0., state["h"])}

    def forward(self, obs, state, rhythm):
        self.trace.append((torch.is_grad_enabled(), obs[:, 0].tolist(), state["h"].tolist()))
        h = self.mix * state["h"] + obs[:, 0] + .1
        return h[:, None].expand(-1, 12), h, {"h": h}


def test_gae_per_row_terminal_no_reset_value_and_partial_bootstrap():
    reward = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    value = torch.tensor([[.1, .2], [.3, .4], [.5, .6]])
    done = torch.tensor([[False, True], [True, False], [False, True]])
    adv, ret = _gae(reward, done, value, torch.tensor([7., math.nan]))
    expected = torch.tensor([
        [.9 + GAMMA * (.3 + LAMBDA * 2.7), 1.8],
        [2.7, 3.6 + GAMMA * (.6 + LAMBDA * 5.4)],
        [4.5 + GAMMA * 7., 5.4],
    ])
    torch.testing.assert_close(adv, expected)
    torch.testing.assert_close(ret, expected + value)


def test_ppo_clipping_is_one_sided_by_advantage_sign():
    ratio = torch.tensor([.6, 1.4, .6, 1.4], requires_grad=True)
    advantage = torch.tensor([1., 1., -1., -1.])
    loss = _surrogate_loss(ratio, advantage)
    assert loss.item() == pytest.approx(-(.6 + 1.2 - .8 - 1.4) / 4.)
    loss.backward()
    torch.testing.assert_close(ratio.grad, torch.tensor([-.25, 0., 0., .25]))


def test_gaussian_density_unsquashed():
    mean, raw, s = torch.randn(4, 2, 12), torch.randn(4, 2, 12) * 2., torch.linspace(-.9, .2, 12)
    expected = torch.distributions.Normal(mean, s.exp()).log_prob(raw).sum(-1)
    torch.testing.assert_close(_log_prob(raw, mean, s), expected)


def test_replay_preserves_history_reset_and_rollout_boundary(tmp_path):
    policy = Probe()
    row = train(policy, Toy(), 2, 80, tmp_path, horizon=4, epochs=2)
    assert row["transitions"] == 16 and row["done_count"] == 3
    assert policy.mix.item() != torch.tensor(.2).item()
    assert len(policy.trace) == 2 * (4 + 1 + 8)
    for i in (0, 13):
        for j in range(4):
            sample = policy.trace[i + j]
            replay = policy.trace[i + j + 5]
            assert not sample[0] and replay[0]
            assert sample[1:] == replay[1:]
        assert policy.trace[i + 5][1:] == policy.trace[i + 9][1:]
    assert policy.trace[2][2][0] == 0. and policy.trace[2][2][1] > 0.
    assert policy.trace[3][2][1] == 0.
    assert policy.trace[4][1:] == policy.trace[13][1:]
    assert policy.trace[13][2][1] > 0.
    lines = (tmp_path / "train.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[-1]) == row
    saved = torch.load(tmp_path / "policy.pt", map_location="cpu", weights_only=True)
    assert saved["updates"] == 2 and saved["seed"] == 80
    torch.testing.assert_close(saved["model"], policy.state_dict())
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        train(policy, Toy(), 1, 80, tmp_path)


def test_reproducibility_and_finite_checks(tmp_path):
    results = []
    for i in range(2):
        out = tmp_path / str(i)
        out.mkdir()
        torch.manual_seed(500 + i)
        results.append(train(Probe(), Toy(), 1, 12, out, horizon=4, epochs=2))
    assert results[0] == results[1]

    class Broken(Toy):
        def step(self, raw):
            result = super().step(raw)
            self.reward[1] = math.nan
            return result

    with pytest.raises(FloatingPointError):
        train(Probe(), Broken(), 1, 12, tmp_path, horizon=2)
    assert not (tmp_path / "policy.pt").exists()


@pytest.mark.parametrize("kind", ["izh", "phase", "gru", "snn"])
def test_real_actor_updates(tmp_path, kind):
    from noisebench.actors import Actor

    torch.manual_seed(19)
    policy = Actor(kind, hidden=64)
    old = {name: p.detach().clone() for name, p in policy.named_parameters()}
    result = train(policy, Toy(), 2, 19, tmp_path, horizon=4, epochs=2)
    assert result["transitions"] == 16 and math.isfinite(result["gradient_norm"])
    assert not torch.equal(policy.head.bias, old["head.bias"])
    assert not torch.equal(policy.critic[-1].bias, old["critic.4.bias"])
    assert not torch.equal(policy.log_std, old["log_std"])
    saved = torch.load(tmp_path / "policy.pt", weights_only=True)
    Actor(saved["kind"], hidden=saved["hidden"]).load_state_dict(saved["model"])
