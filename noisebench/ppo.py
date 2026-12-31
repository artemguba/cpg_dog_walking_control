"""On-policy PPO with ordered, full-rollout truncated BPTT for Go2.

The action is a latent Gaussian sample. The environment owns tanh, actuator
limits and posture guards. The density ratio is evaluated on the *same*
latent action under each policy. Entropy is that of the latent Gaussian.
Every done, including the end of the finite-horizon task, is terminal.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile

import torch

GAMMA = .99
LAMBDA = .95
CLIP = .2
LR = 3e-4
ENTROPY_COEF = .005
VALUE_COEF = .5
MAX_GRAD_NORM = 1.


def _log_prob(raw, mean, log_std):
    z = (raw - mean) * torch.exp(-log_std)
    return (-.5 * (z.square() + math.log(2 * math.pi)) - log_std).sum(-1)


def _surrogate_loss(ratio, advantage):
    """Use the pessimistic branch for both signs of the advantage."""
    return -torch.minimum(ratio * advantage, ratio.clamp(1. - CLIP, 1. + CLIP) * advantage).mean()


@torch.no_grad()
def _gae(reward, done, value, bootstrap):
    """Stop both TD bootstrapping and advantage recursion at each row's done."""
    advantage = torch.empty_like(reward)
    tail = torch.zeros_like(bootstrap)
    for t in reversed(range(len(reward))):
        future = torch.where(done[t], 0., bootstrap + LAMBDA * tail)
        tail = reward[t] - value[t] + GAMMA * future
        advantage[t] = tail
        bootstrap = value[t]
    return advantage, value + advantage


def _check(x, shape, reference, flag=False):
    if (not isinstance(x, torch.Tensor) or x.shape != shape or x.device != reference.device
            or x.dtype != (torch.bool if flag else reference.dtype)):
        raise ValueError(f"Expected shape {shape} on {reference.device} with matching dtype (bool={flag})")


def _save(model, path, seed, update, horizon, epochs, n):
    # Local rename avoids leaving a partially written model after interruption.
    bundle = {
        "model": model.state_dict(), "kind": model.kind, "hidden": model.hidden,
        "seed": seed, "updates": update, "horizon": horizon, "epochs": epochs, "num_envs": n,
        "transitions": n * horizon * update,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".policy-", suffix=".tmp",
                                     delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(bundle, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@torch.inference_mode(False)
@torch.enable_grad()
def train(model, env, updates, seed, output, horizon=48, epochs=4):
    """Train a supplied initialized Actor and return the final update metrics.

    The caller seeds initialization of model and environment before construction.
    The local RNG here samples raw actions independently of simulator RNG calls.
    Within each epoch, unroll all environments in order from the original
    detached hidden state. Between rollout chunks carry the behavior state,
    with no gradient through the boundary. The saved model is for evaluation.
    """
    if any(type(x) is not int or x < 1 for x in (updates, horizon, epochs)):
        raise ValueError("updates, horizon and epochs must be positive integers")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    output = Path(output)
    checkpoint, logfile = output / "policy.pt", output / "train.jsonl"
    if checkpoint.exists() or logfile.exists():
        raise FileExistsError("Refusing to overwrite an existing training run")
    model.train()
    ref = model.log_std
    n_actions = 12
    _check(ref, (n_actions,), ref)
    rng = torch.Generator(device=ref.device).manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    with torch.no_grad():
        obs, rhythm = env.reset()
        n = len(obs)
        if not n:
            raise ValueError("Expected at least one environment")
        state = model.initial(n)
    x = ref.new_empty(horizon, n, 45)
    r = ref.new_empty(horizon, n, 8)
    actions = ref.new_empty(horizon, n, n_actions)
    old_logp = ref.new_empty(horizon, n)
    rewards = torch.empty_like(old_logp)
    values = torch.empty_like(old_logp)
    dones = torch.empty_like(old_logp, dtype=torch.bool)

    with logfile.open("x", encoding="utf-8") as log:
        for update in range(1, updates + 1):
            with torch.no_grad():
                start_state = {k: v.detach().clone() for k, v in state.items()}
                for t in range(horizon):
                    _check(obs, (n, 45), ref)
                    _check(rhythm, (n, 8), ref)
                    # Isaac can reuse sensor and reward buffers at the next step.
                    x[t].copy_(obs)
                    r[t].copy_(rhythm)
                    mean, value, next_state = model(x[t], state, r[t])
                    _check(mean, (n, n_actions), ref)
                    _check(value, (n,), ref)
                    noise = torch.randn(mean.shape, generator=rng, device=ref.device, dtype=ref.dtype)
                    raw = mean + ref.exp() * noise
                    actions[t].copy_(raw)
                    values[t].copy_(value)
                    old_logp[t].copy_(_log_prob(raw, mean, ref))
                    obs, rhythm, reward, done = env.step(raw)
                    _check(reward, (n,), ref)
                    _check(done, (n,), ref, flag=True)
                    rewards[t].copy_(reward)
                    dones[t].copy_(done)
                    state = model.reset(next_state, dones[t])
                _check(obs, (n, 45), ref)
                _check(rhythm, (n, 8), ref)
                # The last observation is the next chunk's input: do not advance state twice.
                _, bootstrap, _ = model(obs, state, rhythm)
                _check(bootstrap, (n,), ref)
                advantage, returns = _gae(rewards, dones, values, bootstrap)
                if not bool(torch.isfinite(advantage).all() & torch.isfinite(old_logp).all()):
                    raise FloatingPointError("Nonfinite reward, value or policy density")
                advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)

            stats = []
            for _ in range(epochs):
                replay_state = start_state
                means, predictions = [], []
                for t in range(horizon):
                    mean, value, replay_state = model(x[t], replay_state, r[t])
                    replay_state = model.reset(replay_state, dones[t])
                    means.append(mean)
                    predictions.append(value)
                log_ratio = _log_prob(actions, torch.stack(means), ref) - old_logp
                ratio = log_ratio.exp()
                policy_loss = _surrogate_loss(ratio, advantage)
                value_loss = (torch.stack(predictions) - returns).square().mean()
                entropy = (ref + .5 * math.log(2 * math.pi * math.e)).sum()
                loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    clip_fraction = ((ratio - 1.).abs() > CLIP).float().mean()
                    approx_kl = (log_ratio.expm1() - log_ratio).mean()
                    stats.append(torch.stack([policy_loss, value_loss, entropy, clip_fraction, approx_kl, norm]))
            names = ("policy_loss", "value_loss", "entropy_raw", "clip_fraction", "approx_kl", "gradient_norm")
            row = {
                "gamma": GAMMA, "gae_lambda": LAMBDA, "clip": CLIP, "lr": LR,
                "entropy_coef": ENTROPY_COEF, "value_coef": VALUE_COEF, "max_grad_norm": MAX_GRAD_NORM,
                "update": update, "transitions": update * n * horizon, "seed": seed,
                "kind": model.kind, "num_envs": n, "horizon": horizon, "epochs": epochs,
                "reward_mean": rewards.mean().item(), "done_count": dones.sum().item(),
                **dict(zip(names, torch.stack(stats).mean(0).tolist(), strict=True)),
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if update % 25 == 0 or update == updates:
                _save(model, checkpoint, seed, update, horizon, epochs, n)
                print(f"PPO {model.kind} {update}/{updates} reward={row['reward_mean']:.5g} "
                      f"done={row['done_count']} KL={row['approx_kl']:.5g}", flush=True)
    return row
