"""Run the fixed Go2 controller independently of Kit, and optionally store replay inputs."""
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from modules.drive_probe import current_to_policy_action
from modules.hg_eval import Criteria
from modules.multiclock_cpg import MultiClockCPG
from ..protocol import controller_options, finish_clock
from ..events import burst_score
from ..neural import _score
from .precompute_cpg import precompute, FRAME_S
from .plan_store import save_plan


def initial(job):
    n, device = job["num_envs"], job["device"]
    cpg = MultiClockCPG(device=device, num_envs=n, backend="izh", topology=job["topology"],
                        coupling_strength=job["gain"], izh_config={"seed": job["seed"]},
                        **controller_options(job["pair_ms"]))
    finish_clock(cpg, job["pair_ms"])
    # The tonic Go2 task uses fixed initialization and action_scale=0.5.
    # The constructor has already performed the same first neural draw.
    cpg._r.fill_(1.5)
    action = torch.zeros(n, 12, device=device)
    action[:, :4] = job["amplitude"]
    action[:, 8:] = current_to_policy_action(job["current"], current_gain=cpg._izh.cfg.current_gain,
                                              omega_range=cpg.cfg.omega_range, action_scale=.5)
    cpg.latch_actions(action * .5)
    return cpg


@torch.inference_mode()
def run_fast(job):
    n, seconds, warmup = job["num_envs"], job["seconds"], job["warmup"]
    frames = round(seconds / FRAME_S)
    cpg = initial(job)
    core = cpg._izh
    begin = time.monotonic()
    p = precompute(cpg, frames, job["engine"])
    if core.v.is_cuda:
        torch.cuda.synchronize(core.v.device)
    elapsed = time.monotonic() - begin
    extra = {}
    if job.get("plan_dir"):
        extra = save_plan(cpg, frames, job["engine"], job["plan_dir"], p)
    def series(start, end):
        return torch.cat([start.unsqueeze(0), end[:-1]], dim=0).cpu().numpy()
    phase, _, valid = core.phase_readout()
    t = np.arange(frames) * FRAME_S
    raw = dict(time_s=t, theta=series(phase, p.theta), phase_valid=series(valid, p.phase_valid),
               last_onset_ms=series(core.last_onset_ms, p.last_onset_ms),
               numerical_failure=series(core.numerical_failure, p.numerical_failure),
               final_failure=p.numerical_failure[-1].cpu().numpy(),
               initial_v=core.v.cpu().numpy(), initial_u=core.u.cpu().numpy(),
               current=core.current.cpu().numpy())
    raw["valid"] = raw["phase_valid"].all(2)
    if job["save_traces"]:
        np.savez_compressed(Path(job["folder"]) / "trace.npz", **raw)
    criteria = Criteria(**job["criteria"])
    episodes = []
    for i in range(n):
        failed = raw["final_failure"][i]
        onsets = raw["last_onset_ms"][:, i]
        episodes.append(dict(
            rhythm=burst_score(onsets * .001, failed, warmup, seconds, criteria),
            cpg=_score(t, onsets, raw["valid"][:, i], failed, warmup, criteria),
            gait={"ok": None, "reason": "not_simulated"}, ending="completed"))
    signature = hashlib.sha256(raw["initial_v"].tobytes()+raw["initial_u"].tobytes()).hexdigest()
    return dict(episodes=episodes, diagnostics=dict(scope="neural_only", engine=job["engine"],
                precompute_wall_s=elapsed, frames=frames, sample_period_s=FRAME_S,
                integration_steps=int(p.integration_count[-1, 0]), deliveries=int(p.delivery_count[-1, 0]),
                initial_state_sha256=signature, current_actual=float(raw["current"][0,0]),
                numerical_failures=int(raw["final_failure"].sum()), **extra))

