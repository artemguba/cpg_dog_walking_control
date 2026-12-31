"""Headless Isaac Lab worker. Import this module only after Kit has started."""
from __future__ import annotations

from copy import deepcopy
from importlib.metadata import version
import math

import torch

from intels00.isaac import TASK, configure
from modules.lab_compat import as_torch
from modules.tonic_locomotion import tonic_observation_motion
from modules.training_capture import sha256, write_json

from .actors import Actor
from .bridge import LEGS, Matched, Tonic, seed_all
from .sensors import Case, DT, starts
from .trials import evaluate


def direct_scene(cfg, rough):
    """Reuse the repository's DirectRLEnv / contact / reset implementation.

    Bypass the tonic 20-action converter. All four policies publish the same
    12 positions through the Go2 asset's existing actuators.
    """
    from cpg.tasks.cpg.unitree_a1_env import UnitreeA1Env

    class Go2Experiment(UnitreeA1Env):
        def _setup_scene(self):
            if rough:
                from isaaclab.sensors import RayCaster
                self._noise_ground = RayCaster(self.cfg.height_scanner)
                self.scene.sensors["ground_truth"] = self._noise_ground
            super()._setup_scene()

        def _get_observations(self):
            # Avoid the legacy A1 cached-velocity branch even during resets.
            # Matched constructs its own scaled observation after corrupting the
            # raw channels. The clean dict here stays inside DirectRLEnv.
            self._update_commands()
            self._previous_actions = self._actions.clone()
            _, angular, gravity, joints = tonic_observation_motion(self._robot)
            data = self._robot.data
            clean = torch.cat((angular, gravity, as_torch(data.joint_pos) - as_torch(data.default_joint_pos),
                               joints - as_torch(data.default_joint_vel), self._commands, self._actions), 1)
            return {"policy": clean, "critic": clean.clone()}

        def _get_rewards(self):
            # Fresh motion from PhysX. Identical task reward and posture costs,
            # no phase target, reward bonus for a controller or hidden clock.
            lin, ang, g, joints = tonic_observation_motion(self._robot)
            err = (lin[:, :2] - self._commands[:, :2]).square().sum(1)
            track = 2. * (torch.exp(-err / .25) - math.exp(-.4**2 / .25))
            yaw = torch.exp(-ang[:, 2].square() / .25) - 1.
            cost = 2 * lin[:, 2].square() + .05 * ang[:, :2].square().sum(1)
            cost += .5 * g[:, :2].square().sum(1)
            cost += .001 * (as_torch(self._robot.data.applied_torque) * joints).abs().sum(1)
            cost += .01 * (self._actions - self._previous_actions).square().sum(1)
            return (track + yaw - cost) * self.step_dt - 2 * as_torch(self.reset_terminated).reshape(-1).float()

        def _reset_idx(self, env_ids):
            if env_ids is None:
                env_ids = as_torch(self._robot._ALL_INDICES)
            super()._reset_idx(env_ids)
            # Original task randomizes episode counters after a full reset.
            as_torch(self.episode_length_buf)[env_ids] = 0

    cfg.action_space, cfg.observation_space, cfg.state_space = 12, 45, 45
    cfg.action_scale = .5
    cfg.is_finite_horizon = True
    cfg.tonic_live_cpg = False
    return Go2Experiment(cfg=cfg)


def setup(args, meta):
    from isaaclab_tasks.utils import load_cfg_from_registry
    from modules.multiclock_registration import register_callback
    register_callback()
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    configure(cfg, dict(seed=args.seed, speed=.4, current=5., topology="full", gain=.1,
                        pair_ms=(.05, .1), seconds=meta["steps"] * DT,
                        num_envs=args.num_envs))
    cfg.sim.device = args.device
    cfg.events.base_external_force_torque = None
    cfg.episode_length_s = 20. if args.mode == "train" else DT * meta["steps"] + 2.
    if args.terrain == "rough":
        from cpg.tasks.cpg.terrains import EVAL_ROUGH_TERRAINS_CFG
        from isaaclab.sensors import patterns
        gen = deepcopy(EVAL_ROUGH_TERRAINS_CFG)
        gen.seed = args.seed
        gen.sub_terrains["random_rough"].noise_range = (-.025, .025)
        gen.sub_terrains["random_rough"].noise_step = .005
        cfg.terrain.terrain_type = "generator"
        cfg.terrain.terrain_generator = gen
        cfg.terrain.max_init_terrain_level = 0
        cfg.height_scanner.pattern_cfg = patterns.GridPatternCfg(resolution=.1, size=(.2, .2))
    if args.mode == "tonic":
        import gymnasium as gym
        from scripts.run_go2_hg_sweep import verify_training_clocks
        verify_training_clocks(cfg, {"checkpoint": str(args.checkpoint)})
        cfg.tonic_live_cpg = True
        raw = gym.make(TASK, cfg=cfg)
    else:
        raw = direct_scene(cfg, args.terrain == "rough")
    return raw, cfg


def tonic_policy(raw, args):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    agent.device = args.device
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=env.unwrapped.device)
    runner.load(str(args.checkpoint), map_location=env.unwrapped.device)
    return Tonic(env, runner.get_inference_policy(device=env.unwrapped.device), args.seed)


def run(args, meta):
    from isaaclab.utils.io import dump_yaml
    from .ppo import train
    seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("The Isaac worker requires a CUDA-enabled server")
    raw, cfg = setup(args, meta)
    out = args.output
    try:
        base = raw.unwrapped
        if not (math.isclose(base.physics_dt, .005) and math.isclose(base.step_dt, DT)
                and base.num_envs == args.num_envs and cfg.decimation == 4):
            raise RuntimeError("Unexpected Go2 clocks or vectorization")
        feet = [base._contact_sensor.find_bodies(f"^{leg}_foot$")[0] for leg in LEGS]
        if any(len(ids) != 1 for ids in feet) or len(base._base_id) != 1:
            raise RuntimeError("Go2 base and foot names not confirmed")
        base._feet_ids = [ids[0] for ids in feet]
        dump_yaml(str(out / "env.yaml"), cfg)
        meta.update(device_name=torch.cuda.get_device_name(base.device), torch=str(torch.__version__),
                    active_fl_feedback=meta.get("spike_feedback", 0.) if meta["kind"] == "izh" else 0.,
                    env_yaml_sha256=sha256(out / "env.yaml"), joint_names=list(base._robot.joint_names))
        if args.mode != "train" and sha256(args.checkpoint) != meta["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed during startup")
        if args.mode == "tonic":
            if sha256(args.checkpoint.parent / "params/env.yaml") != meta["training_env_sha256"]:
                raise RuntimeError("Checkpoint settings changed")
            env, actor = tonic_policy(raw, args), None
            if "advance" not in vars(base.cpg):
                raise RuntimeError("Expected the stateful INTELS accelerator")
        else:
            seed_all(args.seed)
            actor = Actor(args.kind).to(base.device)
            env = Matched(base, args.kind, args.seed, live=True, feedback=meta["spike_feedback"])
            if args.mode == "train":
                schedule = starts(args.num_envs, args.seed, "pilot", base.device)
                env.scenario(Case("clean"), schedule, robust=args.training == "robust", training=True)
                final = train(actor, env, args.updates, args.seed, out)
                if final["transitions"] != meta["budget"]:
                    raise RuntimeError("Unexpected PPO budget")
                meta.update(final=final, checkpoint_sha256=sha256(out / "policy.pt"),
                            schema=1, complete=True)
                write_json(out / "training.json", meta)
                print("Verified training output", out, flush=True)
                return
            bundle = torch.load(args.checkpoint, weights_only=True, map_location=base.device)
            if (bundle["kind"], bundle["seed"], bundle["transitions"], bundle["hidden"]) != (
                    args.kind, meta["train_seed"], meta["budget"], 64):
                raise ValueError("Unexpected matched45 checkpoint metadata")
            actor.load_state_dict(bundle["model"], strict=True)
            actor.eval()
        with torch.no_grad():
            result = evaluate(env, actor, out, meta, save_n=args.traces)
        write_json(out / "evaluation.json", result)
        print("Verified evaluation output", out, flush=True)
    finally:
        raw.close()
