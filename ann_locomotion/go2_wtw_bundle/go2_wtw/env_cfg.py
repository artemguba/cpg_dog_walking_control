"""Go2 / Isaac Lab beta2 environment for the Walk These Ways core-method port.

This ports the WTW gait clocks, shaped contact penalties and swing trajectory,
with 30 observations of history and PPO. It retains Isaac Lab's Go2 asset/PD
actuator and observation/reward managers. It is not a complete
reproduction of the Go1 sim-to-real system or its privileged adaptation module.
"""

import math
import os

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import CommandsCfg, ObservationsCfg, RewardsCfg

from . import mdp
from .action_factory import clipped_joint_position_action
from .rewards import wtw_reward


FOOT_NAMES = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
GAIT_NAMES = ("trot", "pace", "bound", "pronk")
HISTORY_LENGTH = 30


def _feet(name: str) -> SceneEntityCfg:
    return SceneEntityCfg(name, body_names=list(FOOT_NAMES), preserve_order=True)


@configclass
class WTWCommandsCfg(CommandsCfg):
    gait = mdp.WTWCommandCfg(
        gait_names=GAIT_NAMES,
        mode="random",
        frequency_range=(2.0, 3.0),
        duty_range=(0.5, 0.5),
        swing_height_range=(0.05, 0.12),
        kappa=0.07,
        resampling_time_range=(8.0, 12.0),
        debug_vis=False,
    )


@configclass
class WTWPolicyCfg(ObsGroup):
    # Author observation layout: 3 + 15 + 12 + 12 + 12 + 12 + 4 = 70.
    frame = ObsTerm(func=mdp.policy_frame, params={"command_name": "gait"})
    # The upstream Flat configuration sets this attribute to None after init.
    height_scan = None

    def __post_init__(self) -> None:
        # The observation manager resets each environment's history itself.
        # A single frame term gives frame-major history ordering, as in WTW.
        self.history_length = HISTORY_LENGTH
        self.flatten_history_dim = True
        self.concatenate_terms = True
        self.enable_corruption = True


@configclass
class WTWObservationsCfg(ObservationsCfg):
    policy: WTWPolicyCfg = WTWPolicyCfg()


@configclass
class WTWRewardsCfg(RewardsCfg):
    # WTW aggregates positive and negative terms nonlinearly. Individual Lab
    # rewards must be disabled after the upstream Go2 initialization accesses
    # their configuration. The manager applies dt once to this combined term.
    wtw = RewTerm(
        func=wtw_reward,
        weight=1.0,
        params={
            "command_name": "gait",
            "sensor_cfg": _feet("contact_forces"),
            "asset_cfg": _feet("robot"),
            "collision_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]),
        },
    )


def _number(variable: str, default: float) -> float:
    value = float(os.environ.get(variable, str(default)))
    if not math.isfinite(value):
        raise ValueError(f"{variable} must be finite")
    return value


def _configure_commands(configuration, *, default_mode: str) -> None:
    names = tuple(name.strip().lower() for name in os.environ.get("GO2_WTW_GAITS", ",".join(GAIT_NAMES)).split(","))
    if not names or len(set(names)) != len(names) or any(name not in GAIT_NAMES for name in names):
        raise ValueError(f"GO2_WTW_GAITS must contain unique names from {GAIT_NAMES}")
    mode = os.environ.get("GO2_WTW_MODE", default_mode).strip().lower()
    if mode not in ("random", "cycle", "fixed"):
        raise ValueError("GO2_WTW_MODE must be random, cycle, or fixed")
    if mode == "fixed" and len(names) != 1:
        raise ValueError("Fixed mode requires exactly one gait in GO2_WTW_GAITS")
    interval = _number("GO2_WTW_INTERVAL", 10.0)
    if interval <= 0:
        raise ValueError("GO2_WTW_INTERVAL must be positive")
    frequency_min = _number("GO2_WTW_FREQ_MIN", 2.0)
    frequency_max = _number("GO2_WTW_FREQ_MAX", 3.0)
    height_min = _number("GO2_WTW_SWING_MIN", 0.05)
    height_max = _number("GO2_WTW_SWING_MAX", 0.12)
    if frequency_min <= 0 or frequency_max < frequency_min:
        raise ValueError("Need 0 < GO2_WTW_FREQ_MIN <= GO2_WTW_FREQ_MAX")
    if not 0 <= height_min <= height_max <= 0.35:
        raise ValueError("Need 0 <= GO2_WTW_SWING_MIN <= GO2_WTW_SWING_MAX <= 0.35")
    vx_min = _number("GO2_WTW_VX_MIN", 0.5)
    vx_max = _number("GO2_WTW_VX_MAX", 1.2)
    if not 0 < vx_min <= vx_max:
        raise ValueError("Initial forward-gait training needs 0 < GO2_WTW_VX_MIN <= GO2_WTW_VX_MAX")

    gait = configuration.commands.gait
    gait.gait_names = names
    gait.mode = mode
    gait.frequency_range = (frequency_min, frequency_max)
    gait.swing_height_range = (height_min, height_max)
    gait.resampling_time_range = (0.8 * interval, 1.2 * interval) if mode == "random" else (interval, interval)

    velocity = configuration.commands.base_velocity
    velocity.heading_command = False
    velocity.rel_heading_envs = 0.0
    velocity.rel_standing_envs = 0.0
    velocity.ranges.lin_vel_x = (vx_min, vx_max)
    velocity.ranges.lin_vel_y = (0.0, 0.0)
    velocity.ranges.ang_vel_z = (0.0, 0.0)
    velocity.resampling_time_range = (8.0, 12.0)


@configclass
class Go2WTWEnvCfg(UnitreeGo2FlatEnvCfg):
    commands: WTWCommandsCfg = WTWCommandsCfg()
    observations: WTWObservationsCfg = WTWObservationsCfg()
    rewards: WTWRewardsCfg = WTWRewardsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.actions.joint_pos.class_type = clipped_joint_position_action
        for name, term in tuple(vars(self.rewards).items()):
            if isinstance(term, RewTerm) and name != "wtw":
                setattr(self.rewards, name, None)
        _configure_commands(self, default_mode="random")


@configclass
class Go2WTWPlayEnvCfg(Go2WTWEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60.0
        self.scene.num_envs = 4
        self.scene.env_spacing = 3.0
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        _configure_commands(self, default_mode="cycle")
