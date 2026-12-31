"""Author A1 tasks plus independently configured neural and delivery clocks."""
import math
from copy import deepcopy
from isaaclab.utils import configclass

from .cpg_env_cfg import CPGUnitreeA1FlatEnvCfg, CPGUnitreeA1RoughEnvCfg, CPGUnitreeA1StairsEnvCfg


def configure_multiclock_spaces(cfg):
    """Keep observation/action declarations consistent with ablation flags."""
    if cfg.cpg_backend not in ("phase", "izh"):
        raise ValueError("cpg_backend must be phase or izh")
    if cfg.neural_h_s <= 0 or cfg.spike_g_s <= 0:
        raise ValueError("Neural h and delivery g must be positive seconds")
    if cfg.reflex_h_s <= 0 or not math.isfinite(cfg.reflex_h_s):
        raise ValueError("reflex_h_s must be positive finite seconds")
    if cfg.motor_update_period_s < cfg.sim.dt:
        raise ValueError("Motor period cannot be finer than physics callbacks")
    fixed_current = getattr(cfg, "cpg_fixed_current", None)
    if fixed_current is not None and (cfg.cpg_backend != "izh" or not math.isfinite(fixed_current) or fixed_current <= 0):
        raise ValueError("A fixed positive tonic current requires the Izh backend")
    cpg_actions = 8 if fixed_current is not None else 12
    cfg.action_space = cpg_actions + (12 if cfg.enable_reflex_network else 0)
    cfg.observation_space = 65 + cfg.action_space
    if cfg.observe_cpg_design_parameters:
        cfg.observation_space += 3
    if cfg.enable_exteroception:
        pattern = cfg.height_scanner.pattern_cfg
        counts = []
        for size in pattern.size:
            cells = size / pattern.resolution
            if not math.isclose(cells, round(cells), abs_tol=1e-8):
                raise ValueError("Height-grid size must be divisible by resolution")
            counts.append(round(cells) + 1)
        cfg.observation_space += counts[0] * counts[1]
    cfg.state_space = cfg.observation_space


@configclass
class MultiClockCPGUnitreeA1FlatEnvCfg(CPGUnitreeA1FlatEnvCfg):
    base_body_name: str = "trunk"
    cpg_backend: str = "phase"
    neural_h_s: float = 0.0001
    spike_g_s: float = 0.001
    cpg_topology: str = "ring"
    cpg_coupling_strength: float | None = None
    cpg_izh_config: object | None = None
    cpg_fixed_current: float | None = None
    motor_update_period_s: float = 0.001
    reflex_h_s: float = 0.001
    hold_standing_until_cpg_valid: bool = True

    def __post_init__(self):
        super().__post_init__()
        configure_multiclock_spaces(self)


@configclass
class MultiClockCPGUnitreeA1RoughEnvCfg(CPGUnitreeA1RoughEnvCfg):
    base_body_name: str = "trunk"
    cpg_backend: str = "phase"
    neural_h_s: float = 0.0001
    spike_g_s: float = 0.001
    cpg_topology: str = "ring"
    cpg_coupling_strength: float | None = None
    cpg_izh_config: object | None = None
    cpg_fixed_current: float | None = None
    motor_update_period_s: float = 0.001
    reflex_h_s: float = 0.001
    hold_standing_until_cpg_valid: bool = True

    def __post_init__(self):
        super().__post_init__()
        configure_multiclock_spaces(self)


@configclass
class MultiClockCPGUnitreeA1StairsEnvCfg(CPGUnitreeA1StairsEnvCfg):
    base_body_name: str = "trunk"
    cpg_backend: str = "phase"
    neural_h_s: float = 0.0001
    spike_g_s: float = 0.001
    cpg_topology: str = "ring"
    cpg_coupling_strength: float | None = None
    cpg_izh_config: object | None = None
    cpg_fixed_current: float | None = None
    motor_update_period_s: float = 0.001
    reflex_h_s: float = 0.001
    hold_standing_until_cpg_valid: bool = True

    def __post_init__(self):
        super().__post_init__()
        configure_multiclock_spaces(self)


@configclass
class IzhCPGUnitreeA1FlatEnvCfg(MultiClockCPGUnitreeA1FlatEnvCfg):
    cpg_backend: str = "izh"


@configclass
class IzhCPGUnitreeA1RoughEnvCfg(MultiClockCPGUnitreeA1RoughEnvCfg):
    cpg_backend: str = "izh"


@configclass
class IzhCPGUnitreeA1StairsEnvCfg(MultiClockCPGUnitreeA1StairsEnvCfg):
    cpg_backend: str = "izh"


def configure_experimental_go2(cfg):
    """Select the official Go2 asset; actual USD/IK compatibility needs a smoke run."""
    from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

    # Replace after the A1 parent's __post_init__, which raises its PD gains.
    # This retains the official Go2 actuator implementation and gains.
    cfg.robot = UNITREE_GO2_CFG.replace(prim_path=cfg.robot.prim_path)
    cfg.base_body_name = "base"
    cfg.height_scanner.prim_path = "/World/envs/env_.*/Robot/base"
    for name in ("add_base_mass", "base_external_force_torque"):
        event = getattr(cfg.events, name, None)
        if event is not None:
            event.params["asset_cfg"].body_names = "base"
    cfg.cpg_config = deepcopy(cfg.cpg_config)
    # Go2 hip-to-thigh links extend to the left (+Y) on FL/RL.
    # Set this on the instance so Isaac Lab also records it in params/env.yaml.
    cfg.cpg_config.hip_y_left_sign = 1
    cfg.cpg_config.hip_length = 0.0955
    cfg.cpg_config.thigh_length = 0.213
    cfg.cpg_config.calf_length = 0.213


@configclass
class MultiClockCPGUnitreeGo2FlatEnvCfg(MultiClockCPGUnitreeA1FlatEnvCfg):
    base_body_name: str = "base"

    def __post_init__(self):
        super().__post_init__()
        configure_experimental_go2(self)


@configclass
class MultiClockCPGUnitreeGo2RoughEnvCfg(MultiClockCPGUnitreeA1RoughEnvCfg):
    base_body_name: str = "base"

    def __post_init__(self):
        super().__post_init__()
        configure_experimental_go2(self)


@configclass
class MultiClockCPGUnitreeGo2StairsEnvCfg(MultiClockCPGUnitreeA1StairsEnvCfg):
    base_body_name: str = "base"

    def __post_init__(self):
        super().__post_init__()
        configure_experimental_go2(self)


@configclass
class IzhCPGUnitreeGo2FlatEnvCfg(MultiClockCPGUnitreeGo2FlatEnvCfg):
    cpg_backend: str = "izh"


@configclass
class IzhCPGUnitreeGo2RoughEnvCfg(MultiClockCPGUnitreeGo2RoughEnvCfg):
    cpg_backend: str = "izh"


@configclass
class IzhCPGUnitreeGo2StairsEnvCfg(MultiClockCPGUnitreeGo2StairsEnvCfg):
    cpg_backend: str = "izh"


@configclass
class IzhCPGUnitreeGo2TonicFlatEnvCfg(IzhCPGUnitreeGo2FlatEnvCfg):
    """New nominal forward-learning task, calibrated by the I=5 intervention.

    Eight amplitude and twelve postural actions; no policy drive actions.
    This changes the training problem and requires new 88-input/20-output weights.
    """
    cpg_fixed_current: float | None = 5.0
    tonic_live_cpg: bool = False  # opt-in, serialized in params/env.yaml
    tonic_contact_reward_scale: float = .3
    tonic_fall_penalty: float = 2.0

    def __post_init__(self):
        super().__post_init__()
        configure_tonic_go2_forward(self)


def configure_tonic_go2_forward(cfg):
    """Own the nominal forward curriculum; preserve other task configurations."""
    cfg.sim.dt, cfg.decimation, cfg.sim.render_interval = .005, 4, 4
    cfg.motor_update_period_s = cfg.contact_sensor.update_period = .005
    cfg.height_scanner.update_period = .02
    cfg.neural_h_s, cfg.spike_g_s, cfg.reflex_h_s = .00005, .0001, .001
    cfg.cpg_topology, cfg.cpg_coupling_strength = "full", .1
    cfg.cpg_config = deepcopy(cfg.cpg_config)
    cfg.cpg_config.use_fixed_initialization = True
    cfg.cpg_config.ground_clearance_range = (.04, .06)
    cfg.cpg_config.ground_penetration_range = (0., .01)
    cfg.cpg_config.robot_height_range = (.29, .31)
    cfg.cpg_config.fixed_ground_clearance = .05
    cfg.cpg_config.fixed_ground_penetration = .005
    cfg.cpg_config.fixed_robot_height = .30
    cfg.enable_reflex_network, cfg.enable_exteroception = True, False
    cfg.debug_vis = False
    cfg.observation_noises = deepcopy(cfg.observation_noises)
    cfg.observation_noises.enable = False
    cfg.commands = deepcopy(cfg.commands)
    cfg.commands.lin_vel_x_ranges = (.4, .4)
    cfg.commands.lin_vel_y_ranges = cfg.commands.ang_vel_z_ranges = (0., 0.)
    cfg.commands.sample_heading_tracking_envs = cfg.commands.sample_standing_still_envs = False
    cfg.events = deepcopy(cfg.events)
    cfg.events.push_robot = cfg.events.resample_commands = None
    cfg.events.add_base_mass = cfg.events.scale_link_masses = None
    cfg.events.physics_material.params["static_friction_range"] = (1., 1.)
    cfg.events.physics_material.params["dynamic_friction_range"] = (.8, .8)
    cfg.events.reset_base.params["pose_range"]["yaw"] = (-.1, .1)
    cfg.flat_orientation_reward_scale = -.5
    configure_multiclock_spaces(cfg)
