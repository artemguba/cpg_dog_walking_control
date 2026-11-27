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
    cfg.action_space = 24 if cfg.enable_reflex_network else 12
    cfg.observation_space = 77 + (12 if cfg.enable_reflex_network else 0)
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
