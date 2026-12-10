"""Register new variants without changing the published task IDs."""
import gymnasium as gym
import sys


def register_multiclock_tasks():
    package = __package__
    for robot, config_robot in (("A1", "A1"), ("Go2", "Go2")):
        for terrain in ("Flat", "Rough", "Stairs"):
            for prefix, config_prefix in (("MultiClock-CPG", "MultiClockCPG"), ("Izh-CPG", "IzhCPG")):
                task_id = f"{prefix}-{terrain}-Unitree-{robot}-v0"
                if task_id in gym.registry:
                    continue
                gym.register(
                    id=task_id,
                    entry_point=f"{package}.cpg_multiclock_env:MultiClockCPGUnitreeA1Env",
                    disable_env_checker=True,
                    kwargs={
                        "env_cfg_entry_point": f"{package}.cpg_multiclock_env_cfg:{config_prefix}Unitree{config_robot}{terrain}EnvCfg",
                        "rsl_rl_cfg_entry_point": f"{package}.agents.multiclock_ppo_cfg:MultiClockPPORunnerCfg",
                    },
                )
    tonic_id = "Izh-CPG-Tonic-Flat-Unitree-Go2-v1"
    if tonic_id not in gym.registry:
        gym.register(id=tonic_id, entry_point=f"{package}.cpg_tonic_env:TonicCPGUnitreeGo2Env",
            disable_env_checker=True, kwargs={
                "env_cfg_entry_point": f"{package}.cpg_multiclock_env_cfg:IzhCPGUnitreeGo2TonicFlatEnvCfg",
                "rsl_rl_cfg_entry_point": f"{package}.agents.multiclock_ppo_cfg:TonicPPORunnerCfg"})


register_multiclock_tasks()


def register_callback(*args, **kwargs):
    """Isaac Lab external callback; retain unknown/Hydra arguments unchanged."""
    register_multiclock_tasks()
    return sys.argv[1:]
