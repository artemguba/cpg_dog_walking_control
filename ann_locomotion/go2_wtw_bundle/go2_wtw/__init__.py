"""Register the Go2 Walk These Ways core-method port as independent tasks."""

import gymnasium as gym


TRAIN_TASK = "Isaac-Velocity-Flat-Unitree-Go2-WTW-v0"
PLAY_TASK = "Isaac-Velocity-Flat-Unitree-Go2-WTW-Play-v0"


def register_tasks() -> None:
    """Keep upstream task IDs, source files, and flat-walking logs intact."""
    for task_id, configuration in (
        (TRAIN_TASK, "Go2WTWEnvCfg"),
        (PLAY_TASK, "Go2WTWPlayEnvCfg"),
    ):
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                disable_env_checker=True,
                kwargs={
                    "env_cfg_entry_point": f"{__name__}.env_cfg:{configuration}",
                    "skrl_cfg_entry_point": f"{__name__}.agent_cfg:skrl_ppo_cfg",
                },
            )


register_tasks()
