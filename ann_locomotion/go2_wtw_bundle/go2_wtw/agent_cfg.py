"""PPO settings for the WTW core-method port, implemented with installed skrl.

The rollout length, MLP widths, and main PPO hyperparameters follow the WTW
author implementation. This is ordinary history-conditioned PPO: the original
privileged friction/restitution estimator and its supervised adaptation loss
are intentionally absent. No Go1 policy or actuator-network weight is loaded.
"""


def skrl_ppo_cfg() -> dict:
    """Return fresh plain data, compatible with the skrl 2.1 runner."""
    return {
        "seed": 42,
        "models": {
            "separate": True,
            "policy": {
                "class": "GaussianMixin",
                "clip_actions": False,
                "clip_log_std": True,
                "min_log_std": -20.0,
                "max_log_std": 2.0,
                "initial_log_std": 0.0,
                "network": [
                    {"name": "net", "input": "OBSERVATIONS", "layers": [512, 256, 128], "activations": "elu"}
                ],
                "output": "ACTIONS",
            },
            "value": {
                "class": "DeterministicMixin",
                "clip_actions": False,
                "network": [
                    {"name": "net", "input": "OBSERVATIONS", "layers": [512, 256, 128], "activations": "elu"}
                ],
                "output": "ONE",
            },
        },
        "memory": {"class": "RandomMemory", "memory_size": -1},
        "agent": {
            "class": "PPO",
            "rollouts": 24,
            "learning_epochs": 5,
            "mini_batches": 4,
            "discount_factor": 0.99,
            "gae_lambda": 0.95,
            "learning_rate": 1.0e-3,
            "learning_rate_scheduler": "KLAdaptiveLR",
            "learning_rate_scheduler_kwargs": {"kl_threshold": 0.01},
            # Observation terms already apply the author's fixed input scales.
            "observation_preprocessor": None,
            "observation_preprocessor_kwargs": {},
            "value_preprocessor": None,
            "value_preprocessor_kwargs": {},
            "grad_norm_clip": 1.0,
            "ratio_clip": 0.2,
            "value_clip": 0.2,
            "entropy_loss_scale": 0.01,
            "value_loss_scale": 1.0,
            "kl_threshold": 0.0,
            "time_limit_bootstrap": True,
            "experiment": {
                "directory": "unitree_go2_wtw",
                "experiment_name": "",
                "write_interval": 240,
                "checkpoint_interval": 2400,
            },
        },
        "trainer": {
            "class": "SequentialTrainer",
            "timesteps": 36000,
            "environment_info": "log",
        },
    }
