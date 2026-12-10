"""Same fresh MLP PPO for both rhythm backends; no published weights reused."""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
try:
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg
except ImportError:
    RslRlMLPModelCfg=None
    from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg

@configclass
class MultiClockPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env=48
    max_iterations=1000
    save_interval=50
    experiment_name='cpg_multiclock'
    if RslRlMLPModelCfg is not None:
        actor=RslRlMLPModelCfg(hidden_dims=[256,128],activation='elu',obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
        critic=RslRlMLPModelCfg(hidden_dims=[256,128],activation='elu',obs_normalization=True)
    else:
        empirical_normalization=True
        policy=RslRlPpoActorCriticCfg(init_noise_std=1.0,actor_hidden_dims=[256,128],
            critic_hidden_dims=[256,128],activation='elu')
    algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.0,use_clipped_value_loss=True,
        clip_param=.2,entropy_coef=.002,num_learning_epochs=5,num_mini_batches=4,
        learning_rate=1e-3,schedule='adaptive',gamma=.99,lam=.95,desired_kl=.01,max_grad_norm=1.0)


@configclass
class TonicPPORunnerCfg(MultiClockPPORunnerCfg):
    experiment_name = "cpg_izh_go2_tonic_v1"
    max_iterations = 200
    save_interval = 25
    if RslRlMLPModelCfg is not None:
        actor=RslRlMLPModelCfg(hidden_dims=[256,128],activation='elu',obs_normalization=True,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.5))
    else:
        policy=RslRlPpoActorCriticCfg(init_noise_std=.5,actor_hidden_dims=[256,128],
            critic_hidden_dims=[256,128],activation='elu')
