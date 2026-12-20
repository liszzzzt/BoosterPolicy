"""PPO settings for the T2 velocity task: mjlab's G1 defaults; run length from env_cfgs."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .env_cfgs import RUN_ITERATIONS, RUN_NAME, STEPS_PER_ITERATION


def t2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      # One learned std per action dimension (15), starting at 1.0.
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    ),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      # Run 4b: 0.005 (was 0.01), so the action noise does not grow while
      # fine-tuning (in run 4 it rose from 0.25 to 0.48).
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="t2_velocity",
    run_name=RUN_NAME,  # log folder: logs/rsl_rl/t2_velocity/<date>_<run name>
    save_interval=100,
    num_steps_per_env=STEPS_PER_ITERATION,
    max_iterations=RUN_ITERATIONS,
  )
