"""Registers the T2 velocity task with mjlab.

mjlab imports this module through the "mjlab.tasks" entry point declared in
pyproject.toml, after which `train Mjlab-T2-Velocity-Flat` works.
"""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import t2_flat_env_cfg
from .rl_cfg import t2_ppo_runner_cfg

TASK_ID = "Mjlab-T2-Velocity-Flat"

register_mjlab_task(
  task_id=TASK_ID,
  env_cfg=t2_flat_env_cfg(),
  play_env_cfg=t2_flat_env_cfg(play=True),
  rl_cfg=t2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
