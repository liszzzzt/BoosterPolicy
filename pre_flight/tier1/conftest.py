"""Tier 1 shared setup: one T2 training environment per pytest session.

Building the environment compiles MuJoCo Warp kernels, which takes ~40-60 s
the first time (cached after that), so every Tier 1 test shares it.

Changes from the training config, to make the checks repeatable:
  * no random pushes, no mid-episode payload changes (05 calls the payload
    function directly instead)
  * every robot gets a zero velocity command
  * arms stay at default unless a test moves them (no kitchen poses either)
  * every robot starts from the default pose (run 4/5 train half of the starts
    from Booster's standing pose, with offsets on the rest)
  * no IMU tilt (run 5 trains with up to +-2 deg)
Domain randomization (gains, masses, friction, ...) stays ON, so the numbers
the tests print are what training will see.
"""

from __future__ import annotations

import os

import pytest
import torch

NUM_ENVS = int(os.environ.get("T1_NUM_ENVS", "16"))


def _device() -> str:
  return os.environ.get("T1_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def env_cfg():
  from mjlab.tasks.registry import load_env_cfg

  import mjlab_t2.velocity  # noqa: F401  registers the task even without the entry point

  cfg = load_env_cfg("Mjlab-T2-Velocity-Flat")
  cfg.scene.num_envs = NUM_ENVS
  cfg.events.pop("push_robot")
  cfg.events.pop("payload_change")
  twist = cfg.commands["twist"]
  twist.rel_standing_envs = 1.0
  twist.resampling_time_range = (1.0e9, 1.0e9)
  cfg.commands["arm_ref"].alpha_override = 0.0
  cfg.commands["arm_ref"].pose_prob_override = 0.0
  cfg.commands["arm_ref"].prob_mirrored = 0.0
  reset = cfg.events["reset_robot_joints"].params
  reset["prob_official"] = 0.0
  reset["offset_range"] = (0.0, 0.0)
  cfg.observations["actor"].terms["projected_gravity"].params["max_angle_deg"] = 0.0
  cfg.events["imu_bias"].params["max_angle_deg"] = 0.0
  return cfg


@pytest.fixture(scope="session")
def env(env_cfg):
  from mjlab.envs import ManagerBasedRlEnv

  e = ManagerBasedRlEnv(env_cfg, device=_device())
  print(f"\n[tier1] T2 env: {e.num_envs} robots on {e.device}")
  yield e
  e.close()


@pytest.fixture
def fresh(env):
  """Reset every robot and the arm command to the test defaults."""
  arm = env.command_manager.get_term("arm_ref")
  arm.cfg.alpha_override = 0.0
  arm.cfg.pose_prob_override = 0.0
  arm.cfg.contact_sensor_name = "arm_self_contact"
  env.reset()
  robot = env.scene["robot"]
  robot.write_external_wrench_to_sim(
    torch.zeros(env.num_envs, 1, 3, device=env.device),
    torch.zeros(env.num_envs, 1, 3, device=env.device),
    body_ids=[0],
  )
  return env


class Hoist:
  """Holds the trunk still in the air with an external force, like a crane.

  The force cancels the whole robot's weight (read from the model, so it
  includes randomized link masses and payloads) plus a stiff spring-damper
  back to the start pose. Unlike teleporting the trunk every step, the robot
  is never in free fall, so the arms feel full gravity.
  """

  def __init__(self, env, height: float = 1.3):
    self.env = env
    self.robot = env.scene["robot"]
    self.trunk_local = 0  # root body of the entity
    self.trunk_global = int(self.robot.indexing.body_ids[0])
    st = self.robot.data.default_root_state.clone()
    st[:, :2] = self.robot.data.root_link_pos_w[:, :2]
    st[:, 2] = height
    self.p0 = st[:, :3].clone()
    self.robot.write_root_state_to_sim(st)
    self.env.sim.forward()

  def _wrench(self):
    d = self.robot.data
    smass = self.env.sim.model.body_subtreemass
    m = smass[:, self.trunk_global] if smass.dim() == 2 else smass[self.trunk_global].expand(self.env.num_envs)
    g = 9.81
    f = torch.zeros(self.env.num_envs, 3, device=self.env.device)
    f[:, 2] = m * g
    f += 2000.0 * (self.p0 - d.root_link_pos_w) - 150.0 * d.root_link_lin_vel_w
    q = d.root_link_quat_w  # wxyz; small-angle rotation error = 2 * vec part
    rot_err = 2.0 * q[:, 1:] * torch.sign(q[:, :1])
    tau = -150.0 * rot_err - 8.0 * d.root_link_ang_vel_w
    return f, tau

  def step(self, n: int = 1, action=None):
    if action is None:
      action = torch.zeros(self.env.num_envs, self.env.action_manager.total_action_dim, device=self.env.device)
    out = None
    for _ in range(n):
      f, tau = self._wrench()
      self.robot.write_external_wrench_to_sim(f[:, None], tau[:, None], body_ids=[self.trunk_local])
      out = self.env.step(action)
    return out


@pytest.fixture
def hoist(fresh):
  return Hoist(fresh)
