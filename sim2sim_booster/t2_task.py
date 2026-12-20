"""booster_deploy task for our mjlab-trained T2 walking policy.

The same task config drives booster_deploy's MuJoCo controller (sim-to-sim)
and, later, its real-robot controller (sim-to-real).

Policy inputs (128), exactly as the mjlab actor saw them in training:
   0-2    gyro (trunk angular velocity, trunk frame)          rad/s
   3-5    projected gravity (gravity direction, trunk frame)  unit vector
   6-36   31 joint angles minus the default pose, Booster order
  37-67   31 joint velocities, Booster order                  rad/s (no scaling)
  68-82   the policy's previous 15 outputs
  83-85   velocity command (vx, vy, yaw rate), trunk frame
  86-127  arm reference: 14 arm targets now, +0.1 s, +0.3 s, minus default
No clipping, no history (training used neither).

Outputs (15) -> joint targets: target = default + scale * output for waist (3),
left leg (6), right leg (6); scale = 0.25 * effort / kp. Head: default.
Arms: the arm reference (the kitchen's MoveIt will take its place).
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(HERE, "external", "booster_deploy"))

from booster_deploy.controllers.base_controller import BaseController, Policy  # noqa: E402
from booster_deploy.controllers.controller_cfg import (  # noqa: E402
  ControllerCfg,
  MujocoControllerCfg,
  PolicyCfg,
  VelocityCommandCfg,
)
from booster_deploy.robots.t2 import T2_31DOF_CFG  # noqa: E402
from booster_deploy.utils.isaaclab import math as lab_math  # noqa: E402
from booster_deploy.utils.isaaclab.configclass import configclass  # noqa: E402
from booster_deploy.utils.policy_runner import create_policy_runner  # noqa: E402

from mjlab_t2 import t2_constants as C  # noqa: E402

from arm_reference import ArmReference  # noqa: E402

# booster_deploy's T2 joint list is Booster's order, the same as ours.
assert list(T2_31DOF_CFG.joint_names) == list(C.JOINT_NAMES), "joint order mismatch"

ARM_IDS = [C.JOINT_NAMES.index(j) for j in C.ARM_JOINTS]
HEAD_IDS = [C.JOINT_NAMES.index(j) for j in C.HEAD_JOINTS]
POLICY_IDS = [C.JOINT_NAMES.index(j) for j in C.POLICY_JOINTS]
ACTION_SCALE = np.array([0.25 * C.EFFORT_LIMITS[j] / C.JOINT_GAINS[j][0] for j in C.POLICY_JOINTS], np.float32)


def training_joint_ranges() -> np.ndarray:
  """Hard joint ranges (31, 2) from our training model, Booster order."""
  from mjlab_t2.t2_model import build_t2_model

  m = build_t2_model()
  return np.array([m.jnt_range[m.joint(j).id] for j in C.JOINT_NAMES])


@configclass
class MjlabT2PolicyCfg(PolicyCfg):
  arm_mode: str = "still"  # still | random | reach
  arm_alpha: float = 0.6
  arm_seed: int = 0
  # Stop the policy if the trunk tilts more than this (training ended episodes at 70 deg).
  max_tilt_deg: float = 70.0


class MjlabT2Policy(Policy):
  def __init__(self, cfg: MjlabT2PolicyCfg, controller: BaseController):
    super().__init__(cfg, controller)
    self.cfg = cfg
    self.robot = controller.robot
    self.device = torch.device(cfg.device)
    self.model = create_policy_runner(cfg.checkpoint_path, self.device)
    self.default = torch.tensor([C.DEFAULT_JOINT_POS[j] for j in C.JOINT_NAMES], dtype=torch.float32)
    self.scale = torch.from_numpy(ACTION_SCALE)
    ranges = training_joint_ranges()
    self.arm_ref = ArmReference(
      self.default.numpy()[ARM_IDS], ranges[ARM_IDS], mode=cfg.arm_mode, alpha=cfg.arm_alpha, seed=cfg.arm_seed
    )
    self.last_action = torch.zeros(15)
    self.last_obs = torch.zeros(128)
    self.cos_max_tilt = math.cos(math.radians(cfg.max_tilt_deg))

  def reset(self) -> None:
    self.last_action.zero_()

  def time(self) -> float:
    return float(self.controller._elapsed_s)

  def compute_observation(self) -> torch.Tensor:
    d = self.robot.data
    gravity = lab_math.quat_apply_inverse(d.root_quat_w.cpu(), torch.tensor([0.0, 0.0, -1.0]))
    if self.cfg.enable_safety_fallback and -gravity[2] < self.cos_max_tilt:
      print(f"\n[sim2sim] trunk tilted more than {self.cfg.max_tilt_deg} deg: stopping the policy")
      self.controller.stop()
    cmd = self.controller.vel_command
    command = torch.tensor([cmd.lin_vel_x, cmd.lin_vel_y, cmd.ang_vel_yaw] if cmd is not None else [0.0, 0.0, 0.0])
    arm = torch.from_numpy(self.arm_ref.observation(self.time()))
    return torch.cat([
      d.root_ang_vel_b.cpu(),
      gravity,
      d.joint_pos.cpu() - self.default,
      d.joint_vel.cpu(),
      self.last_action,
      command,
      arm,
    ]).float()

  def inference(self) -> torch.Tensor:
    obs = self.compute_observation()
    self.last_obs = obs
    action = self.model(obs).reshape(-1).float().cpu()
    self.last_action = action.clone()
    targets = self.default.clone()
    targets[POLICY_IDS] = self.default[POLICY_IDS] + self.scale * action
    targets[ARM_IDS] = torch.from_numpy(self.arm_ref.targets(self.time())).float()
    targets[HEAD_IDS] = self.default[HEAD_IDS]
    return targets.to(self.device)


def make_task_cfg(onnx_path: str, mjcf_path: str, init_height: float, decimation: int = 10,
                  arm_mode: str = "still", arm_alpha: float = 0.6, arm_seed: int = 0) -> ControllerCfg:
  """Our training values on top of booster_deploy's T2 config (names, body
  list, real-robot preparation state)."""
  robot = T2_31DOF_CFG.replace(
    joint_stiffness=[C.JOINT_GAINS[j][0] for j in C.JOINT_NAMES],
    joint_damping=[C.JOINT_GAINS[j][1] for j in C.JOINT_NAMES],
    default_joint_pos=[C.DEFAULT_JOINT_POS[j] for j in C.JOINT_NAMES],
    effort_limit=[C.EFFORT_LIMITS[j] for j in C.JOINT_NAMES],
    mjcf_path=mjcf_path,
  )
  cfg = ControllerCfg(
    policy_dt=0.02,
    robot=robot,
    vel_command=VelocityCommandCfg(vx_forward_max=1.0, vx_backward_max=0.6, vy_max=0.5, vyaw_max=0.8),
    policy=MjlabT2PolicyCfg(
      constructor=MjlabT2Policy, checkpoint_path=onnx_path,
      arm_mode=arm_mode, arm_alpha=arm_alpha, arm_seed=arm_seed,
    ),
    mujoco=MujocoControllerCfg(init_pos=[0.0, 0.0, init_height], decimation=decimation),
  )
  return cfg
