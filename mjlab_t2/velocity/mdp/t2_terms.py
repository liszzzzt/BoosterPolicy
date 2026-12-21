"""T2-specific MDP terms that mjlab does not provide.

  payload_mass            event: 0-2 kg point mass in each hand (curriculum)
  kd_absolute             event: kd drawn from an absolute range (3 joints)
  payload_masses          critic observation: the two payload masses
  trunk_height            critic observation: trunk height above the floor
  standing_stance         reward: feet side by side when the command is zero
  stand_still_feet        reward (run 3): foot speed when the command is zero
  joint_pos_limits_t2     reward: mjlab's soft-limit penalty, with T2 overrides
  reset_joints_t2         event (run 4/5): start from Booster's standing pose
                          (+- official_jitter) or from the default pose with
                          random offsets
  projected_gravity_imu_bias  observation (run 5): projected gravity seen
                          through a fixed random IMU tilt per robot
  resample_imu_bias       event (run 5): new IMU tilt at each episode start
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from mjlab_t2 import t2_constants as C

from .arm_reference import piecewise_linear

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def _all_envs(env, env_ids):
  if env_ids is None:
    return torch.arange(env.num_envs, device=env.device)
  return env_ids.to(env.device, dtype=torch.long)


# -- events ---------------------------------------------------------------------


def reset_joints_t2(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  official_pose: dict[str, float],
  prob_official: float,
  offset_joint_names: tuple[str, ...],
  offset_range: tuple[float, float],
  official_jitter: float = 0.0,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
  """Run 4/5 episode start. With probability prob_official: Booster's official
  standing pose (the joints in official_pose, the rest at default). Otherwise:
  the default pose plus a uniform offset on offset_joint_names. Zero velocity,
  clamped to the soft limits. Replaces mjlab's reset_joints_by_offset."""
  env_ids = _all_envs(env, env_ids)
  robot: Entity = env.scene[asset_cfg.name]
  k = len(env_ids)
  q = robot.data.default_joint_pos[env_ids].clone()
  off_ids, _ = robot.find_joints(list(offset_joint_names), preserve_order=True)
  off_ids = torch.tensor(off_ids, device=env.device, dtype=torch.long)
  q[:, off_ids] += torch.empty(k, len(off_ids), device=env.device).uniform_(*offset_range)
  names = list(official_pose)
  ofc_ids, _ = robot.find_joints(names, preserve_order=True)
  ofc_ids = torch.tensor(ofc_ids, device=env.device, dtype=torch.long)
  ofc_q = torch.tensor([official_pose[n] for n in names], device=env.device)
  official = torch.rand(k, device=env.device) < prob_official
  # Official envs: default everywhere except the official joints (no offsets).
  base = robot.data.default_joint_pos[env_ids].clone()
  base[:, ofc_ids] = ofc_q + torch.empty(k, len(ofc_ids), device=env.device).uniform_(-official_jitter, official_jitter)
  q = torch.where(official.unsqueeze(-1), base, q)
  lim = robot.data.soft_joint_pos_limits[env_ids]
  q = q.clamp(lim[..., 0], lim[..., 1])
  robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)


@requires_model_fields("body_mass", "body_ipos")
def payload_mass(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  max_mass_schedule: tuple[tuple[float, float], ...],
  steps_per_iteration: int = 24,
  load_prob: float = 0.5,
  com_radius: float = 0.05,
  fixed_mass: float | None = None,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
  """Set each payload body to a random point mass (or 0) at a random offset.

  Spec: from iteration 5,000 up to 1 kg, from 7,500 up to 2 kg; each hand
  loaded with probability 0.5; centre of mass within 5 cm of the palm.
  The payload bodies have zero inertia, so this is an exact point mass.
  fixed_mass (evaluation only): every loaded hand gets exactly this mass.
  """
  env_ids = _all_envs(env, env_ids)
  asset: Entity = env.scene[asset_cfg.name]
  local, _ = asset.find_bodies(list(C.PAYLOAD_BODIES.values()), preserve_order=True)
  body_ids = asset.indexing.body_ids[torch.tensor(local, device=env.device)]
  k, nb = len(env_ids), len(local)

  iteration = env.common_step_counter / steps_per_iteration
  max_mass = piecewise_linear(max_mass_schedule, iteration)
  loaded = torch.rand(k, nb, device=env.device) < load_prob
  if fixed_mass is not None:
    mass = torch.full((k, nb), float(fixed_mass), device=env.device) * loaded
  else:
    mass = torch.rand(k, nb, device=env.device) * max_mass * loaded

  # Uniform point inside a ball of radius com_radius.
  direction = torch.nn.functional.normalize(torch.randn(k, nb, 3, device=env.device), dim=-1)
  radius = com_radius * torch.rand(k, nb, 1, device=env.device) ** (1.0 / 3.0)

  grid = (env_ids[:, None], body_ids[None, :])
  env.sim.model.body_mass[grid] = mass
  env.sim.model.body_ipos[grid] = direction * radius


@requires_model_fields("actuator_biasprm")
def kd_absolute(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  kd_ranges: dict[str, tuple[float, float]],
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
  """Draw kd from an absolute range for the named joints (kp untouched).

  Run after mjlab's pd_gains event so it overrides only the kd of these joints.
  """
  env_ids = _all_envs(env, env_ids)
  asset: Entity = env.scene[asset_cfg.name]
  for name, (lo, hi) in kd_ranges.items():
    local, _ = asset.find_actuators([f"^{name}$"])
    ctrl = asset.indexing.ctrl_ids[local[0]]
    kd = torch.empty(len(env_ids), device=env.device).uniform_(lo, hi)
    env.sim.model.actuator_biasprm[env_ids, ctrl, 2] = -kd


# -- observations ---------------------------------------------------------------


def payload_masses(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  local, _ = asset.find_bodies(list(C.PAYLOAD_BODIES.values()), preserve_order=True)
  body_ids = asset.indexing.body_ids[torch.tensor(local, device=env.device)]
  mass = env.sim.model.body_mass
  if mass.dim() == 1:  # not expanded per world (payload event disabled)
    return mass[body_ids].unsqueeze(0).expand(env.num_envs, -1).clone()
  return mass[:, body_ids]


def trunk_height(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2:3]


# -- rewards ----------------------------------------------------------------------


class standing_stance:
  """Feet side by side when the command is zero (spec "standing stance").

  r = exp(-[(dx/0.05)^2 + ((|dy| - w0)/0.05)^2 + (dpsi/0.2)^2])
  dx, dy: left sole minus right sole, in the trunk heading (yaw) frame.
  w0: sole spacing at the default pose. dpsi: foot yaw difference.
  Zero whenever the command is not (near) zero.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene["robot"]
    self.site_ids, _ = asset.find_sites(
      [C.SOLE_SITES["left"], C.SOLE_SITES["right"]], preserve_order=True
    )
    self.body_ids, _ = asset.find_bodies(
      [C.FOOT_BODIES["left"], C.FOOT_BODIES["right"]], preserve_order=True
    )
    self.w0 = cfg.params["default_spacing"]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    default_spacing: float,
    std_xy: float = 0.05,
    std_yaw: float = 0.2,
    command_threshold: float = 0.05,
  ) -> torch.Tensor:
    asset: Entity = env.scene["robot"]
    sole = asset.data.site_pos_w[:, self.site_ids]  # (n, 2, 3)
    d_w = sole[:, 0] - sole[:, 1]
    heading = yaw_quat(asset.data.root_link_quat_w)
    d = quat_apply_inverse(heading, d_w)
    fq = asset.data.body_link_quat_w[:, self.body_ids]  # (n, 2, 4) wxyz
    yaw = torch.atan2(
      2 * (fq[..., 0] * fq[..., 3] + fq[..., 1] * fq[..., 2]),
      1 - 2 * (fq[..., 2] ** 2 + fq[..., 3] ** 2),
    )
    dpsi = torch.atan2(torch.sin(yaw[:, 0] - yaw[:, 1]), torch.cos(yaw[:, 0] - yaw[:, 1]))
    err = (
      (d[:, 0] / std_xy) ** 2
      + ((d[:, 1].abs() - self.w0) / std_xy) ** 2
      + (dpsi / std_yaw) ** 2
    )
    cmd = env.command_manager.get_command(command_name)
    standing = cmd.norm(dim=-1) < command_threshold
    return torch.exp(-err) * standing.float()


def stand_still_feet(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Run 3: sum of the two soles' horizontal speeds (m/s), only when the
  velocity command is (near) zero; 0 otherwise. With a negative weight it makes
  standing still cheaper than stepping in place after a stop."""
  asset: Entity = env.scene["robot"]
  ids, _ = asset.find_sites([C.SOLE_SITES["left"], C.SOLE_SITES["right"]], preserve_order=True)
  speed = asset.data.site_lin_vel_w[:, ids, :2].norm(dim=-1).sum(dim=-1)
  cmd = env.command_manager.get_command(command_name)
  return speed * (cmd.norm(dim=-1) < command_threshold).float()


class joint_pos_limits_t2:
  """mjlab's joint_pos_limits (penalise actual angles beyond the soft limits),
  with SOFT_LIMIT_OVERRIDES replacing the 0.9 x range limits where given.

  Only the 15 joints the policy drives are counted. Run 1 summed all 31, so arm
  joints the policy cannot control (e.g. shoulder roll sagging just past its
  soft limit at the default arm pose) added penalty it could do nothing about.
  Arm limits are still logged as the diagnostic lim_frac_arms.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene["robot"]
    lim = asset.data.soft_joint_pos_limits[0].clone()  # (nj, 2)
    names = asset.joint_names
    for name, (lo, hi) in C.SOFT_LIMIT_OVERRIDES.items():
      j = names.index(name)
      lim[j, 0], lim[j, 1] = lo, hi
    self.ids = torch.tensor([names.index(j) for j in C.POLICY_JOINTS], device=env.device)
    self.lim = lim[self.ids]

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    q = env.scene["robot"].data.joint_pos[:, self.ids]
    below = (self.lim[:, 0] - q).clamp(min=0.0)
    above = (q - self.lim[:, 1]).clamp(min=0.0)
    return (below + above).sum(dim=-1)


# -- metrics ----------------------------------------------------------------------


def solver_at_limit(env: ManagerBasedRlEnv) -> torch.Tensor:
  """1 where the physics solver used all its iterations on this step, else 0.

  Logged per physics substep; the episode mean is the fraction of steps where
  the contact solve was cut off before converging.
  """
  import warp as wp

  niter = wp.to_torch(env.sim.wp_data.solver_niter)
  return (niter >= env.cfg.sim.mujoco.iterations).float()


# -- IMU tilt (run 5) -------------------------------------------------------------


def _imu_bias(env: ManagerBasedRlEnv, max_angle_deg: float) -> torch.Tensor:
  """Per-robot (roll, pitch) IMU mounting tilt in rad, created on first use."""
  bias = getattr(env, "_t2_imu_bias", None)
  if bias is None:
    lim = max_angle_deg * torch.pi / 180.0
    bias = torch.empty(env.num_envs, 2, device=env.device).uniform_(-lim, lim)
    env._t2_imu_bias = bias
  return bias


def resample_imu_bias(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, max_angle_deg: float) -> None:
  """New random IMU tilt (uniform +- max_angle_deg in roll and pitch) for env_ids."""
  env_ids = _all_envs(env, env_ids)
  bias = _imu_bias(env, max_angle_deg)
  lim = max_angle_deg * torch.pi / 180.0
  bias[env_ids] = torch.empty(len(env_ids), 2, device=env.device).uniform_(-lim, lim)


def projected_gravity_imu_bias(
  env: ManagerBasedRlEnv, max_angle_deg: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Projected gravity as an IMU tilted by a small fixed (roll, pitch) on the
  trunk would measure it: g' = Ry(pitch) Rx(roll) g. The real robot leaned
  about 4 deg more than sim while standing (21 Dec); this keeps the policy from
  relying on a perfectly mounted IMU."""
  robot: Entity = env.scene[asset_cfg.name]
  g = robot.data.projected_gravity_b
  b = _imu_bias(env, max_angle_deg)
  cr, sr = torch.cos(b[:, 0]), torch.sin(b[:, 0])
  cp, sp = torch.cos(b[:, 1]), torch.sin(b[:, 1])
  x, y, z = g[:, 0], g[:, 1], g[:, 2]
  y1, z1 = cr * y - sr * z, sr * y + cr * z  # Rx(roll)
  x2, z2 = cp * x + sp * z1, -sp * x + cp * z1  # Ry(pitch)
  return torch.stack([x2, y1, z2], dim=-1)
