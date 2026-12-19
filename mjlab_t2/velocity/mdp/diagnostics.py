"""Training diagnostics for run 2 (logging only; nothing here touches the reward).

Everything is computed once per policy step by one shared T2Diagnostics object
and exposed as mjlab metrics, which appear in the console and TensorBoard as
Episode_Metrics/<name>. Each value is an average over one episode, then over the
robots whose episodes ended in that iteration.

Per policy joint j (15; short names like L_hip_pitch, waist_roll):
  lim_frac_<j>    fraction of steps the joint is past its soft limit
  lim_dist_<j>    mean distance past the soft limit (rad, 0 when inside)
  tau_frac_<j>    mean |torque| / that robot's torque limit
  tau_sat_<j>     fraction of steps at >= 98% of the torque limit
  vel_over50_<j>  fraction of steps above 50% of Booster's official max speed
                  (run 3; says whether a speed-torque motor model is needed)
Arms (14 joints together):
  lim_frac_arms   fraction of steps any arm joint is past its soft limit
Gait, per foot (L / R):
  swing_peak_<f>  average peak height of completed swings (m)
  steps_per_s_<f> touchdowns per second
  knee_stance_<f> average knee angle while the foot is on the floor (rad)
  knee_swing_<f>  average peak knee angle of completed swings (rad)
Upper body:
  pelvis_tilt_deg, torso_tilt_deg   tilt from vertical (deg)
  waist_pitch_deg, waist_roll_deg   mean |waist angle| (deg)
Tracking (per step, not mjlab's episode-summed version):
  err_lin_moving, err_lin_standing   |v_cmd_xy - v_xy| (m/s) while the command
                                     is moving / zero
  err_yaw_moving, err_yaw_standing   |w_cmd - w_z| (rad/s), same split

"While ..." metrics are conditional averages: averaged only over the steps
where the condition holds. They read 0 for an episode in which the condition
never happened.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.metrics_manager import MetricsTermCfg

from mjlab_t2 import t2_constants as C

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

MOVING_THRESHOLD = 0.1  # command norm above which the robot counts as "moving"
SATURATION = 0.98


def short_name(joint: str) -> str:
  """left_hip_pitch_joint -> L_hip_pitch, left_knee_pitch_joint -> L_knee."""
  s = joint.replace("_joint", "").replace("left_", "L_").replace("right_", "R_")
  return s.replace("knee_pitch", "knee")


class T2Diagnostics:
  """Shared state; updated once per env step (on the first metric read)."""

  def __init__(self, env: ManagerBasedRlEnv):
    self.env = env
    self.robot: Entity = env.scene["robot"]
    n, dev = env.num_envs, env.device
    self.n, self.dev = n, dev
    names = self.robot.joint_names

    # Soft limits as the joint-limit penalty uses them (with T2 overrides).
    lim = self.robot.data.soft_joint_pos_limits[0].clone()
    for name, (lo, hi) in C.SOFT_LIMIT_OVERRIDES.items():
      j = names.index(name)
      lim[j, 0], lim[j, 1] = lo, hi
    self.lim = lim

    self.pol_ids = torch.tensor([names.index(j) for j in C.POLICY_JOINTS], device=dev)
    self.arm_ids = torch.tensor([names.index(j) for j in C.ARM_JOINTS], device=dev)
    act_local = [self.robot.find_actuators([f"^{j}$"])[0][0] for j in C.POLICY_JOINTS]
    self.pol_act = torch.tensor(act_local, device=dev)
    self.pol_ctrl = self.robot.indexing.ctrl_ids[self.pol_act]
    self.max_speed = torch.tensor([C.MAX_JOINT_SPEED[j] for j in C.POLICY_JOINTS], device=dev)
    self.knee_ids = torch.tensor(
      [names.index("left_knee_pitch_joint"), names.index("right_knee_pitch_joint")], device=dev
    )
    self.waist_pitch = names.index("waist_pitch_joint")
    self.waist_roll = names.index("waist_roll_joint")
    self.pelvis_body = self.robot.find_bodies([f"^{C.PELVIS_BODY}$"])[0][0]

    self.values: dict[str, torch.Tensor] = {}
    self._last_step = -1
    self._last_reset: tuple[int, int] | None = None
    # Running conditional sums / counts per robot, reset per episode.
    self.sums: dict[str, torch.Tensor] = {}
    self.cnts: dict[str, torch.Tensor] = {}
    # Swing tracking per foot.
    self.prev_contact = torch.ones(n, 2, dtype=torch.bool, device=dev)
    self.swing_max_h = torch.zeros(n, 2, device=dev)
    self.swing_max_knee = torch.zeros(n, 2, device=dev)

  # -- helpers -------------------------------------------------------------------

  def _cond(self, key: str, value: torch.Tensor, mask: torch.Tensor) -> None:
    """Accumulate value where mask is true; expose the running mean."""
    if key not in self.sums:
      self.sums[key] = torch.zeros(self.n, device=self.dev)
      self.cnts[key] = torch.zeros(self.n, device=self.dev)
    m = mask.float()
    self.sums[key] += value * m
    self.cnts[key] += m
    self.values[key] = self.sums[key] / self.cnts[key].clamp(min=1.0)

  def reset(self, env_ids) -> None:
    # Every metric term forwards its reset here; do the work once per call site.
    token = (self.env.common_step_counter, id(env_ids))
    if token == self._last_reset:
      return
    self._last_reset = token
    for key in self.sums:
      self.sums[key][env_ids] = 0.0
      self.cnts[key][env_ids] = 0.0
    self.prev_contact[env_ids] = True
    self.swing_max_h[env_ids] = 0.0
    self.swing_max_knee[env_ids] = 0.0

  @staticmethod
  def _tilt_deg(quat_wxyz: torch.Tensor) -> torch.Tensor:
    # z-axis of the body in world: tilt = angle between it and world up.
    w, x, y, z = quat_wxyz.unbind(-1)
    zz = 1.0 - 2.0 * (x * x + y * y)
    return torch.rad2deg(torch.acos(zz.clamp(-1.0, 1.0)))

  # -- update --------------------------------------------------------------------

  def update(self) -> None:
    step = self.env.common_step_counter
    if step == self._last_step:
      return
    self._last_step = step
    d = self.robot.data
    q = d.joint_pos
    v = self.values

    # Joint limits.
    over = (self.lim[:, 0] - q).clamp(min=0.0) + (q - self.lim[:, 1]).clamp(min=0.0)
    for k, j in enumerate(C.POLICY_JOINTS):
      col = over[:, self.pol_ids[k]]
      v[f"lim_frac_{short_name(j)}"] = (col > 0).float()
      v[f"lim_dist_{short_name(j)}"] = col
    v["lim_frac_arms"] = (over[:, self.arm_ids] > 0).any(-1).float()

    # Torques against each robot's (randomized) limit.
    tau = d.actuator_force[:, self.pol_act].abs()
    frc = self.env.sim.model.actuator_forcerange
    limit = frc[:, self.pol_ctrl, 1] if frc.dim() == 3 else frc[self.pol_ctrl, 1].expand_as(tau)
    frac = tau / limit.clamp(min=1e-6)
    for k, j in enumerate(C.POLICY_JOINTS):
      v[f"tau_frac_{short_name(j)}"] = frac[:, k]
      v[f"tau_sat_{short_name(j)}"] = (frac[:, k] >= SATURATION).float()

    # Joint speed against the official maximum.
    over50 = d.joint_vel[:, self.pol_ids].abs() > 0.5 * self.max_speed
    for k, j in enumerate(C.POLICY_JOINTS):
      v[f"vel_over50_{short_name(j)}"] = over50[:, k].float()

    # Gait.
    contact = (self.env.scene["feet_ground_contact"].data.found > 0).view(self.n, -1)[:, :2]
    height = self.env.scene["foot_height_scan"].data.heights.view(self.n, -1)[:, :2]
    knee = q[:, self.knee_ids]
    in_air = ~contact
    self.swing_max_h = torch.where(in_air, torch.maximum(self.swing_max_h, height), self.swing_max_h)
    self.swing_max_knee = torch.where(
      in_air, torch.maximum(self.swing_max_knee, knee), self.swing_max_knee
    )
    touchdown = contact & ~self.prev_contact
    for f, side in enumerate(("L", "R")):
      self._cond(f"swing_peak_{side}", self.swing_max_h[:, f], touchdown[:, f])
      self._cond(f"knee_swing_{side}", self.swing_max_knee[:, f], touchdown[:, f])
      self._cond(f"knee_stance_{side}", knee[:, f], contact[:, f])
      v[f"steps_per_s_{side}"] = touchdown[:, f].float() / self.env.step_dt
    self.swing_max_h = torch.where(touchdown, torch.zeros_like(self.swing_max_h), self.swing_max_h)
    self.swing_max_knee = torch.where(touchdown, torch.zeros_like(self.swing_max_knee), self.swing_max_knee)
    self.prev_contact = contact

    # Upper body.
    v["pelvis_tilt_deg"] = self._tilt_deg(d.body_link_quat_w[:, self.pelvis_body])
    v["torso_tilt_deg"] = self._tilt_deg(d.root_link_quat_w)
    v["waist_pitch_deg"] = torch.rad2deg(q[:, self.waist_pitch].abs())
    v["waist_roll_deg"] = torch.rad2deg(q[:, self.waist_roll].abs())

    # Tracking, per step, in the trunk's heading frame (as the command is).
    cmd = self.env.command_manager.get_command("twist")
    lin_b = d.root_link_lin_vel_b[:, :2]
    ang_z = d.root_link_ang_vel_b[:, 2]
    err_lin = (cmd[:, :2] - lin_b).norm(dim=-1)
    err_yaw = (cmd[:, 2] - ang_z).abs()
    moving = cmd.norm(dim=-1) > MOVING_THRESHOLD
    self._cond("err_lin_moving", err_lin, moving)
    self._cond("err_lin_standing", err_lin, ~moving)
    self._cond("err_yaw_moving", err_yaw, moving)
    self._cond("err_yaw_standing", err_yaw, ~moving)


def _shared(env: ManagerBasedRlEnv) -> T2Diagnostics:
  diag = getattr(env, "_t2_diagnostics", None)
  if diag is None:
    diag = T2Diagnostics(env)
    env._t2_diagnostics = diag
  return diag


class diag_value:
  """Metric term reading one key of the shared diagnostics."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    self.key = cfg.params["key"]
    self.diag = _shared(env)

  def reset(self, env_ids=None) -> None:
    self.diag.reset(slice(None) if env_ids is None else env_ids)

  def __call__(self, env: ManagerBasedRlEnv, key: str) -> torch.Tensor:
    self.diag.update()
    value = self.diag.values.get(key)
    if value is None:  # conditional metric with no events yet
      return torch.zeros(env.num_envs, device=env.device)
    return value


# Conditional metrics report their running episode mean, so the episode value
# is the last one (reduce="last"); plain per-step metrics are averaged.
_CONDITIONAL_PREFIXES = ("swing_peak_", "knee_swing_", "knee_stance_", "err_")


def diagnostic_metric_cfgs() -> dict[str, MetricsTermCfg]:
  keys = []
  for j in C.POLICY_JOINTS:
    s = short_name(j)
    keys += [f"lim_frac_{s}", f"lim_dist_{s}", f"tau_frac_{s}", f"tau_sat_{s}", f"vel_over50_{s}"]
  keys += ["lim_frac_arms"]
  for side in ("L", "R"):
    keys += [f"swing_peak_{side}", f"steps_per_s_{side}", f"knee_stance_{side}", f"knee_swing_{side}"]
  keys += ["pelvis_tilt_deg", "torso_tilt_deg", "waist_pitch_deg", "waist_roll_deg"]
  keys += ["err_lin_moving", "err_lin_standing", "err_yaw_moving", "err_yaw_standing"]
  cfgs = {}
  for key in keys:
    reduce = "last" if key.startswith(_CONDITIONAL_PREFIXES) else "mean"
    cfgs[key] = MetricsTermCfg(func=diag_value, params={"key": key}, reduce=reduce)
  return cfgs

