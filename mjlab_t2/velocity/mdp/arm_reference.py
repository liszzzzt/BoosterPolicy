"""Arm reference generator and arm follower.

The policy never moves the arms. In the kitchen the arms are driven by MoveIt;
in training this command term plays MoveIt's role:

  ArmReferenceCommand   makes a smooth random arm trajectory for each robot and
                        exposes it to the policy as 42 numbers:
                        [ref(now), ref(now + 0.1 s), ref(now + 0.3 s)], each 14
                        joints, relative to the default arm pose.
  ArmFollowAction       an action term with 0 policy outputs. Every physics step
                        it sends the arm joints to ref(now) and the head joints
                        to their default, like the kitchen's own arm controller.

Trajectory, per arm (spec section "Arm reference generator"):
  target = default + alpha * u * delta,  u ~ U(-1, 1) per joint,
           delta = min(half the joint range, 1.5 rad), clamped to soft limits
  move   = minimum-jerk from the current point to the target, 1-3 s, made
           longer if needed so no joint goes faster than 1 rad/s
  hold   = 0.5-3 s at the target
  alpha  = curriculum on the training iteration (0 until 2,000, then up)
  30% of robots keep both arms at default for the episode; otherwise each arm
  is active with probability 0.7.
  Self-collision guard: if an arm presses on the robot with more than 10 N for
  more than 0.1 s, that arm gets a new target from where it is now.

Run 5: with target_ranges set, a random target is default + alpha * u * (hi -
default) for u >= 0 and default + alpha * u * (default - lo) for u < 0, with
u uniform in [-1, 1] per joint: alpha 1 reaches the per-joint range (left arm
given, right arm mirrored); max_delta is then not used.

Run 4: with probability p (curriculum), a new target is one of the predefined
kitchen poses (t2_constants.KITCHEN_ARM_POSES, mirrored for the right arm)
plus +-0.15 rad per joint, instead of a random one.

Run 4: in a share of the robots with both arms active (prob_mirrored), the
right arm mirrors the left arm exactly (same poses, same timing), as in
two-handed kitchen work and the "both arms" part of the hardware test.

The next segment is always sampled in advance, so the 0.1 s / 0.3 s previews are
exact even when a hold is about to end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from mjlab_t2 import t2_constants as C

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

NUM_ARMS = 2
JOINTS_PER_ARM = 7


def _min_jerk(s: torch.Tensor) -> torch.Tensor:
  """Minimum-jerk progress 0 -> 1 for s in [0, 1] (zero vel and acc at ends)."""
  s = s.clamp(0.0, 1.0)
  return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)


def piecewise_linear(points: tuple[tuple[float, float], ...], x: float) -> float:
  """Value at x of the line through (x, y) points; flat before/after the ends."""
  if x <= points[0][0]:
    return points[0][1]
  for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
    if x <= x1:
      return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
  return points[-1][1]


@dataclass(kw_only=True)
class ArmReferenceCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  # Only resampled at reset; the segments run on their own clock.
  resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
  preview_times: tuple[float, ...] = (0.1, 0.3)
  # (training iteration, alpha). Spec: 0 until 2,000, 0.3 by 4,000, 0.6 by 8,000.
  alpha_schedule: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (2000.0, 0.0),
    (4000.0, 0.3),
    (8000.0, 0.6),
  )
  steps_per_iteration: int = 24  # must match the runner's num_steps_per_env
  max_delta: float = 1.5  # rad, cap on half the joint range
  move_time_range: tuple[float, float] = (1.0, 3.0)
  hold_time_range: tuple[float, float] = (0.5, 3.0)
  max_joint_speed: float = 1.0  # rad/s
  prob_both_arms_still: float = 0.3
  prob_arm_active: float = 0.7
  # Self-collision guard.
  contact_sensor_name: str | None = "arm_self_contact"
  contact_force_threshold: float = 10.0  # N
  contact_time_threshold: float = 0.1  # s
  # Fixed alpha for play / tests; None means use the schedule.
  alpha_override: float | None = None
  arm_joint_names: tuple[str, ...] = field(default_factory=lambda: tuple(C.ARM_JOINTS))
  # Run 5: per-joint (lo, hi) target range for the left arm at alpha 1
  # (right arm mirrored); None = run 3's default +- min(half range, max_delta).
  target_ranges: tuple[tuple[float, float], ...] | None = None
  # Run 4: kitchen pose library (absolute left-arm poses; empty = off).
  pose_library: tuple[tuple[float, ...], ...] = ()
  # (training iteration, probability that a new target is a library pose).
  pose_prob_schedule: tuple[tuple[float, float], ...] = ((0.0, 0.0),)
  pose_jitter: float = 0.15  # rad, uniform per joint
  # Run 4: probability (per episode, among robots with both arms active) that
  # the right arm mirrors the left arm.
  prob_mirrored: float = 0.0
  mirror_signs: tuple[float, ...] = C.ARM_MIRROR_SIGNS
  # Fixed probability for play / tests; None means use the schedule.
  pose_prob_override: float | None = None

  def build(self, env: ManagerBasedRlEnv) -> ArmReferenceCommand:
    return ArmReferenceCommand(self, env)


class ArmReferenceCommand(CommandTerm):
  cfg: ArmReferenceCommandCfg

  def __init__(self, cfg: ArmReferenceCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    ids, _ = self.robot.find_joints(list(cfg.arm_joint_names), preserve_order=True)
    assert len(ids) == NUM_ARMS * JOINTS_PER_ARM
    self.arm_joint_ids = torch.tensor(ids, device=self.device, dtype=torch.long)

    n, dev = self.num_envs, self.device
    shape = (n, NUM_ARMS, JOINTS_PER_ARM)
    default = self.robot.data.default_joint_pos[:, self.arm_joint_ids]
    self.default = default.view(shape).clone()

    # Joint range from the model (first world), soft-limited like mjlab does.
    rng = self.robot.data.joint_pos_limits[0, self.arm_joint_ids].view(NUM_ARMS, JOINTS_PER_ARM, 2)
    mid = rng.mean(-1)
    half = (rng[..., 1] - rng[..., 0]) / 2
    self.soft_lo = mid - 0.9 * half
    self.soft_hi = mid + 0.9 * half
    self.delta = half.clamp(max=cfg.max_delta)
    self.span_hi = self.span_lo = None
    if cfg.target_ranges is not None:
      lo_l = torch.tensor([r[0] for r in cfg.target_ranges], device=dev, dtype=torch.float)
      hi_l = torch.tensor([r[1] for r in cfg.target_ranges], device=dev, dtype=torch.float)
      sg = torch.tensor(cfg.mirror_signs, device=dev, dtype=torch.float)
      # Right arm: mirrored joints swap and negate the bounds.
      lo_r = torch.where(sg > 0, lo_l, -hi_l)
      hi_r = torch.where(sg > 0, hi_l, -lo_l)
      lo, hi = torch.stack([lo_l, lo_r]), torch.stack([hi_l, hi_r])  # (2, 7), broadcast over robots
      self.span_hi = (hi - self.default).clamp(min=0.0)
      self.span_lo = (self.default - lo).clamp(min=0.0)
    if cfg.pose_library:
      left = torch.tensor(cfg.pose_library, device=dev, dtype=torch.float)  # (P, 7)
      signs = torch.tensor(cfg.mirror_signs, device=dev, dtype=torch.float)
      self.library = torch.stack([left, left * signs], dim=1)  # (P, 2, 7)
    else:
      self.library = None

    self.clock = torch.zeros(n, device=dev)
    self.start = self.default.clone()
    self.target = self.default.clone()
    self.t0 = torch.zeros(n, NUM_ARMS, device=dev)
    self.move = torch.ones(n, NUM_ARMS, device=dev)
    self.hold = torch.ones(n, NUM_ARMS, device=dev)
    self.next_target = self.default.clone()
    self.next_move = torch.ones(n, NUM_ARMS, device=dev)
    self.next_hold = torch.ones(n, NUM_ARMS, device=dev)
    self.active = torch.zeros(n, NUM_ARMS, dtype=torch.bool, device=dev)
    self.mirrored = torch.zeros(n, dtype=torch.bool, device=dev)
    self.mirror_signs = torch.tensor(cfg.mirror_signs, device=dev, dtype=torch.float)
    self.contact_time = torch.zeros(n, NUM_ARMS, device=dev)

    n_out = NUM_ARMS * JOINTS_PER_ARM * (1 + len(cfg.preview_times))
    self._command = torch.zeros(n, n_out, device=dev)
    self.metrics["arm_ref_error"] = torch.zeros(n, device=dev)
    self.metrics["arm_ref_alpha"] = torch.zeros(n, device=dev)
    self.metrics["arm_guard_triggers"] = torch.zeros(n, device=dev)
    self.metrics["arm_pose_prob"] = torch.zeros(n, device=dev)

  # -- public ------------------------------------------------------------------

  @property
  def command(self) -> torch.Tensor:
    """(num_envs, 42): [now, +0.1 s, +0.3 s] x 14 arm joints, minus default."""
    return self._command

  @property
  def alpha(self) -> float:
    if self.cfg.alpha_override is not None:
      return self.cfg.alpha_override
    iteration = self._env.common_step_counter / self.cfg.steps_per_iteration
    return piecewise_linear(self.cfg.alpha_schedule, iteration)

  @property
  def pose_prob(self) -> float:
    if self.library is None:
      return 0.0
    if self.cfg.pose_prob_override is not None:
      return self.cfg.pose_prob_override
    iteration = self._env.common_step_counter / self.cfg.steps_per_iteration
    return piecewise_linear(self.cfg.pose_prob_schedule, iteration)

  def reference_now(self) -> torch.Tensor:
    """(num_envs, 14) absolute arm joint targets for this moment."""
    return self._eval(self.clock).reshape(self.num_envs, -1)

  def hold_pose(self, env_ids: torch.Tensor, arm_q: torch.Tensor, hold_s: float = 1.0e6) -> None:
    """Jump the reference to a fixed absolute arm pose (num_envs_sel, 14) and
    keep it there for hold_s seconds. For tests and scripted play only."""
    q = arm_q.view(len(env_ids), NUM_ARMS, JOINTS_PER_ARM)
    self.start[env_ids] = q
    self.target[env_ids] = q
    self.next_target[env_ids] = q
    self.t0[env_ids] = self.clock[env_ids].unsqueeze(-1)
    self.move[env_ids] = 0.01
    self.hold[env_ids] = hold_s
    self._write_command()

  # -- trajectory ----------------------------------------------------------------

  def _sample_targets(self, env_ids: torch.Tensor) -> torch.Tensor:
    u = torch.rand(len(env_ids), NUM_ARMS, JOINTS_PER_ARM, device=self.device) * 2 - 1
    on = self.active[env_ids].unsqueeze(-1).float()
    if self.span_hi is not None:
      span = torch.where(u >= 0, self.span_hi[env_ids], self.span_lo[env_ids])
      t = self.default[env_ids] + self.alpha * on * u * span
    else:
      t = self.default[env_ids] + self.alpha * on * u * self.delta
    p = self.pose_prob
    if self.library is not None and p > 0.0:
      k = len(env_ids)
      pick = torch.randint(len(self.library), (k, NUM_ARMS), device=self.device)
      arm = torch.arange(NUM_ARMS, device=self.device).expand(k, NUM_ARMS)
      poses = self.library[pick, arm]  # (k, 2, 7)
      poses = poses + self.cfg.pose_jitter * (torch.rand_like(poses) * 2 - 1)
      use = (torch.rand(k, NUM_ARMS, device=self.device) < p) & self.active[env_ids]
      t = torch.where(use.unsqueeze(-1), poses, t)
    return torch.maximum(torch.minimum(t, self.soft_hi), self.soft_lo)

  def _sample_move_time(self, start: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    lo, hi = self.cfg.move_time_range
    t = torch.empty(start.shape[:2], device=self.device).uniform_(lo, hi)
    # Peak speed of a minimum-jerk move is 1.875 * distance / time.
    t_min = 1.875 * (target - start).abs().amax(-1) / self.cfg.max_joint_speed
    return torch.maximum(t, t_min)

  def _sample_hold_time(self, k: int) -> torch.Tensor:
    lo, hi = self.cfg.hold_time_range
    return torch.empty(k, NUM_ARMS, device=self.device).uniform_(lo, hi)

  def _sample_next(self, env_ids: torch.Tensor) -> None:
    nt = self._sample_targets(env_ids)
    self.next_move[env_ids] = self._sample_move_time(self.target[env_ids], nt)
    self.next_target[env_ids] = nt
    self.next_hold[env_ids] = self._sample_hold_time(len(env_ids))

  def _eval(self, t: torch.Tensor) -> torch.Tensor:
    """Arm positions (num_envs, 2, 7) at absolute times t (num_envs,)."""
    t = t.unsqueeze(-1)  # (n, 1) -> broadcast over arms
    tau = t - self.t0
    cur = self.start + _min_jerk(tau / self.move).unsqueeze(-1) * (self.target - self.start)
    seg_end = self.move + self.hold
    tau2 = tau - seg_end
    nxt = self.target + _min_jerk(tau2 / self.next_move).unsqueeze(-1) * (
      self.next_target - self.target
    )
    return torch.where((tau2 > 0).unsqueeze(-1), nxt, cur)

  def _advance_segments(self) -> None:
    done = self.clock.unsqueeze(-1) >= self.t0 + self.move + self.hold  # (n, 2)
    if not done.any():
      return
    d3 = done.unsqueeze(-1)
    self.t0 = torch.where(done, self.t0 + self.move + self.hold, self.t0)
    self.start = torch.where(d3, self.target, self.start)
    self.target = torch.where(d3, self.next_target, self.target)
    self.move = torch.where(done, self.next_move, self.move)
    self.hold = torch.where(done, self.next_hold, self.hold)
    # Pre-sample the following segment for the arms that moved on.
    env_ids = done.any(-1).nonzero().flatten()
    old_t, old_m, old_h = (
      self.next_target[env_ids].clone(),
      self.next_move[env_ids].clone(),
      self.next_hold[env_ids].clone(),
    )
    self._sample_next(env_ids)
    keep = ~done[env_ids]
    self.next_target[env_ids] = torch.where(keep.unsqueeze(-1), old_t, self.next_target[env_ids])
    self.next_move[env_ids] = torch.where(keep, old_m, self.next_move[env_ids])
    self.next_hold[env_ids] = torch.where(keep, old_h, self.next_hold[env_ids])
    self._apply_mirror()

  def _retarget(self, mask: torch.Tensor) -> None:
    """New target from the current point for the (env, arm) pairs in mask."""
    env_ids = mask.any(-1).nonzero().flatten()
    if len(env_ids) == 0:
      return
    m = mask[env_ids]
    m3 = m.unsqueeze(-1)
    now = self._eval(self.clock)[env_ids]
    new_t = self._sample_targets(env_ids)
    new_m = self._sample_move_time(now, new_t)
    self.start[env_ids] = torch.where(m3, now, self.start[env_ids])
    self.target[env_ids] = torch.where(m3, new_t, self.target[env_ids])
    self.t0[env_ids] = torch.where(m, self.clock[env_ids].unsqueeze(-1), self.t0[env_ids])
    self.move[env_ids] = torch.where(m, new_m, self.move[env_ids])
    self.hold[env_ids] = torch.where(m, self._sample_hold_time(len(env_ids)), self.hold[env_ids])
    old = (self.next_target[env_ids].clone(), self.next_move[env_ids].clone(), self.next_hold[env_ids].clone())
    self._sample_next(env_ids)
    self.next_target[env_ids] = torch.where(m3, self.next_target[env_ids], old[0])
    self.next_move[env_ids] = torch.where(m, self.next_move[env_ids], old[1])
    self.next_hold[env_ids] = torch.where(m, self.next_hold[env_ids], old[2])
    self._apply_mirror()

  def _apply_mirror(self) -> None:
    """Mirrored robots: the right arm copies the left arm's segments."""
    m = self.mirrored
    if not m.any():
      return
    sg = self.mirror_signs
    for name in ("start", "target", "next_target"):
      x = getattr(self, name)
      x[m, 1] = x[m, 0] * sg
    for name in ("t0", "move", "hold", "next_move", "next_hold"):
      x = getattr(self, name)
      x[m, 1] = x[m, 0]

  def _write_command(self) -> None:
    times = [self.clock] + [self.clock + dt for dt in self.cfg.preview_times]
    parts = [(self._eval(t) - self.default).reshape(self.num_envs, -1) for t in times]
    self._command[:] = torch.cat(parts, dim=-1)

  # -- CommandTerm hooks ---------------------------------------------------------

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    """Episode start: pick which arms move, hold at default, pre-sample a move."""
    k = len(env_ids)
    still = torch.rand(k, device=self.device) < self.cfg.prob_both_arms_still
    arm_on = torch.rand(k, NUM_ARMS, device=self.device) < self.cfg.prob_arm_active
    self.active[env_ids] = arm_on & ~still.unsqueeze(-1)
    both = self.active[env_ids].all(-1)
    self.mirrored[env_ids] = both & (torch.rand(k, device=self.device) < self.cfg.prob_mirrored)
    self.clock[env_ids] = 0.0
    self.start[env_ids] = self.default[env_ids]
    self.target[env_ids] = self.default[env_ids]
    self.t0[env_ids] = 0.0
    self.move[env_ids] = 0.01
    self.hold[env_ids] = self._sample_hold_time(k)
    self.contact_time[env_ids] = 0.0
    self._sample_next(env_ids)
    self._apply_mirror()
    self._write_command()

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:  # reset path: state already set in _resample_command
      self._write_command()
      return
    self.clock += self._env.step_dt
    self._advance_segments()
    if self.cfg.contact_sensor_name is not None:
      sensor = self._env.scene[self.cfg.contact_sensor_name]
      force = sensor.data.force.norm(dim=-1)  # (n, 2): one primary per arm
      pressing = force > self.cfg.contact_force_threshold
      self.contact_time = torch.where(pressing, self.contact_time + self._env.step_dt, 0.0)
      trigger = self.contact_time > self.cfg.contact_time_threshold
      # Mirrored robots: a contact on either arm retargets both.
      trigger = torch.where(self.mirrored.unsqueeze(-1), trigger.any(-1, keepdim=True).expand_as(trigger), trigger)
      if trigger.any():
        self._retarget(trigger)
        self.contact_time[trigger] = 0.0
        self.metrics["arm_guard_triggers"] += trigger.float().sum(-1)
    self._write_command()

  def _update_metrics(self) -> None:
    q = self.robot.data.joint_pos[:, self.arm_joint_ids]
    err = (q - self.reference_now()).abs().mean(-1)
    steps = self._env.max_episode_length
    self.metrics["arm_ref_error"] += err / steps
    self.metrics["arm_ref_alpha"][:] = self.alpha
    self.metrics["arm_pose_prob"][:] = self.pose_prob


@dataclass(kw_only=True)
class ArmFollowActionCfg(ActionTermCfg):
  """Head to default and arms to the arm reference; takes no policy outputs."""

  entity_name: str = "robot"
  command_name: str = "arm_ref"
  head_joint_names: tuple[str, ...] = field(default_factory=lambda: tuple(C.HEAD_JOINTS))

  def build(self, env: ManagerBasedRlEnv) -> ArmFollowAction:
    return ArmFollowAction(self, env)


class ArmFollowAction(ActionTerm):
  cfg: ArmFollowActionCfg

  def __init__(self, cfg: ArmFollowActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    head_ids, _ = self._entity.find_joints(list(cfg.head_joint_names), preserve_order=True)
    self._head_ids = torch.tensor(head_ids, device=self.device, dtype=torch.long)
    self._raw = torch.zeros(self.num_envs, 0, device=self.device)

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  def process_actions(self, actions: torch.Tensor) -> None:
    pass

  def apply_actions(self) -> None:
    cmd: ArmReferenceCommand = self._env.command_manager.get_term(self.cfg.command_name)
    arm_ids = cmd.arm_joint_ids
    ids = torch.cat([self._head_ids, arm_ids])
    default = self._entity.data.default_joint_pos
    target = torch.cat([default[:, self._head_ids], cmd.reference_now()], dim=-1)
    # Same encoder-bias model as mjlab's JointPositionAction.
    target = target - self._entity.data.encoder_bias[:, ids]
    self._entity.set_joint_position_target(target, joint_ids=ids)
