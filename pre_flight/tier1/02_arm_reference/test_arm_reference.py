"""02 - The arm reference generator makes the trajectories the spec describes.

Robots are hoisted (held in the air) so nobody falls and resets mid-test.
"""

import pytest
import torch

from mjlab_t2.velocity.mdp import piecewise_linear

PREVIEW_STEPS = (5, 15)  # +0.1 s and +0.3 s at 50 Hz


def test_alpha_schedule():
  sched = ((0.0, 0.0), (2000.0, 0.0), (4000.0, 0.3), (8000.0, 0.6))
  assert piecewise_linear(sched, 0) == 0.0
  assert piecewise_linear(sched, 2000) == 0.0
  assert piecewise_linear(sched, 3000) == pytest.approx(0.15)
  assert piecewise_linear(sched, 4000) == pytest.approx(0.3)
  assert piecewise_linear(sched, 8000) == pytest.approx(0.6)
  assert piecewise_linear(sched, 20000) == pytest.approx(0.6)


def test_alpha_zero_keeps_arms_at_default(hoist):
  env = hoist.env
  arm = env.command_manager.get_term("arm_ref")
  for _ in range(100):
    hoist.step()
    assert arm.command.abs().max() < 1e-6


def test_smooth_limited_and_preview_exact(hoist):
  env = hoist.env
  arm = env.command_manager.get_term("arm_ref")
  arm.cfg.alpha_override = 0.6
  arm.cfg.contact_sensor_name = None  # guard would legitimately break the preview
  env.command_manager.reset(torch.arange(env.num_envs, device=env.device))
  n_steps = 400  # 8 s: several moves and holds per arm
  history = []
  for _ in range(n_steps):
    hoist.step()
    history.append(arm.command.clone())
  h = torch.stack(history)  # (T, n, 42)
  now = h[..., :14]

  # Speed: no joint faster than 1 rad/s (+ small slack for discretization).
  speed = (now[1:] - now[:-1]).abs() / env.step_dt
  print(f"  max joint speed {speed.max():.3f} rad/s")
  assert speed.max() <= 1.0 + 1e-3

  # Smooth: no step-to-step jump in velocity bigger than a minimum-jerk move allows.
  acc = (speed[1:] - speed[:-1]).abs() / env.step_dt
  print(f"  max joint accel {acc.max():.3f} rad/s^2")
  assert acc.max() < 6.0

  # Within soft limits.
  q_abs = now + arm.default.view(1, env.num_envs, 14)
  lo = arm.soft_lo.view(1, 1, 14) - 1e-5
  hi = arm.soft_hi.view(1, 1, 14) + 1e-5
  assert ((q_abs >= lo) & (q_abs <= hi)).all()

  # Previews: what the command said at step k for +0.1 s / +0.3 s is what
  # "now" says 5 / 15 steps later.
  for j, k in enumerate(PREVIEW_STEPS):
    pred = h[: n_steps - k, :, 14 * (j + 1): 14 * (j + 2)]
    actual = now[k:]
    err = (pred - actual).abs().max()
    print(f"  preview +{k * env.step_dt:.1f} s max error {err:.2e} rad")
    assert err < 1e-4

  # Inactive arms never move; active arms do.
  moved = now.abs().amax(0).view(env.num_envs, 2, 7).amax(-1) > 1e-6
  assert torch.equal(moved, arm.active), "an arm moved that was not active (or vice versa)"


def test_arms_follow_reference(hoist):
  """The PD keeps real arm angles near the reference while hoisted."""
  env = hoist.env
  arm = env.command_manager.get_term("arm_ref")
  arm.cfg.alpha_override = 0.6
  env.command_manager.reset(torch.arange(env.num_envs, device=env.device))
  robot = env.scene["robot"]
  errs = []
  for _ in range(300):
    hoist.step()
    q = robot.data.joint_pos[:, arm.arm_joint_ids]
    errs.append((q - arm.reference_now()).abs())
  e = torch.stack(errs[50:])
  print(f"  arm tracking error: mean {e.mean():.3f} rad, 99th pct {e.flatten().quantile(0.99):.3f} rad")
  assert e.mean() < 0.1


def test_robot_selection_fractions(env):
  """30% of robots keep both arms still; otherwise each arm active w.p. 0.7.
  Expected active-arm fraction = 0.7 * 0.7 = 0.49."""
  arm = env.command_manager.get_term("arm_ref")
  ids = torch.arange(env.num_envs, device=env.device)
  still, active = 0.0, 0.0
  rounds = 400
  for _ in range(rounds):
    arm._resample_command(ids)
    still += (~arm.active.any(-1)).float().mean().item()
    active += arm.active.float().mean().item()
  still, active = still / rounds, active / rounds
  print(f"  both arms still: {still:.3f} (expect 0.3 + 0.7*0.09 = 0.363), arm active: {active:.3f} (expect 0.49)")
  assert abs(still - 0.363) < 0.03
  assert abs(active - 0.49) < 0.03


def test_run5_ranges(fresh):
  """Run 5: at alpha 1 every random target of an active arm lies in the
  per-joint range (t2_constants.RUN5_ARM_RANGES, right arm mirrored) and the
  samples reach close to both ends of each range."""
  from mjlab_t2 import t2_constants as C

  env = fresh
  arm = env.command_manager.get_term("arm_ref")
  assert arm.span_hi is not None
  sg = torch.tensor(C.ARM_MIRROR_SIGNS, device=env.device)
  lo_l = torch.tensor([r[0] for r in C.RUN5_ARM_RANGES], device=env.device)
  hi_l = torch.tensor([r[1] for r in C.RUN5_ARM_RANGES], device=env.device)
  lo = torch.stack([lo_l, torch.where(sg > 0, lo_l, -hi_l)])
  hi = torch.stack([hi_l, torch.where(sg > 0, hi_l, -lo_l)])
  ids = torch.arange(env.num_envs, device=env.device)
  saved = arm.active.clone()
  arm.active[:] = True
  arm.cfg.alpha_override = 1.0
  try:
    t = torch.cat([arm._sample_targets(ids) for _ in range(50)])
  finally:
    arm.active[:] = saved
    arm.cfg.alpha_override = 0.0
  assert ((t >= lo - 1e-5) & (t <= hi + 1e-5)).all()
  reach_lo = (t.amin(0) - lo).abs().max().item()
  reach_hi = (hi - t.amax(0)).abs().max().item()
  print(f"  samples come within {reach_lo:.3f} / {reach_hi:.3f} rad of the range ends")
  assert reach_lo < 0.1 and reach_hi < 0.1


def test_mirrored_arms(hoist):
  """Run 4 option (off in run 5): a mirrored robot's right arm reference is the left arm's, mirrored,
  at every moment (poses and timing)."""
  env = hoist.env
  arm = env.command_manager.get_term("arm_ref")
  ids = torch.arange(env.num_envs, device=env.device)
  arm.cfg.alpha_override, arm.cfg.pose_prob_override, arm.cfg.prob_mirrored = 0.8, 0.5, 1.0
  arm.cfg.prob_both_arms_still, arm.cfg.prob_arm_active = 0.0, 1.0
  try:
    arm._resample_command(ids)
    assert arm.mirrored.all()
    sg = arm.mirror_signs
    worst = 0.0
    for _ in range(300):
      hoist.step()
      ref = arm.reference_now().view(env.num_envs, 2, 7)
      worst = max(worst, (ref[:, 1] - ref[:, 0] * sg).abs().max().item())
    print(f"  max |right - mirrored left| over 6 s: {worst:.2e} rad")
    assert worst < 1e-5
  finally:
    arm.cfg.alpha_override, arm.cfg.pose_prob_override, arm.cfg.prob_mirrored = 0.0, 0.0, 0.0
    arm.cfg.prob_both_arms_still, arm.cfg.prob_arm_active = 0.3, 0.7
    arm._resample_command(ids)
