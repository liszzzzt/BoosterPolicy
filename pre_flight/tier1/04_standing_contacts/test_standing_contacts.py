"""04 - Robots standing on the floor with zero policy output.

Checks that foot contact sensing works, the feet carry the robot's weight,
nothing touches itself, every reward term is finite, and the standing-stance
reward is high when the feet are at the default spacing.

Only the first 0.6 s are checked. With zero output the robot is a stiff
inverted pendulum held up by the ankle PD alone: 2 x 142 = 283 Nm/rad of
ankle-pitch stiffness against about m*g*h = 42 * 9.81 * 0.6 = 250 Nm/rad of
gravity. With kp randomized down 10% and a shifted CoM some robots slowly tip
over after 2-3 s. That is expected; balancing is the policy's job.
test_tip_over_info prints how many tip over, without failing.
"""

import torch

from mjlab_t2 import t2_constants as C


def _stand(env, seconds=2.0):
  zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
  terms = {name: [] for name in env.reward_manager.active_terms}
  dones = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for _ in range(int(seconds / env.step_dt)):
    _, _, term, trunc, _ = env.step(zero)
    dones |= term | trunc
    for name in terms:
      terms[name].append(env.reward_manager._step_reward[:, env.reward_manager.active_terms.index(name)].clone())  # raw x weight
  return {k: torch.stack(v) for k, v in terms.items()}, dones


def test_zero_action_standing(fresh):
  env = fresh
  terms, dones = _stand(env, 0.6)
  robot = env.scene["robot"]

  assert not dones.any(), "a robot fell or reset while standing still with zero action"
  h = robot.data.root_link_pos_w[:, 2]
  print(f"  trunk height {h.min():.3f} .. {h.max():.3f} m (model standing height 0.979)")
  assert (h > 0.95).all()

  feet = env.scene["feet_ground_contact"].data
  assert (feet.found > 0).all(), "both feet of every robot should be in contact"
  fz = feet.force[..., 2].sum(-1).abs()  # sign depends on the contact frame convention
  smass = env.sim.model.body_subtreemass
  root = int(robot.indexing.body_ids[0])
  weight = (smass[:, root] if smass.dim() == 2 else smass[root]) * 9.81
  ratio = fz / weight
  print(f"  foot normal force / weight: {ratio.min():.3f} .. {ratio.max():.3f}")
  assert ((ratio > 0.9) & (ratio < 1.1)).all()

  sc = env.scene["self_collision"].data.found
  assert (sc == 0).all(), "self-collision at the default standing pose"

  # mjlab replaces NaN rewards by 0 before storing them, so call each term
  # directly to see its raw value.
  rm = env.reward_manager
  for name, cfg in zip(rm.active_terms, rm._term_cfgs):
    raw = cfg.func(env, **cfg.params)
    assert torch.isfinite(raw).all(), f"reward term {name} is not finite"
  means = {k: round(float(v[-10:].mean()), 4) for k, v in terms.items()}
  print("  reward terms (raw x weight, last 0.2 s):", means)

  stance = terms["standing_stance"][-10:].mean().item() / 0.5
  print(f"  standing stance reward (unweighted) {stance:.3f}")
  assert stance > 0.8


def test_foot_height_and_air_time(fresh):
  env = fresh
  _stand(env, 1.0)
  h = env.scene["foot_height_scan"].data.heights
  air = env.scene["feet_ground_contact"].data.current_air_time
  print(f"  sole height above floor: {h.min():.4f} .. {h.max():.4f} m")
  assert (h.abs() < 0.02).all()
  assert (air == 0).all()


def test_default_spacing_constant():
  from mjlab_t2.velocity.env_cfgs import default_sole_spacing

  w0 = default_sole_spacing()
  print(f"  default sole spacing w0 = {w0:.4f} m")
  assert 0.1 < w0 < 0.4


def test_tip_over_info(fresh):
  """Information only: zero-output robots after 3 s (see module docstring)."""
  env = fresh
  _, dones = _stand(env, 3.0)
  g = env.scene["robot"].data.projected_gravity_b
  tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1)))
  tipped = int(((tilt > 10) | dones).sum())
  print(f"  after 3 s with zero output: {tipped}/{env.num_envs} robots tilted > 10 deg or reset")
