"""01 - The T2 task builds with the sizes and settings the spec asks for."""

import pytest
import torch

from mjlab_t2 import t2_constants as C
from mjlab_t2.t2_robot import T2_ACTION_SCALE

ACTOR_TERMS = [  # spec "Actor inputs (128)", in order
  ("base_ang_vel", 3), ("projected_gravity", 3), ("joint_pos", 31), ("joint_vel", 31),
  ("actions", 15), ("command", 3), ("arm_ref", 42),
]
CRITIC_TERMS = [  # spec "Critic inputs (146)", in order
  ("base_lin_vel", 3), ("base_ang_vel", 3), ("projected_gravity", 3), ("trunk_height", 1),
  ("joint_pos", 31), ("joint_vel", 31), ("actions", 15), ("command", 3), ("arm_ref", 42),
  ("foot_contact", 2), ("foot_contact_forces", 6), ("foot_air_time", 2), ("foot_height", 2),
  ("payload_mass", 2),
]


def test_task_registered():
  from mjlab.tasks.registry import list_tasks

  assert "Mjlab-T2-Velocity-Flat" in list_tasks()


def _terms(env, group):
  om = env.observation_manager
  return list(zip(om.active_terms[group], [s[0] for s in om.group_obs_term_dim[group]]))


def test_actor_inputs(env):
  assert _terms(env, "actor") == ACTOR_TERMS
  assert env.observation_manager.group_obs_dim["actor"] == (128,)


def test_critic_inputs(env):
  assert _terms(env, "critic") == CRITIC_TERMS
  assert env.observation_manager.group_obs_dim["critic"] == (146,)


def test_actions(env):
  am = env.action_manager
  assert am.total_action_dim == 15
  legs = am.get_term("joint_pos")
  robot = env.scene["robot"]
  names = [robot.joint_names[i] for i in legs.target_ids.tolist()]
  assert names == C.POLICY_JOINTS, "policy output order must be waist, left leg, right leg"
  scale = legs.scale[0].tolist()
  for n, s in zip(names, scale):
    assert s == pytest.approx(T2_ACTION_SCALE[n], rel=1e-6)
    print(f"  {n:26s} scale {s:.3f} rad")
  # Offset is the default pose (all zero for waist and legs).
  assert torch.allclose(legs.offset, torch.zeros_like(legs.offset))


def test_actuator_gains_and_limits(env):
  """Nominal (pre-randomization) PD gains and torque limits match t2_constants."""
  robot = env.scene["robot"]
  gain = env.sim.get_default_field("actuator_gainprm")
  bias = env.sim.get_default_field("actuator_biasprm")
  frc = env.sim.get_default_field("actuator_forcerange")
  m = env.sim.mj_model
  checked = 0
  for i in range(m.nu):
    joint = m.joint(m.actuator_trnid[i, 0]).name.split("/")[-1]
    kp, kd = C.JOINT_GAINS[joint]
    assert float(gain[i, 0]) == pytest.approx(kp, rel=1e-5), joint
    assert float(-bias[i, 1]) == pytest.approx(kp, rel=1e-5), joint
    assert float(-bias[i, 2]) == pytest.approx(kd, rel=1e-5), joint
    assert float(frc[i, 1]) == pytest.approx(C.EFFORT_LIMITS[joint], rel=1e-5), joint
    checked += 1
  assert checked == 31


def test_timing(env):
  assert env.physics_dt == pytest.approx(0.005)
  assert env.step_dt == pytest.approx(0.02)
  assert env.max_episode_length_s == pytest.approx(20.0)


def test_randomization_applied(env):
  """Startup randomization really changed per-robot values (spot checks)."""
  model = env.sim.model
  fr = model.geom_friction
  assert fr.dim() == 3, "foot friction should be per robot"
  robot = env.scene["robot"]
  local, _ = robot.find_geoms([f"^{C.FOOT_GEOMS['left']}$"])
  g = int(robot.indexing.geom_ids[local[0]])
  mu = fr[:, g, 0]
  assert (mu >= 0.3 - 1e-6).all() and (mu <= 1.6 + 1e-6).all()
  print(f"  foot friction per robot: {mu.min():.2f} .. {mu.max():.2f}")
  kd = -model.actuator_biasprm[:, :, 2]
  assert kd.std(dim=0).max() > 0, "kd should differ between robots"
