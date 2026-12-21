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
  # Offset is the default pose (run 2: bent knees, hip/ankle pitch -0.15).
  want = torch.tensor([C.DEFAULT_JOINT_POS[n] for n in C.POLICY_JOINTS], device=legs.offset.device)
  assert torch.allclose(legs.offset[0], want, atol=1e-6)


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
  assert (mu >= 0.25 - 1e-6).all() and (mu <= 1.6 + 1e-6).all()  # run 5: from 0.25
  print(f"  foot friction per robot: {mu.min():.2f} .. {mu.max():.2f}")
  kd = -model.actuator_biasprm[:, :, 2]
  assert kd.std(dim=0).max() > 0, "kd should differ between robots"


def test_run2_settings(env_cfg):
  """The run 2 changes agreed on 19 Dec are what the task uses."""
  from mjlab.tasks.registry import load_rl_cfg

  from mjlab_t2.velocity.env_cfgs import RUN_SCALE

  r = env_cfg.rewards
  assert r["air_time"].weight == 1.0 and r["air_time"].params["command_threshold"] == 0.1
  assert r["foot_swing_height"].weight == -1.0
  assert r["upright"].params["asset_cfg"].body_names == (f"^{C.PELVIS_BODY}$",)
  walk = r["pose"].params["std_walking"]
  assert (walk["waist_yaw.*"], walk["waist_roll.*"], walk["waist_pitch.*"]) == (0.3, 0.15, 0.25)
  assert r["pose"].params["std_standing"]["waist_.*"] == 0.15
  assert "waist_std" not in env_cfg.curriculum
  assert RUN_SCALE == pytest.approx(0.3)  # run 2/3 schedules (run 4 overrides them)
  q = env_cfg.scene.entities["robot"].init_state.joint_pos
  assert q["^left_knee_pitch_joint$"] == 0.3 and q["^left_hip_pitch_joint$"] == -0.15
  print(f"  start height {env_cfg.scene.entities['robot'].init_state.pos[2]:.4f} m, schedules x{RUN_SCALE}")


def test_run3_settings(env_cfg):
  """Run 3 (agreed 20 Dec): stand-still penalty and 0-20 ms sensor delay."""
  from mjlab.tasks.registry import load_rl_cfg

  assert env_cfg.rewards["stand_still"].weight == -1.0
  actor = env_cfg.observations["actor"].terms
  for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
    assert (actor[name].delay_min_lag, actor[name].delay_max_lag) == (0, 1), name
  for name in ("actions", "command", "arm_ref"):
    assert actor[name].delay_max_lag == 0, name
  assert env_cfg.observations["actor"].history_length is None  # no history


def test_run5_settings():
  """Run 5 (agreed 21 Dec): run 3's recipe from scratch plus the sim-to-real
  changes from the first hardware day and a slightly wider arm range. Read from
  the training config (the Tier 1 fixture turns the starts and IMU tilt off)."""
  from mjlab.tasks.registry import load_rl_cfg

  from mjlab_t2 import t2_constants as C
  from mjlab_t2.velocity import env_cfgs
  from mjlab_t2.velocity.env_cfgs import sched, t2_flat_env_cfg

  cfg = t2_flat_env_cfg()
  rl = load_rl_cfg("Mjlab-T2-Velocity-Flat")
  assert rl.run_name == "run5" and rl.max_iterations == 3000 and rl.algorithm.entropy_coef == 0.01
  assert cfg.scene.num_envs == 4096, "training must run 4096 robots (mjlab's default is 1)"
  assert env_cfgs.RUN_SCALE == pytest.approx(0.3)
  ev = cfg.events
  reset = ev["reset_robot_joints"].params
  assert reset["prob_official"] == 0.5 and reset["official_jitter"] == 0.05 and reset["offset_range"] == (-0.1, 0.1)
  assert reset["official_pose"]["left_knee_pitch_joint"] == 0.19
  assert reset["official_pose"]["right_ankle_pitch_joint"] == -0.15
  assert ev["base_com"].params["ranges"] == {0: (-0.05, 0.05), 1: (-0.04, 0.04), 2: (-0.03, 0.03)}
  assert ev["trunk_mass"].params["ranges"] == (0.0, 2.0) and ev["trunk_mass"].params["operation"] == "add"
  assert cfg.observations["actor"].terms["projected_gravity"].params == {"max_angle_deg": 2.0}
  assert ev["imu_bias"].params["max_angle_deg"] == 2.0
  assert ev["encoder_bias"].params["bias_range"] == (-0.02, 0.02)
  assert ev["joint_friction"].params["ranges"] == (0.0, 0.3)  # arms and head
  expect = {"waist_pr": ((0.0, 5.0), (0.0, 1.0)), "waist_yaw": ((0.0, 1.5), (0.0, 1.0)),
            "hips_knees": ((0.0, 1.5), (0.0, 3.0)), "ankle_pitch": ((0.0, 3.0), (0.0, 8.0)),
            "ankle_roll": ((0.0, 3.0), (0.0, 4.0))}
  covered = []
  for name, (fric, damp) in expect.items():
    assert ev[f"joint_friction_{name}"].params["ranges"] == fric, name
    assert ev[f"joint_damping_{name}"].params["ranges"] == damp, name
    covered += list(ev[f"joint_friction_{name}"].params["asset_cfg"].joint_names)
  assert sorted(covered) == sorted(f"^{j}$" for j in C.POLICY_JOINTS)  # every policy joint once
  # Motor delay: waist and legs 0-6 physics steps (0-30 ms), arms and head 0-2.
  for act in cfg.scene.entities["robot"].articulation.actuators:
    names = [n.strip("^$") for n in act.target_names_expr]
    legs = set(names) <= set(C.POLICY_JOINTS)
    assert act.delay_max_lag == (6 if legs else 2), names
  assert ev["foot_friction"].params["ranges"] == (0.25, 1.6)
  arm = cfg.commands["arm_ref"]
  assert arm.target_ranges == C.RUN5_ARM_RANGES and not arm.pose_library and arm.prob_mirrored == 0.0
  assert arm.alpha_schedule[-1] == (sched(8000), 1.0)
  # Run 3's curricula are back (not run 4's "everything from the start").
  assert ev["payload_reset"].params["max_mass_schedule"][-1] == (sched(7500), 2.0)
  assert len(cfg.curriculum["command_vel"].params["velocity_stages"]) == 2


def test_push_strength():
  """Pushes are set in the training config (the Tier 1 fixture removes them)."""
  from mjlab_t2.velocity.env_cfgs import t2_flat_env_cfg

  v = t2_flat_env_cfg().events["push_robot"].params["velocity_range"]
  assert v == {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "roll": (-0.4, 0.4), "pitch": (-0.4, 0.4), "yaw": (-0.5, 0.5)}
