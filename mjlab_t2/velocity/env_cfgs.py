"""Booster T2 velocity task (flat floor), built on mjlab's velocity factory.

Start from make_velocity_env_cfg() (the same base the Unitree G1 task uses) and
change what the first-run spec says to change. Section names below follow the
spec doc ("First PPO run").
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_t2 import t2_constants as C
from mjlab_t2.t2_robot import T2_ACTION_SCALE, get_t2_robot_cfg

from . import mdp as t2_mdp
from .sim_cfg import T2SimulationCfg

STEPS_PER_ITERATION = 24  # PPO rollout length; iteration -> env step conversion

# Run length and curriculum timing. Every schedule below is written for a
# 10,000-iteration run (run 1) and multiplied by RUN_SCALE, so changing the run
# length is one number. Run 2 and 3: 3,000 iterations -> 0.3 (agreed 19 Dec).
RUN_SCALE = 3000 / 10_000
# Run 5 (21 Dec): run 3's recipe trained from scratch (3,000 iterations, the
# schedules above), with the sim-to-real changes from the first hardware day
# and a slightly wider arm range (section "run 5" at the end). Runs 4 / 4b
# (fine-tunes of run 3) did not learn: the adaptive learning rate stayed at
# its floor while the action noise grew.
RUN_ITERATIONS = 3000
RUN_NAME = "run5"
# Robots trained in parallel. mjlab's default is 1; run 3 got 4096 from the
# command line (--env.scene.num-envs 4096). Runs 4, 4b and the first run 5 were
# started without it and trained a single robot, so they could not learn.
# Now the training default; play mode keeps mjlab's own choice.
NUM_ENVS = 4096
# When resuming a run (train --agent.resume True), load the policy without its
# optimizer state, see runner.py. Not used by a run from scratch.
FRESH_OPTIMIZER_ON_RESUME = True


def sched(iteration: float) -> float:
  """A run-1 iteration number, scaled to this run's length."""
  return iteration * RUN_SCALE


def it(iteration: float) -> int:
  """Training iteration -> env.common_step_counter value."""
  return int(iteration * STEPS_PER_ITERATION)


def _exact(names) -> tuple[str, ...]:
  return tuple(f"^{n}$" for n in names)


@lru_cache(maxsize=1)
def default_sole_spacing() -> float:
  """|y| distance between the two sole sites at the default pose (m)."""
  import mujoco

  from mjlab_t2.t2_model import build_t2_model

  m = build_t2_model()
  d = mujoco.MjData(m)
  for name, q in C.DEFAULT_JOINT_POS.items():
    d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
  mujoco.mj_kinematics(m, d)
  return float(abs(d.site(C.SOLE_SITES["left"]).xpos[1] - d.site(C.SOLE_SITES["right"]).xpos[1]))


# Posture stds for the 15 policy joints (spec "Rewards" table).
# Waist stds widened in run 2 so the torso can lean against arm motion
# (run 1: 0.05 standing, walking yaw/roll/pitch 0.2/0.08/0.1, doubled later).
POSTURE_STD_STANDING = {r".*hip.*|.*knee.*|.*ankle.*": 0.05, r"waist_.*": 0.15}
POSTURE_STD_WALKING = {
  r".*hip_pitch.*": 0.3,
  r".*hip_roll.*": 0.15,
  r".*hip_yaw.*": 0.15,
  r".*knee.*": 0.35,
  r".*ankle_pitch.*": 0.25,
  r".*ankle_roll.*": 0.1,
  r"waist_yaw.*": 0.3,
  r"waist_roll.*": 0.15,
  r"waist_pitch.*": 0.25,
}


def t2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()

  # ---------------------------------------------------------------- scene / sim
  cfg.scene.entities = {"robot": get_t2_robot_cfg()}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.sim = T2SimulationCfg.from_base(cfg.sim)  # silences solver-iteration prints
  cfg.sim.nconmax = None
  cfg.sim.njmax = 600  # Studio feet use condim 6 (more rows per contact than G1)
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.viewer.body_name = C.ROOT_BODY

  # ---------------------------------------------------------------- sensors
  sensors = [s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"]
  for s in sensors:
    if s.name == "foot_height_scan":
      assert isinstance(s, TerrainHeightSensorCfg)
      s.frame = tuple(
        ObjRef(type="site", name=C.SOLE_SITES[side], entity="robot") for side in ("left", "right")
      )
      s.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)
  feet_ground = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=rf"^({C.FOOT_BODIES['left']}|{C.FOOT_BODIES['right']})$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=C.ROOT_BODY, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=C.ROOT_BODY, entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  # One primary per arm, for the arm reference self-collision guard.
  arm_self_contact = ContactSensorCfg(
    name="arm_self_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_shoulder_pitch_link|right_shoulder_pitch_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="subtree", pattern=C.ROOT_BODY, entity="robot"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )
  cfg.scene.sensors = tuple(sensors) + (feet_ground, self_collision, arm_self_contact)

  # ---------------------------------------------------------------- actions
  legs = cfg.actions["joint_pos"]
  assert isinstance(legs, JointPositionActionCfg)
  legs.actuator_names = _exact(C.POLICY_JOINTS)
  legs.preserve_order = True
  legs.scale = {f"^{n}$": s for n, s in T2_ACTION_SCALE.items()}
  cfg.actions["upper_body"] = t2_mdp.ArmFollowActionCfg(command_name="arm_ref")

  # ---------------------------------------------------------------- commands
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.heading_command = False
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.rel_standing_envs = 0.25
  twist.resampling_time_range = (3.0, 8.0)
  twist.ranges.lin_vel_x = (-0.4, 0.6)  # start ranges, widened by curriculum
  twist.ranges.lin_vel_y = (-0.3, 0.3)
  twist.ranges.ang_vel_z = (-0.5, 0.5)
  twist.ranges.heading = None
  twist.viz.z_offset = 1.3
  cfg.commands["arm_ref"] = t2_mdp.ArmReferenceCommandCfg(
    steps_per_iteration=STEPS_PER_ITERATION,
    # Run 1 timing: still until 2,000, 0.3 by 4,000, 0.6 by 8,000; scaled.
    alpha_schedule=((0.0, 0.0), (sched(2000), 0.0), (sched(4000), 0.3), (sched(8000), 0.6)),
  )

  # ---------------------------------------------------------------- observations
  actor = cfg.observations["actor"].terms
  del actor["base_lin_vel"]  # not available on the real robot without drift
  del actor["height_scan"]
  actor["base_ang_vel"].params["sensor_name"] = "robot/angular-velocity"  # Studio IMU gyro
  # Run 3: random 0-20 ms sensor delay (0-1 policy step, resampled per robot)
  # on the proprioceptive inputs, like a real robot's sensor and bus latency.
  for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
    actor[name].delay_min_lag = 0
    actor[name].delay_max_lag = 1
  for group in ("actor", "critic"):
    for name in ("joint_pos", "joint_vel"):
      # All 31 body joints (arms included), in Booster order.
      cfg.observations[group].terms[name].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=_exact(C.JOINT_NAMES), preserve_order=True
      )
  actor["arm_ref"] = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "arm_ref"})

  critic = cfg.observations["critic"].terms
  del critic["height_scan"]
  # Critic sees truth, ordered as in the spec table.
  new_critic = {
    "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "trunk_height": ObservationTermCfg(func=t2_mdp.trunk_height),
    "joint_pos": critic["joint_pos"],
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, params=dict(critic["joint_vel"].params)
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "command": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "twist"}),
    "arm_ref": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "arm_ref"}),
    "foot_contact": critic["foot_contact"],
    "foot_contact_forces": critic["foot_contact_forces"],
    "foot_air_time": critic["foot_air_time"],
    "foot_height": critic["foot_height"],
    "payload_mass": ObservationTermCfg(func=t2_mdp.payload_masses),
  }
  cfg.observations["critic"].terms = new_critic

  # ---------------------------------------------------------------- events
  ev = cfg.events
  ev["reset_base"].params["pose_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (0.01, 0.03),
    "yaw": (-math.pi, math.pi),
  }
  ev["push_robot"].interval_range_s = (4.0, 8.0)
  # Run 2: slightly stronger than run 1 (+-0.4 m/s, 0.3 rad/s, 0.4 rad/s).
  ev["push_robot"].params["velocity_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "roll": (-0.4, 0.4),
    "pitch": (-0.4, 0.4),
    "yaw": (-0.5, 0.5),
  }
  ev["foot_friction"].params["asset_cfg"].geom_names = _exact(C.FOOT_GEOMS.values())
  ev["foot_friction"].params["ranges"] = (0.3, 1.6)
  ev["base_com"].params["asset_cfg"].body_names = (f"^{C.ROOT_BODY}$",)
  # Link mass x0.9-1.1 (mass and inertia together; massless payloads skipped).
  ev["link_mass"] = EventTermCfg(
    mode="startup",
    func=dr.pseudo_inertia,
    params={
      "alpha_range": (0.5 * math.log(0.9), 0.5 * math.log(1.1)),
      "asset_cfg": SceneEntityCfg("robot", body_names=(r"^(?!.*_payload$).*",)),
    },
  )
  ev["pd_gains"] = EventTermCfg(
    mode="startup",
    func=dr.pd_gains,
    params={"kp_range": (0.9, 1.1), "kd_range": (0.9, 1.1), "operation": "scale"},
  )
  ev["kd_absolute"] = EventTermCfg(
    mode="startup", func=t2_mdp.kd_absolute, params={"kd_ranges": dict(C.KD_RANDOM_RANGE)}
  )
  ev["effort_limits"] = EventTermCfg(
    mode="startup",
    func=dr.effort_limits,
    params={"effort_limit_range": (0.9, 1.0), "operation": "scale"},
  )
  ev["armature"] = EventTermCfg(
    mode="startup",
    func=dr.joint_armature,
    params={
      "ranges": (0.9, 1.1),
      "operation": "scale",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_exact(C.JOINT_NAMES)),
    },
  )
  ev["joint_friction"] = EventTermCfg(
    mode="startup",
    func=dr.joint_friction,
    params={
      "ranges": (0.0, 0.3),
      "operation": "abs",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_exact(C.JOINT_NAMES)),
    },
  )
  payload_params = {
    # Run 1 timing: up to 1 kg from 5,000, up to 2 kg from 7,500; scaled.
    "max_mass_schedule": (
      (0.0, 0.0), (sched(5000), 0.0), (sched(5000), 1.0), (sched(7500), 1.0), (sched(7500), 2.0)
    ),
    "steps_per_iteration": STEPS_PER_ITERATION,
  }
  ev["payload_reset"] = EventTermCfg(mode="reset", func=t2_mdp.payload_mass, params=payload_params)
  ev["payload_change"] = EventTermCfg(
    mode="interval", interval_range_s=(3.0, 10.0), func=t2_mdp.payload_mass, params=payload_params
  )

  # ---------------------------------------------------------------- rewards
  rw = cfg.rewards
  policy_joints = SceneEntityCfg("robot", joint_names=_exact(C.POLICY_JOINTS), preserve_order=True)
  rw["pose"].params["asset_cfg"] = policy_joints
  rw["pose"].params["std_standing"] = POSTURE_STD_STANDING
  rw["pose"].params["std_walking"] = POSTURE_STD_WALKING
  rw["pose"].params["std_running"] = dict(POSTURE_STD_WALKING)  # 1.5 m/s never reached
  # Run 2: upright on the pelvis (lowest waist link, where the legs attach), so
  # the upper torso may lean at the waist. Run 1 used the torso ("trunk").
  rw["upright"].params["asset_cfg"].body_names = (f"^{C.PELVIS_BODY}$",)
  rw["body_ang_vel"].params["asset_cfg"].body_names = (f"^{C.ROOT_BODY}$",)
  rw["body_ang_vel"].weight = -0.05
  rw["angular_momentum"].weight = -0.02
  # Run 2: reward for lifting feet (run 1: off, and the robots shuffled).
  rw["air_time"].weight = 1.0
  rw["air_time"].params["command_threshold"] = 0.1
  rw["foot_swing_height"].weight = -1.0  # run 1: -0.25 (steps peaked at 6 mm)
  for name in ("foot_clearance", "foot_slip"):
    rw[name].params["asset_cfg"].site_names = _exact(C.SOLE_SITES.values())
  rw["dof_pos_limits"] = RewardTermCfg(func=t2_mdp.joint_pos_limits_t2, weight=-1.0)
  rw["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": "self_collision", "force_threshold": 10.0},
  )
  # Run 3: discourage stepping in place after a stop.
  rw["stand_still"] = RewardTermCfg(
    func=t2_mdp.stand_still_feet, weight=-1.0, params={"command_name": "twist"}
  )
  rw["standing_stance"] = RewardTermCfg(
    func=t2_mdp.standing_stance,
    weight=0.5,
    params={"command_name": "twist", "default_spacing": default_sole_spacing()},
  )

  # ---------------------------------------------------------------- terminations
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(70.0)
  cfg.terminations["trunk_low"] = TerminationTermCfg(
    func=envs_mdp.root_height_below_minimum, params={"minimum_height": 0.55}
  )
  cfg.terminations["nan"] = TerminationTermCfg(func=envs_mdp.nan_detection)

  # ---------------------------------------------------------------- curriculum
  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": 0, "lin_vel_x": (-0.4, 0.6), "lin_vel_y": (-0.3, 0.3), "ang_vel_z": (-0.5, 0.5)},
    {"step": it(sched(2000)), "lin_vel_x": (-0.6, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-0.8, 0.8)},
  ]

  # ---------------------------------------------------------------- metrics
  cfg.metrics["solver_at_limit"] = MetricsTermCfg(func=t2_mdp.solver_at_limit, per_substep=True)
  cfg.metrics.update(t2_mdp.diagnostic_metric_cfgs())  # run 2 diagnostics (logging only)

  # ---------------------------------------------------------------- run 5
  # Sim-to-real changes from the first hardware day (21 Dec, run 3 on the T2).
  # 1. Half of the episodes start from Booster's standing pose as measured on
  #    the robot (+-0.05 rad), for the direct takeover; the rest from the
  #    default pose with +-0.1 rad on the 15 policy joints.
  ev["reset_robot_joints"] = EventTermCfg(
    mode="reset",
    func=t2_mdp.reset_joints_t2,
    params={
      "official_pose": dict(C.REAL_STAND_POSE),
      "official_jitter": 0.05,
      "prob_official": 0.5,
      "offset_joint_names": tuple(C.POLICY_JOINTS),
      "offset_range": (-0.1, 0.1),
    },
  )
  # 2. Trunk centre of mass +-5 cm forward/back, +-4 cm sideways, +-3 cm up/down
  #    (was +-2.5 / 2.5 / 3): the real robot leaned ~4 deg more than sim.
  ev["base_com"].params["ranges"] = {0: (-0.05, 0.05), 1: (-0.04, 0.04), 2: (-0.03, 0.03)}
  # 3. Extra trunk mass 0-2 kg (point mass at the trunk's centre of mass; the
  #    real robot's weight is not known exactly).
  ev["trunk_mass"] = EventTermCfg(
    mode="startup",
    func=dr.body_mass,
    params={
      "ranges": (0.0, 2.0),
      "operation": "add",
      "asset_cfg": SceneEntityCfg("robot", body_names=(f"^{C.ROOT_BODY}$",)),
    },
  )
  # 4. IMU tilt: the policy sees gravity through a fixed random tilt of up to
  #    +-2 deg in roll and pitch, new at each episode start.
  imu_deg = 2.0
  actor["projected_gravity"].func = t2_mdp.projected_gravity_imu_bias
  actor["projected_gravity"].params = {"max_angle_deg": imu_deg}
  ev["imu_bias"] = EventTermCfg(mode="reset", func=t2_mdp.resample_imu_bias, params={"max_angle_deg": imu_deg})
  # 5. Joint offsets +-0.02 rad (was +-0.015). The joint probe found left and
  #    right legs alike (offsets <= 0.009 rad): the gait's left / right
  #    difference is not the joints; the sideways CoM range (2.) covers it.
  ev["encoder_bias"].params["bias_range"] = (-0.02, 0.02)
  # 6. Joint friction and extra damping per joint group, from fitting the sim
  #    joint probe to the real one (21 Dec, coarse grid, about +-50%): the
  #    parallel-driven waist pitch / roll and ankles differ most from the
  #    model. Arms and head keep 0-0.3 Nm friction. (The motor delay for waist
  #    and legs is 0-30 ms, t2_robot.DELAY_MAX_STEPS_LEGS.)
  ev["joint_friction"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=_exact(C.HEAD_JOINTS + C.LEFT_ARM_JOINTS + C.RIGHT_ARM_JOINTS)
  )
  waist_pr = ["waist_pitch_joint", "waist_roll_joint"]
  ankle_p = ["left_ankle_pitch_joint", "right_ankle_pitch_joint"]
  ankle_r = ["left_ankle_roll_joint", "right_ankle_roll_joint"]
  hips_knees = [j for j in C.POLICY_JOINTS if ("hip" in j or "knee" in j)]
  groups = {  # name: (joints, friction Nm, extra damping Nm*s/rad)
    "waist_pr": (waist_pr, (0.0, 5.0), (0.0, 1.0)),
    "waist_yaw": (["waist_yaw_joint"], (0.0, 1.5), (0.0, 1.0)),
    "hips_knees": (hips_knees, (0.0, 1.5), (0.0, 3.0)),
    "ankle_pitch": (ankle_p, (0.0, 3.0), (0.0, 8.0)),
    "ankle_roll": (ankle_r, (0.0, 3.0), (0.0, 4.0)),
  }
  for name, (joints, fric, damp) in groups.items():
    sel = SceneEntityCfg("robot", joint_names=_exact(joints))
    ev[f"joint_friction_{name}"] = EventTermCfg(
      mode="startup", func=dr.joint_friction, params={"ranges": fric, "operation": "abs", "asset_cfg": sel}
    )
    ev[f"joint_damping_{name}"] = EventTermCfg(
      mode="startup", func=dr.joint_damping, params={"ranges": damp, "operation": "add", "asset_cfg": sel}
    )
  # 7. Foot friction from 0.25 (was 0.3).
  ev["foot_friction"].params["ranges"] = (0.25, 1.6)
  # 8. Arms: random targets in a per-joint range, slightly wider than run 3
  #    (t2_constants.RUN5_ARM_RANGES, no overhead), reached at the end of the
  #    arm curriculum (same timing as run 3: alpha 0 -> 0.5 -> 1.0).
  arm_cfg = cfg.commands["arm_ref"]
  assert isinstance(arm_cfg, t2_mdp.ArmReferenceCommandCfg)
  arm_cfg.target_ranges = C.RUN5_ARM_RANGES
  arm_cfg.alpha_schedule = ((0.0, 0.0), (sched(2000), 0.0), (sched(4000), 0.5), (sched(8000), 1.0))

  cfg.scene.num_envs = NUM_ENVS

  # ---------------------------------------------------------------- play
  if play:
    cfg.scene.num_envs = 1  # as before; mjlab's play command sets its own count
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    twist.ranges.lin_vel_x = (-0.6, 1.0)
    twist.ranges.lin_vel_y = (-0.5, 0.5)
    twist.ranges.ang_vel_z = (-0.8, 0.8)
    arm = cfg.commands["arm_ref"]
    assert isinstance(arm, t2_mdp.ArmReferenceCommandCfg)
    # Arm amplitude in play mode. mjlab's play command can't change task
    # settings, so it is read from an environment variable:
    #   T2_PLAY_ARM_ALPHA=0 play Mjlab-T2-Velocity-Flat   (arms still)
    # Run 5: alpha 1 = the full RUN5_ARM_RANGES.
    arm.alpha_override = float(os.environ.get("T2_PLAY_ARM_ALPHA", "1.0"))
  return cfg
