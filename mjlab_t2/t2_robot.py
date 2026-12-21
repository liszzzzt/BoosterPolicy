"""mjlab robot config for the Booster T2 (31 DOF body, rigid Revo2 hands).

Everything numeric comes from t2_constants.py. This file only turns those
numbers into mjlab objects:

  * one BuiltinPositionActuatorCfg per group of joints with the same
    (kp, kd, effort limit), so the PD runs inside MuJoCo at every 5 ms step
  * a 0-2 physics step command delay (0-10 ms) on every actuator
  * the start pose: trunk at standing height, DEFAULT_JOINT_POS
  * the action scale for the 15 policy joints: 0.25 * effort / kp
"""

from __future__ import annotations

from collections import defaultdict

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from mjlab_t2 import t2_constants as C
from mjlab_t2.t2_model import build_t2_spec

# Clearance between the soles and the floor at the start of an episode (m).
SOLE_CLEARANCE = 0.0016


def standing_trunk_height() -> float:
  """Trunk height that puts the lower sole SOLE_CLEARANCE above the floor at
  DEFAULT_JOINT_POS (computed from the model, so it follows pose changes)."""
  import mujoco

  from mjlab_t2.t2_model import build_t2_model

  m = build_t2_model()
  d = mujoco.MjData(m)
  d.qpos[:3] = 0.0  # trunk at the origin, so sole heights are relative to it
  d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  for name, q in C.DEFAULT_JOINT_POS.items():
    d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
  mujoco.mj_kinematics(m, d)
  lowest = min(d.site(C.SOLE_SITES[s]).xpos[2] for s in ("left", "right"))
  return float(SOLE_CLEARANCE - lowest)


STANDING_TRUNK_HEIGHT = standing_trunk_height()

# Command delay, in 5 ms physics steps (spec: 0-10 ms).
DELAY_MIN_STEPS = 0
DELAY_MAX_STEPS = 2  # physics steps of 5 ms: arms and head, 0-10 ms
# Run 5: waist and legs 0-30 ms. The joint probe on the real T2 (21 Dec) showed
# ~25 ms more lag than sim at slow motion, on every waist / leg joint.
DELAY_MAX_STEPS_LEGS = 6

SOFT_LIMIT_FACTOR = 0.9


def _actuator_groups() -> tuple[BuiltinPositionActuatorCfg, ...]:
  """Group joints that share kp, kd and effort limit into one actuator cfg."""
  groups: dict[tuple[float, float, float], list[str]] = defaultdict(list)
  for name in C.JOINT_NAMES:
    kp, kd = C.JOINT_GAINS[name]
    groups[(kp, kd, C.EFFORT_LIMITS[name])].append(name)
  cfgs = []
  for (kp, kd, effort), names in groups.items():
    cfgs.append(
      BuiltinPositionActuatorCfg(
        # Exact names, anchored, so one regex never matches two groups.
        target_names_expr=tuple(f"^{n}$" for n in names),
        stiffness=kp,
        damping=kd,
        effort_limit=effort,
        # armature / frictionloss left as None: keep the Studio XML values.
        delay_min_lag=DELAY_MIN_STEPS,
        delay_max_lag=DELAY_MAX_STEPS_LEGS if set(names) <= set(C.POLICY_JOINTS) else DELAY_MAX_STEPS,
      )
    )
  return tuple(cfgs)


T2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=_actuator_groups(),
  soft_joint_pos_limit_factor=SOFT_LIMIT_FACTOR,
)

T2_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, STANDING_TRUNK_HEIGHT),
  joint_pos={f"^{n}$": q for n, q in C.DEFAULT_JOINT_POS.items()},
  joint_vel={".*": 0.0},
)

# target = q0 + scale * action, for the 15 joints the policy drives.
T2_ACTION_SCALE: dict[str, float] = {
  n: 0.25 * C.EFFORT_LIMITS[n] / C.JOINT_GAINS[n][0] for n in C.POLICY_JOINTS
}


def get_t2_robot_cfg() -> EntityCfg:
  """A fresh T2 EntityCfg (new object each call, so callers can edit it).

  Collisions are already set inside build_t2_spec (feet keep the Studio
  contact settings with priority 1, fingers off, everything else condim 1),
  so no CollisionCfg is applied here.
  """
  return EntityCfg(
    init_state=T2_INIT_STATE,
    collisions=(),
    spec_fn=build_t2_spec,
    articulation=T2_ARTICULATION,
  )
