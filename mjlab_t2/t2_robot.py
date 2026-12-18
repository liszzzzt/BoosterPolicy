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

# Trunk height when both soles touch the floor at the default pose
# (measured in Tier 0: soles at 0.0016 m with the trunk at 0.979 m).
STANDING_TRUNK_HEIGHT = 0.979

# Command delay, in 5 ms physics steps (spec: 0-10 ms).
DELAY_MIN_STEPS = 0
DELAY_MAX_STEPS = 2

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
        delay_max_lag=DELAY_MAX_STEPS,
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
