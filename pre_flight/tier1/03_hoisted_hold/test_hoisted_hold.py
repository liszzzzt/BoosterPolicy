"""03 - Hoisted robot: legs hold the default pose, arms hold a forward reach.

Earlier hand calculation with Booster's walk gains: shoulder sag ~9 deg at a
forward reach, ~16 deg holding 2 kg. Randomized kp (x0.9-1.1) and link mass
move this a little, so the limits below have margin.
"""

import math

import mujoco_warp
import torch

from mjlab_t2 import t2_constants as C

REACH = {  # both hands straight out in front at shoulder height
  "left_shoulder_pitch_joint": -1.3, "left_shoulder_roll_joint": -1.3, "left_elbow_pitch_joint": 0.0,
  "left_elbow_yaw_joint": -0.5, "left_wrist_pitch_joint": 0.0, "left_wrist_yaw_joint": 0.0,
  "left_wrist_roll_joint": 0.0,
  "right_shoulder_pitch_joint": -1.3, "right_shoulder_roll_joint": 1.3, "right_elbow_pitch_joint": 0.0,
  "right_elbow_yaw_joint": 0.5, "right_wrist_pitch_joint": 0.0, "right_wrist_yaw_joint": 0.0,
  "right_wrist_roll_joint": 0.0,
}


def _hold_reach(hoist, seconds=2.0):
  env = hoist.env
  arm = env.command_manager.get_term("arm_ref")
  q = torch.tensor([REACH[n] for n in C.ARM_JOINTS], device=env.device).expand(env.num_envs, -1)
  arm.hold_pose(torch.arange(env.num_envs, device=env.device), q.clone())
  hoist.step(int(seconds / env.step_dt))
  robot = env.scene["robot"]
  sag = (robot.data.joint_pos[:, arm.arm_joint_ids] - arm.reference_now()).abs()
  return sag  # (n, 14) rad


def _set_payload(env, kg):
  robot = env.scene["robot"]
  local, _ = robot.find_bodies(list(C.PAYLOAD_BODIES.values()), preserve_order=True)
  ids = robot.indexing.body_ids[torch.tensor(local, device=env.device)]
  env.sim.model.body_mass[:, ids] = kg
  env.sim.model.body_ipos[:, ids] = 0.0
  env.sim.recompute_constants(mujoco_warp.SetConstGroup.ALL)


def test_legs_hold_default(hoist):
  env = hoist.env
  hoist.step(int(2.0 / env.step_dt))
  robot = env.scene["robot"]
  legs = env.action_manager.get_term("joint_pos").target_ids
  err = (robot.data.joint_pos[:, legs] - robot.data.default_joint_pos[:, legs]).abs()
  print(f"  hoisted leg/waist error: max {math.degrees(err.max()):.2f} deg")
  assert err.max() < math.radians(3.0)
  drift = (robot.data.root_link_pos_w - hoist.p0).norm(dim=-1).max()
  assert drift < 0.02, f"hoist did not hold the trunk ({drift:.3f} m)"


def test_forward_reach_sag(hoist):
  env = hoist.env
  names = C.ARM_JOINTS
  sp = [names.index("left_shoulder_pitch_joint"), names.index("right_shoulder_pitch_joint")]
  try:
    _set_payload(env, 0.0)
    sag0 = _hold_reach(hoist)[:, sp]
    _set_payload(env, 2.0)
    sag2 = _hold_reach(hoist)[:, sp]
  finally:
    _set_payload(env, 0.0)
  d0, d2 = sag0.rad2deg(), sag2.rad2deg()
  print(f"  shoulder pitch sag, empty hands: mean {d0.mean():.1f} deg (max {d0.max():.1f})")
  print(f"  shoulder pitch sag, 2 kg each:   mean {d2.mean():.1f} deg (max {d2.max():.1f})")
  assert d0.mean() < 13.0
  assert d2.mean() < 22.0
  assert (d2 > d0).all(), "a 2 kg payload must make the arm sag more"
