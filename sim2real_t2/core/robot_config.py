"""T2 numbers the robot-side program needs, with no mjlab or MuJoCo import.

Values are copied from mjlab_t2/t2_constants.py (training) and from
booster_deploy's robots/t2.py (Booster's preparation gains).
tools/check_config.py checks that they still match training.

All 31-joint arrays are in Booster's joint order (JOINT_NAMES), the order of
/low_state's motor_state_serial and of joint_ctrl.
"""

from __future__ import annotations

import numpy as np

HEAD_JOINTS = ["aa_head_yaw_joint", "head_pitch_joint"]
LEFT_ARM_JOINTS = [
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
  "left_elbow_pitch_joint", "left_elbow_yaw_joint",
  "left_wrist_pitch_joint", "left_wrist_yaw_joint", "left_wrist_roll_joint",
]
RIGHT_ARM_JOINTS = [n.replace("left_", "right_") for n in LEFT_ARM_JOINTS]
WAIST_JOINTS = ["waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint"]
LEFT_LEG_JOINTS = [
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
]
RIGHT_LEG_JOINTS = [n.replace("left_", "right_") for n in LEFT_LEG_JOINTS]

JOINT_NAMES = HEAD_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS + WAIST_JOINTS + LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
POLICY_JOINTS = WAIST_JOINTS + LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS  # the 15 policy outputs, in order
ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS

POLICY_IDS = np.array([JOINT_NAMES.index(j) for j in POLICY_JOINTS])
ARM_IDS = np.array([JOINT_NAMES.index(j) for j in ARM_JOINTS])
HEAD_IDS = np.array([JOINT_NAMES.index(j) for j in HEAD_JOINTS])

# Training default pose (bent knees, run 2 onwards).
DEFAULT_POS = np.array([
  0.0, 0.0,
  0.2, -1.3, 0.0, -0.5, 0.0, 0.0, 0.0,
  0.2, 1.3, 0.0, 0.5, 0.0, 0.0, 0.0,
  0.0, 0.0, 0.0,
  -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,
  -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,
])

# Booster's official standing pose (booster_deploy prepare_state.joint_pos).
OFFICIAL_POS = np.array([
  0.0, 0.0,
  0.2, -1.3, 0.0, -0.5, 0.0, 0.0, 0.0,
  0.2, 1.3, 0.0, 0.5, 0.0, 0.0, 0.0,
  0.0, 0.0, 0.0,
  0.0, 0.0, 0.0, 0.23, -0.18, 0.0,
  0.0, 0.0, 0.0, 0.23, -0.18, 0.0,
])

# Training PD gains (kp Nm/rad, kd Nm*s/rad) and torque limits (Nm).
KP = np.array([
  40.0, 40.0,
  67.1133, 54.0854, 54.0854, 54.0854, 20.0, 30.0, 10.0,
  67.1133, 54.0854, 54.0854, 54.0854, 20.0, 30.0, 10.0,
  155.9961, 206.9129, 110.9343,
  110.9343, 110.9343, 110.9343, 110.9343, 141.7042, 52.6468,
  110.9343, 110.9343, 110.9343, 110.9343, 141.7042, 52.6468,
])
KD = np.array([
  2.0, 2.0,
  2.1362, 1.7215, 1.7215, 1.7215, 1.5, 2.0, 0.5,
  2.1362, 1.7215, 1.7215, 1.7215, 1.5, 2.0, 0.5,
  1.7215, 1.7215, 3.5311,
  3.5311, 3.5311, 3.5311, 3.5311, 1.7215, 1.7215,
  3.5311, 3.5311, 3.5311, 3.5311, 1.7215, 1.7215,
])
EFFORT = np.array([
  22.0, 22.0,
  74.0, 60.0, 60.0, 60.0, 22.0, 22.0, 22.0,
  74.0, 60.0, 60.0, 60.0, 22.0, 22.0, 22.0,
  138.0, 144.0, 135.0,
  135.0, 135.0, 135.0, 135.0, 132.0, 72.0,
  135.0, 135.0, 135.0, 135.0, 132.0, 72.0,
])
ACTION_SCALE = 0.25 * EFFORT[POLICY_IDS] / KP[POLICY_IDS]  # policy output -> rad

# Booster's preparation gains (booster_deploy prepare_state): used to hold a
# pose before the policy starts (smooth move to our pose; sim stand-in for
# Booster's standing mode).
PREPARE_KP = np.array([
  40.0, 40.0,
  70.0, 70.0, 70.0, 70.0, 55.0, 70.0, 55.0,
  70.0, 70.0, 70.0, 70.0, 55.0, 70.0, 55.0,
  500.0, 500.0, 400.0,
  500.0, 350.0, 180.0, 500.0, 500.0, 500.0,
  500.0, 350.0, 180.0, 500.0, 500.0, 500.0,
])
PREPARE_KD = np.array([
  0.65, 0.65,
  1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
  1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
  3.0, 3.0, 3.0,
  3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
  3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
])

NUM_JOINTS = 31
NUM_OBS = 128
NUM_ACTIONS = 15
POLICY_DT = 0.02  # s, 50 Hz
