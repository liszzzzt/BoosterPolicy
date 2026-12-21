"""Single source of truth for Booster T2 numbers used in training and tests.

Sources (see the first-run spec for the reasoning behind each choice):
  - Model: Booster Studio built-in T2 (revision 2026.08.2), copied from the
    kitchen project's robot_t2.basset into assets/t2_studio/.
  - Joint order and default pose: booster_deploy/robots/t2.py (official).
  - Leg, waist, shoulder and elbow gains: booster_deploy T2 walking config.
  - Wrist and head gains: kitchen project, moveit2_control.py.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "t2_studio"
STUDIO_XML = ASSET_DIR / "T2_v1p2_31dof_revo2.xml"
STUDIO_SOURCE_REVISION = "2026.08.2"
STUDIO_SOURCE_SHA256 = "2e787e572f99720cb571e0dad0a7bbe9c75fd510dab163937052c64a6acf7352"

# Total mass of the Studio model (all bodies, hands included).
EXPECTED_TOTAL_MASS_KG = 42.358

ROOT_BODY = "trunk"  # upper torso: arms, head and IMU attach here; legs hang below via the waist
PELVIS_BODY = "waist_yaw_link"  # lowest waist link; both hips attach to it
IMU_SITE = "imu"

# ---------------------------------------------------------------------------
# Joints, in Booster's official order (booster_deploy/robots/t2.py)
# ---------------------------------------------------------------------------

HEAD_JOINTS = ["aa_head_yaw_joint", "head_pitch_joint"]
LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "left_wrist_roll_joint",
]
RIGHT_ARM_JOINTS = [name.replace("left_", "right_") for name in LEFT_ARM_JOINTS]
WAIST_JOINTS = ["waist_pitch_joint", "waist_roll_joint", "waist_yaw_joint"]
LEFT_LEG_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
]
RIGHT_LEG_JOINTS = [name.replace("left_", "right_") for name in LEFT_LEG_JOINTS]

JOINT_NAMES = (
    HEAD_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
    + WAIST_JOINTS + LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS
)  # 31 body joints

POLICY_JOINTS = WAIST_JOINTS + LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS  # 15, actor output
ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS  # 14, follow the arm reference

# Default pose. Head and arms: Booster's T2 walking config (arms down).
# Legs (run 2, agreed 19 Dec): slight knee bend, hip and ankle pitch -0.15 to
# keep the feet flat (checked on the model: foot pitch 0.3 deg, trunk height
# unchanged). Run 1 used Booster's straight legs (all 0, knee on its hard stop)
# and learned a straight-legged shuffle.
# Leg order: hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll.
DEFAULT_JOINT_POS = dict(zip(JOINT_NAMES, [
    0.0, 0.0,
    0.2, -1.3, 0.0, -0.5, 0.0, 0.0, 0.0,
    0.2, 1.3, 0.0, 0.5, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0,
    -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,
    -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,
]))

# Booster's official standing pose (booster_deploy robots/t2.py, prepare
# state). Only the legs differ from DEFAULT_JOINT_POS. Run 4 starts half of the
# episodes here, so the policy can take over from Booster's own controller.
OFFICIAL_STAND_POSE = {
    f"{side}_{joint}": q
    for side in ("left", "right")
    for joint, q in (("hip_pitch_joint", 0.0), ("knee_pitch_joint", 0.23), ("ankle_pitch_joint", -0.18))
}

# Booster's standing pose as measured on the real T2 (21 Dec, /low_state in
# Booster's walking mode): knee 0.18-0.19, ankle pitch -0.15, hip pitch ~0.
# Run 5 starts half of the episodes here (+-0.05 rad), for the direct takeover.
REAL_STAND_POSE = {
  f"{side}_{joint}": q
  for side in ("left", "right")
  for joint, q in (("hip_pitch_joint", 0.0), ("knee_pitch_joint", 0.19), ("ankle_pitch_joint", -0.15))
}

# Run 5 random arm targets: per-joint range (left arm, absolute rad, right arm
# mirrored) reached at the end of the arm curriculum. Run 3's range was
# default +- 0.6 * min(half range, 1.5): shoulder pitch -0.70..1.10, shoulder
# roll -1.37..-0.40, elbow pitch +-0.90, elbow yaw -1.13..-0.11, wrist pitch
# +-0.90, wrist yaw +-0.43, wrist roll +-0.69. Run 5 is slightly wider, most of
# all forward (shoulder pitch to -1.2, about shoulder height) and in the elbow
# bend; no overhead reach (run 4 / 4b, unstable). All inside the soft limits.
RUN5_ARM_RANGES = (
  (-1.20, 1.20),   # shoulder pitch (negative = forward)
  (-1.37, -0.20),  # shoulder roll (towards 0 = arm out sideways)
  (-1.10, 1.10),   # elbow pitch
  (-1.60, -0.11),  # elbow yaw (the elbow bend)
  (-1.10, 1.10),   # wrist pitch
  (-0.50, 0.50),   # wrist yaw
  (-0.80, 0.80),   # wrist roll
)

# Run 4: predefined kitchen arm poses, absolute left-arm targets in
# LEFT_ARM_JOINTS order (shoulder pitch, shoulder roll, elbow pitch, elbow yaw,
# wrist pitch, wrist yaw, wrist roll). Checked on the model (20 Dec): inside the
# soft limits, no arm-body contact with both arms at the pose. Shoulder pitch
# negative = forward; elbow yaw is the elbow bend. Wrist position relative to
# the trunk origin (shoulder at z 0.16, head at z 0.30) in the comments.
KITCHEN_ARM_POSES = {
    "forward_pick": (-1.0, -1.3, 0.0, -1.2, 0.0, 0.0, 0.0),   # 0.43 m ahead, shoulder height
    "forward_low": (-0.5, -1.35, 0.0, -1.4, 0.0, 0.0, 0.0),   # 0.38 m ahead, 0.11 m lower
    "lift_away": (0.2, -0.2, 0.0, -0.5, 0.0, 0.0, 0.0),       # arm out sideways, near horizontal
    "backward": (1.0, -1.3, 0.0, -0.5, 0.0, 0.0, 0.0),        # arm back about 45 deg
    "high_reach": (-2.5, -1.3, 0.0, -0.3, 0.0, 0.0, 0.0),     # hand 0.26 m above the head
    "carry_side": (-1.2, -0.5, 0.0, -1.0, 0.0, 0.0, 0.0),     # forward, swept out sideways
}
# Left -> right arm: these joints change sign (checked: mirrored wrist positions).
ARM_MIRROR_SIGNS = (1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0)

# ---------------------------------------------------------------------------
# Gains (kp in Nm/rad, kd in Nm*s/rad)
# ---------------------------------------------------------------------------

def _per_side(left_gains: dict) -> dict:
    """Copy left-side entries to the matching right-side joints."""
    gains = dict(left_gains)
    for name, value in left_gains.items():
        if name.startswith("left_"):
            gains[name.replace("left_", "right_")] = value
    return gains


JOINT_GAINS = _per_side({
    # Head: kitchen project
    "aa_head_yaw_joint": (40.0, 2.0),
    "head_pitch_joint": (40.0, 2.0),
    # Shoulders and elbows: Booster T2 walking config
    "left_shoulder_pitch_joint": (67.1133, 2.1362),
    "left_shoulder_roll_joint": (54.0854, 1.7215),
    "left_elbow_pitch_joint": (54.0854, 1.7215),
    "left_elbow_yaw_joint": (54.0854, 1.7215),
    # Wrists: kitchen project
    "left_wrist_pitch_joint": (20.0, 1.5),
    "left_wrist_yaw_joint": (30.0, 2.0),
    "left_wrist_roll_joint": (10.0, 0.5),
    # Waist and legs: Booster T2 walking config
    "waist_pitch_joint": (155.9961, 1.7215),
    "waist_roll_joint": (206.9129, 1.7215),
    "waist_yaw_joint": (110.9343, 3.5311),
    "left_hip_pitch_joint": (110.9343, 3.5311),
    "left_hip_roll_joint": (110.9343, 3.5311),
    "left_hip_yaw_joint": (110.9343, 3.5311),
    "left_knee_pitch_joint": (110.9343, 3.5311),
    "left_ankle_pitch_joint": (141.7042, 1.7215),
    "left_ankle_roll_joint": (52.6468, 1.7215),
})

# kd on these joints is randomized per robot between Booster's value and the
# critically damped joint-level value (spec, section 9).
KD_RANDOM_RANGE = _per_side({
    "waist_pitch_joint": (1.7215, 4.96),
    "waist_roll_joint": (1.7215, 6.59),
    "left_ankle_pitch_joint": (1.7215, 4.51),
})

# Effort limits (Nm), official, equal to the Studio motor ctrlrange.
EFFORT_LIMITS = _per_side({
    "aa_head_yaw_joint": 22.0, "head_pitch_joint": 22.0,
    "left_shoulder_pitch_joint": 74.0, "left_shoulder_roll_joint": 60.0,
    "left_elbow_pitch_joint": 60.0, "left_elbow_yaw_joint": 60.0,
    "left_wrist_pitch_joint": 22.0, "left_wrist_yaw_joint": 22.0,
    "left_wrist_roll_joint": 22.0,
    "waist_pitch_joint": 138.0, "waist_roll_joint": 144.0, "waist_yaw_joint": 135.0,
    "left_hip_pitch_joint": 135.0, "left_hip_roll_joint": 135.0,
    "left_hip_yaw_joint": 135.0, "left_knee_pitch_joint": 135.0,
    "left_ankle_pitch_joint": 132.0, "left_ankle_roll_joint": 72.0,
})

# Soft limits (rad) for the joint-limit penalty that replace the default
# "90% of the range" rule; the official ranges stay as hard limits in the model.
# Hips / waist yaw: tighter, proposed in the spec, finalized in the viewer.
# Knee: the knee range is [0, 2.583], so the straight-leg default (0) sits on
# the hard stop and the 90% rule would put the soft limit at 0.129 rad. That
# would penalize standing straight every step while the posture reward asks
# for 0, so the knee keeps its hard lower stop and the 90% upper value.
SOFT_LIMIT_OVERRIDES = _per_side({
    "left_hip_pitch_joint": (-1.8, 1.0),
    "left_hip_yaw_joint": (-1.0, 1.0),
    "left_knee_pitch_joint": (0.0, 2.4540),
    "waist_yaw_joint": (-1.0, 1.0),
})

# ---------------------------------------------------------------------------
# Parts added to the model by t2_model.py
# ---------------------------------------------------------------------------

HAND_BODIES = {"left": "left_revo2_hand", "right": "right_revo2_hand"}
WRIST_BODIES = {"left": "left_wrist_roll_link", "right": "right_wrist_roll_link"}
FOOT_BODIES = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
FOOT_GEOMS = {"left": "left_ankle_collision", "right": "right_ankle_collision"}
PALM_GEOMS = {"left": "left_revo2_palm_collision", "right": "right_revo2_palm_collision"}
SOLE_SITES = {"left": "left_foot_sole", "right": "right_foot_sole"}
PAYLOAD_BODIES = {"left": "left_payload", "right": "right_payload"}
PALM_SITES = {"left": "left_palm", "right": "right_palm"}  # existing Studio sites
ANGMOM_SENSOR = "root_angmom"

FINGER_KEYWORDS = ("thumb", "index", "middle", "ring", "pinky")


# Official maximum joint speeds (rad/s), from Booster's T2 URDF
# (booster_assets/robots/T2/T2_31dof_Revo2Hand, <limit velocity=...>). Whether
# this is the motor's no-load speed or a rated maximum is not stated. Used only
# by the run 3 diagnostics (how often a joint goes above 50% of it); the
# simulation does not limit torque by speed.
MAX_JOINT_SPEED = _per_side({
    "waist_pitch_joint": 11.88569221,
    "waist_roll_joint": 9.50855376,
    "waist_yaw_joint": 20.94395102,
    "left_hip_pitch_joint": 20.94395102,
    "left_hip_roll_joint": 20.94395102,
    "left_hip_yaw_joint": 20.94395102,
    "left_knee_pitch_joint": 20.94395102,
    "left_ankle_pitch_joint": 16.63996909,
    "left_ankle_roll_joint": 23.77138441,
})
