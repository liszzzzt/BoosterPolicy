"""Tier 0 / 01: the training model loads and matches the Studio model.

Checks that building the model (mjlab_t2/t2_model.py) keeps everything that
must not change: mass, joint order, joint ranges, hand pose. Also checks the
numbers in mjlab_t2/t2_constants.py against the model.
"""

import json

import mujoco
import numpy as np


def _hinge_names(model):
    return [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]


def test_source_revision(constants):
    manifest = json.loads((constants.ASSET_DIR / "source_manifest.json").read_text())
    assert manifest["builtin_revision"] == constants.STUDIO_SOURCE_REVISION
    assert manifest["robot_model"] == "T2"


def test_total_mass(t2_model, studio_model, constants):
    mass = float(np.sum(t2_model.body_mass))
    studio_mass = float(np.sum(studio_model.body_mass))
    print(f"\n  training model mass {mass:.4f} kg, Studio model mass {studio_mass:.4f} kg")
    assert abs(mass - constants.EXPECTED_TOTAL_MASS_KG) < 1e-3
    assert abs(mass - studio_mass) < 1e-6, "building the model must not change any mass"


def test_joint_order(t2_model, constants):
    assert t2_model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE, "first joint must be the floating base"
    names = _hinge_names(t2_model)
    assert names == constants.JOINT_NAMES, f"joint order differs from Booster's:\n{names}"
    assert t2_model.njnt == 32 and t2_model.nv == 37  # free joint (6 DoF) + 31 body joints


def test_hands_and_fingers_rigid(t2_model, constants):
    names = [t2_model.joint(j).name for j in range(t2_model.njnt)]
    leftovers = [n for n in names if "revo2_hand" in n or any(k in n for k in constants.FINGER_KEYWORDS)]
    assert not leftovers, f"hand or finger joints left: {leftovers}"
    assert t2_model.neq == 0, "hand welds and finger couplings should be removed"
    assert t2_model.nu == 0, "Studio motors should be removed (mjlab adds PD actuators)"
    for side in ("left", "right"):
        hand = t2_model.body(constants.HAND_BODIES[side]).id
        parent = t2_model.body(t2_model.body_parentid[hand]).name
        assert parent == constants.WRIST_BODIES[side], f"{side} hand hangs off {parent}"


def test_hand_pose_unchanged(t2_model, studio_model, constants):
    """At the default configuration every hand and finger body sits exactly where Studio puts it."""
    d_new, d_old = mujoco.MjData(t2_model), mujoco.MjData(studio_model)
    mujoco.mj_forward(t2_model, d_new)
    mujoco.mj_forward(studio_model, d_old)
    hand_bodies = [studio_model.body(b).name for b in range(studio_model.nbody)
                   if "revo2_hand" in studio_model.body(b).name
                   or any(k in studio_model.body(b).name for k in constants.FINGER_KEYWORDS)]
    assert len(hand_bodies) == 24  # 2 hands + 22 finger links
    worst = 0.0
    for name in hand_bodies:
        a, b = t2_model.body(name).id, studio_model.body(name).id
        worst = max(worst, np.abs(d_new.xpos[a] - d_old.xpos[b]).max(),
                    np.abs(d_new.xquat[a] - d_old.xquat[b]).max())
    print(f"\n  largest hand/finger pose difference: {worst:.2e}")
    assert worst < 1e-6


def test_joint_ranges_unchanged(t2_model, studio_model, constants):
    for name in constants.JOINT_NAMES:
        new = t2_model.jnt_range[t2_model.joint(name).id]
        old = studio_model.jnt_range[studio_model.joint(name).id]
        assert np.allclose(new, old), f"{name}: {new} vs Studio {old}"


def test_constants_cover_all_joints(constants):
    for table in ("DEFAULT_JOINT_POS", "JOINT_GAINS", "EFFORT_LIMITS"):
        missing = set(constants.JOINT_NAMES) - set(getattr(constants, table))
        assert not missing, f"{table} is missing {sorted(missing)}"
    assert len(constants.POLICY_JOINTS) == 15
    assert len(constants.ARM_JOINTS) == 14


def test_effort_limits_match_studio(studio_model, constants):
    """Our effort limits must equal the torque ranges of Studio's motors."""
    for a in range(studio_model.nu):
        joint = studio_model.joint(studio_model.actuator_trnid[a, 0]).name
        limit = studio_model.actuator_ctrlrange[a, 1]
        assert abs(constants.EFFORT_LIMITS[joint] - limit) < 1e-6, f"{joint}: {constants.EFFORT_LIMITS[joint]} vs {limit}"


def test_default_pose_within_limits(t2_model, constants):
    for name, value in constants.DEFAULT_JOINT_POS.items():
        low, high = t2_model.jnt_range[t2_model.joint(name).id]
        assert low - 1e-9 <= value <= high + 1e-9, f"{name} default {value} outside [{low}, {high}]"
    for name, (low, high) in constants.SOFT_LIMIT_OVERRIDES.items():
        hard_low, hard_high = t2_model.jnt_range[t2_model.joint(name).id]
        assert hard_low <= low < high <= hard_high, f"{name} soft limits exceed hard limits"


def test_feet_touch_ground_at_default_pose(t2_model, constants):
    """With the trunk at Studio's start height and the joints at DEFAULT_JOINT_POS
    (bent knees since run 2), both soles should be flat at floor level."""
    data = mujoco.MjData(t2_model)
    for name, value in constants.DEFAULT_JOINT_POS.items():
        data.qpos[t2_model.jnt_qposadr[t2_model.joint(name).id]] = value
    mujoco.mj_forward(t2_model, data)
    for side in ("left", "right"):
        z = data.site_xpos[t2_model.site(constants.SOLE_SITES[side]).id][2]
        print(f"\n  {side} sole height at default pose: {z * 1000:.1f} mm")
        assert abs(z) < 0.005
        rot = data.xmat[t2_model.body(constants.FOOT_BODIES[side]).id].reshape(3, 3)
        tilt = np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0)))
        print(f"  {side} foot tilt at default pose: {tilt:.2f} deg")
        assert tilt < 1.0, "foot should be flat on the floor"
