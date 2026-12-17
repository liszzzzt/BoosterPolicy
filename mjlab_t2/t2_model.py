"""Build the T2 training model from the Booster Studio model.

Plain MuJoCo only (no mjlab), so the result can be checked on any machine.
The Studio XML in assets/t2_studio/ is never modified; every change happens
in memory when the model is built.

Changes applied, in order (spec sections 2 and 7):
  1. Hands made rigid. Studio models each Revo2 hand as a separate floating
     body (3 slide joints + 1 ball joint) held to the wrist by a soft weld,
     with coupled finger joints. We move each hand under its wrist at its
     exact compiled pose, and remove the 8 hand joints, the 22 finger joints
     and the 12 equality constraints. All masses are kept.
  2. Studio's 31 torque motors are removed; mjlab adds its own PD actuators.
  3. Added: a sole site on each foot, a whole-body angular momentum sensor on
     the trunk, and a massless payload body in each palm.
  4. Collisions: finger meshes off; feet keep Studio's contact settings and
     get priority 1 (so friction randomization on the foot takes effect);
     every other contact becomes frictionless (condim 1).
"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import t2_constants as C


def _is_finger(name: str) -> bool:
    return any(key in name for key in C.FINGER_KEYWORDS)


def _hand_pose_in_wrist(model: mujoco.MjModel, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Pose of the hand body relative to its wrist link at the default (qpos0) configuration."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wrist = model.body(C.WRIST_BODIES[side]).id
    hand = model.body(C.HAND_BODIES[side]).id

    wrist_quat_inv = np.zeros(4)
    mujoco.mju_negQuat(wrist_quat_inv, data.xquat[wrist])
    rel_pos = np.zeros(3)
    mujoco.mju_rotVecQuat(rel_pos, data.xpos[hand] - data.xpos[wrist], wrist_quat_inv)
    rel_quat = np.zeros(4)
    mujoco.mju_mulQuat(rel_quat, wrist_quat_inv, data.xquat[hand])
    return rel_pos, rel_quat


def _fmt(values) -> str:
    return " ".join(f"{v:.9g}" for v in values)


def _rigid_hand_xml() -> str:
    """Return the Studio XML with hands rigidly attached and fingers frozen."""
    original = mujoco.MjModel.from_xml_path(str(C.STUDIO_XML))
    tree = ET.parse(C.STUDIO_XML)
    root = tree.getroot()

    # Resolve mesh paths against the asset folder, wherever the XML is loaded from.
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", str(C.ASSET_DIR))

    bodies = {body.get("name"): body for body in root.iter("body")}
    parent_of = {child: parent for parent in root.iter() for child in parent}

    # 1. Move each hand under its wrist, without its floating joints.
    # (In Studio the hand hangs off the trunk, not the arm.)
    for side in ("left", "right"):
        hand = bodies[C.HAND_BODIES[side]]
        rel_pos, rel_quat = _hand_pose_in_wrist(original, side)
        parent_of[hand].remove(hand)
        for joint in hand.findall("joint"):
            hand.remove(joint)
        hand.set("pos", _fmt(rel_pos))
        hand.set("quat", _fmt(rel_quat))
        bodies[C.WRIST_BODIES[side]].append(hand)

    # Freeze the fingers: remove every finger joint.
    for body in root.iter("body"):
        for joint in body.findall("joint"):
            if _is_finger(joint.get("name", "")):
                body.remove(joint)

    # Remove the hand welds and finger couplings.
    equality = root.find("equality")
    if equality is not None:
        for constraint in list(equality):
            refs = " ".join(constraint.get(k, "") for k in ("body1", "body2", "joint1", "joint2"))
            if "revo2_hand" in refs or _is_finger(refs):
                equality.remove(constraint)
        if len(equality) == 0:
            root.remove(equality)

    # 2. Remove Studio's motors; mjlab adds PD actuators.
    actuator = root.find("actuator")
    if actuator is not None:
        root.remove(actuator)

    return ET.tostring(root, encoding="unicode")


def build_t2_spec() -> mujoco.MjSpec:
    """Return the editable training model (MjSpec) for the T2."""
    spec = mujoco.MjSpec.from_string(_rigid_hand_xml())

    # 3a. Sole sites at the centre of each foot box's bottom face.
    for side in ("left", "right"):
        foot_geom = spec.geom(C.FOOT_GEOMS[side])
        if not np.allclose(foot_geom.quat, [1, 0, 0, 0]):
            raise ValueError(f"{foot_geom.name} is rotated; sole site formula assumes an aligned box")
        sole_pos = np.array(foot_geom.pos) - np.array([0.0, 0.0, foot_geom.size[2]])
        spec.body(C.FOOT_BODIES[side]).add_site(
            name=C.SOLE_SITES[side], pos=sole_pos, size=[0.01, 0.01, 0.01], group=4,
        )

    # 3b. Whole-body angular momentum about the centre of mass (reward term).
    spec.add_sensor(
        name=C.ANGMOM_SENSOR,
        type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
        objtype=mujoco.mjtObj.mjOBJ_BODY,
        objname=C.ROOT_BODY,
    )

    # 3c. Massless payload bodies at each palm site; mass and centre of mass
    # are randomized during training (0-2 kg).
    for side in ("left", "right"):
        palm_site = spec.site(C.PALM_SITES[side])
        payload = spec.body(C.HAND_BODIES[side]).add_body(
            name=C.PAYLOAD_BODIES[side], pos=palm_site.pos,
        )
        payload.explicitinertial = True
        payload.mass = 0.0
        payload.inertia = [0.0, 0.0, 0.0]

    # 4. Collision setup.
    foot_geoms = set(C.FOOT_GEOMS.values())
    for geom in spec.geoms:
        if geom.contype == 0 and geom.conaffinity == 0:
            continue  # visual-only geom
        body_name = geom.parent.name
        if _is_finger(body_name):
            geom.contype = 0
            geom.conaffinity = 0
        elif geom.name in foot_geoms:
            geom.priority = 1  # keep Studio's foot contact; win against the floor
        else:
            geom.condim = 1  # frictionless body-on-body contact

    return spec


def build_t2_model() -> mujoco.MjModel:
    """Compile the training model."""
    return build_t2_spec().compile()
