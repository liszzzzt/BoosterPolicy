"""Tier 0 / 03: collision shapes are on and off as designed (spec section 7).

  - 21 collision shapes on: 19 body shapes + 2 palm boxes
  - 32 finger meshes off
  - Feet keep Studio's contact settings, with priority 1 so they win against the floor
  - Every other contact is frictionless (condim 1)
  - No body parts overlap at the default pose
"""

import mujoco
import numpy as np


def _collision_geoms(model):
    return [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]


def _body(model, geom):
    return model.body(model.geom_bodyid[geom]).name


def test_collision_shape_count(t2_model, studio_model, constants):
    on = _collision_geoms(t2_model)
    names = sorted(t2_model.geom(g).name for g in on)
    print(f"\n  {len(on)} collision shapes on: {names}")
    assert len(on) == 21
    assert not [n for n in names if any(k in n for k in constants.FINGER_KEYWORDS)]
    for side in ("left", "right"):
        assert constants.PALM_GEOMS[side] in names
        assert constants.FOOT_GEOMS[side] in names


def test_finger_meshes_off(t2_model, studio_model, constants):
    finger = lambda m, g: any(k in _body(m, g) for k in constants.FINGER_KEYWORDS)
    studio_finger_on = [g for g in _collision_geoms(studio_model) if finger(studio_model, g)]
    ours_finger_on = [g for g in _collision_geoms(t2_model) if finger(t2_model, g)]
    print(f"\n  finger collision meshes: Studio {len(studio_finger_on)}, training model {len(ours_finger_on)}")
    assert len(studio_finger_on) == 32 and len(ours_finger_on) == 0


def test_foot_contact_settings(t2_model, constants):
    """Feet keep Studio's contact values (decision 2A) and gain priority over the floor."""
    for side in ("left", "right"):
        g = t2_model.geom(constants.FOOT_GEOMS[side]).id
        assert t2_model.geom_condim[g] == 6
        assert np.allclose(t2_model.geom_friction[g], [1.5, 0.3, 0.01])
        assert np.allclose(t2_model.geom_solref[g], [0.005, 1.0])
        assert t2_model.geom_priority[g] == 1
    print("\n  note: at the 5 ms training step MuJoCo softens the 5 ms contact time constant to 10 ms")


def test_other_contacts_frictionless(t2_model, constants):
    feet = set(constants.FOOT_GEOMS.values())
    for g in _collision_geoms(t2_model):
        name = t2_model.geom(g).name
        if name in feet:
            continue
        assert t2_model.geom_condim[g] == 1, f"{name} has condim {t2_model.geom_condim[g]}"
        assert t2_model.geom_priority[g] == 0, f"{name} has priority {t2_model.geom_priority[g]}"


def test_no_overlap_at_default_pose(t2_model, constants):
    """At the default pose (with arms down) no two body parts should touch."""
    data = mujoco.MjData(t2_model)
    for name, value in constants.DEFAULT_JOINT_POS.items():
        data.qpos[t2_model.jnt_qposadr[t2_model.joint(name).id]] = value
    mujoco.mj_forward(t2_model, data)
    touching = [(t2_model.geom(c.geom1).name, t2_model.geom(c.geom2).name, round(float(c.dist), 4))
                for c in data.contact[:data.ncon]]
    print(f"\n  contacts at default pose: {touching if touching else 'none'}")
    assert data.ncon == 0, f"body parts touch at the default pose: {touching}"
