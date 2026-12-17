"""Tier 0 / 02: the parts we add to the model exist and sit in the right place.

  - Sole sites (foot clearance, swing height and slip rewards)
  - Whole-body angular momentum sensor (angular momentum penalty)
  - Massless payload bodies in the palms (hand payload randomization)
  - Studio's IMU site and sensors are kept
"""

import mujoco
import numpy as np


def test_sole_sites_on_foot_bottom(t2_model, constants):
    """Each sole site is at the centre of its foot box's bottom face."""
    data = mujoco.MjData(t2_model)
    mujoco.mj_forward(t2_model, data)
    for side in ("left", "right"):
        site = t2_model.site(constants.SOLE_SITES[side]).id
        assert t2_model.body(t2_model.site_bodyid[site]).name == constants.FOOT_BODIES[side]
        geom = t2_model.geom(constants.FOOT_GEOMS[side]).id
        half_height = t2_model.geom_size[geom][2]
        bottom_centre = data.geom_xpos[geom] - data.geom_xmat[geom].reshape(3, 3)[:, 2] * half_height
        error = np.abs(data.site_xpos[site] - bottom_centre).max()
        assert error < 1e-9, f"{side} sole site is {error} m off the foot's bottom face"


def test_angular_momentum_sensor(t2_model, constants):
    sensor = t2_model.sensor(constants.ANGMOM_SENSOR)
    assert sensor.type[0] == mujoco.mjtSensor.mjSENS_SUBTREEANGMOM
    assert t2_model.body(sensor.objid[0]).name == constants.ROOT_BODY
    assert sensor.dim[0] == 3


def test_angular_momentum_physics(t2_model, constants):
    """Moving in a straight line gives zero; spinning about the vertical gives I_zz * w."""
    data = mujoco.MjData(t2_model)
    adr = t2_model.sensor(constants.ANGMOM_SENSOR).adr[0]

    data.qvel[:] = 0.0
    data.qvel[0] = 1.0  # whole robot sliding forward at 1 m/s
    mujoco.mj_forward(t2_model, data)
    straight = data.sensordata[adr:adr + 3].copy()

    data.qvel[:] = 0.0
    data.qvel[5] = 1.0  # whole robot spinning about vertical at 1 rad/s
    mujoco.mj_forward(t2_model, data)
    spin = data.sensordata[adr:adr + 3].copy()

    print(f"\n  straight-line motion: L = {np.round(straight, 6)}")
    print(f"  1 rad/s yaw spin:     L = {np.round(spin, 3)} (z = yaw inertia, kg*m^2)")
    assert np.abs(straight).max() < 1e-6
    assert 0.5 < spin[2] < 5.0 and np.abs(spin[:2]).max() < 0.1 * spin[2]


def test_payload_bodies(t2_model, constants):
    data = mujoco.MjData(t2_model)
    mujoco.mj_forward(t2_model, data)
    for side in ("left", "right"):
        body = t2_model.body(constants.PAYLOAD_BODIES[side]).id
        parent = t2_model.body(t2_model.body_parentid[body]).name
        assert parent == constants.HAND_BODIES[side]
        assert t2_model.body_mass[body] == 0.0, "payload starts empty; training sets its mass"
        assert t2_model.body_geomnum[body] == 0, "payload has no shape, so it never collides"
        assert t2_model.body_jntnum[body] == 0, "payload is rigidly fixed to the hand"
        palm = t2_model.site(constants.PALM_SITES[side]).id
        assert np.abs(data.xpos[body] - data.site_xpos[palm]).max() < 1e-9, "payload sits at the palm site"


def test_imu_kept(t2_model, studio_model, constants):
    imu = t2_model.site(constants.IMU_SITE).id
    assert t2_model.body(t2_model.site_bodyid[imu]).name == constants.ROOT_BODY
    studio_sensors = {studio_model.sensor(i).name for i in range(studio_model.nsensor)}
    our_sensors = {t2_model.sensor(i).name for i in range(t2_model.nsensor)}
    assert studio_sensors <= our_sensors, f"lost sensors: {studio_sensors - our_sensors}"
