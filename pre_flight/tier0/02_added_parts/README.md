# 02 Added parts

Checks the parts `mjlab_t2/t2_model.py` adds to the Studio model.

| Test | Pass condition |
| --- | --- |
| `test_sole_sites_on_foot_bottom` | Each sole site is on its foot link, at the centre of the foot box's bottom face |
| `test_angular_momentum_sensor` | `root_angmom` is a subtree angular momentum sensor on the trunk, 3 values |
| `test_angular_momentum_physics` | Straight-line motion gives zero; a 1 rad/s yaw spin gives the robot's yaw inertia (measured: about 2.0 kg·m² at the all-zero joint pose) |
| `test_payload_bodies` | Each payload body is a child of its hand, has zero mass, no shape and no joint, and sits at the palm site |
| `test_imu_kept` | The IMU site is on the trunk and all of Studio's sensors are still there |

Run: `pytest pre_flight/tier0/02_added_parts -v -s`
