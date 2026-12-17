# 01 Model loads

Builds the training model and compares it with the unmodified Studio model.

| Test | Pass condition |
| --- | --- |
| `test_source_revision` | `source_manifest.json` says Studio revision 2026.08.2, robot T2 |
| `test_total_mass` | 42.358 kg, identical to Studio (building the model must not change any mass) |
| `test_joint_order` | Floating base first, then the 31 body joints in Booster's official order |
| `test_hands_and_fingers_rigid` | No hand or finger joints, no equality constraints, no Studio motors; each hand is a child of its wrist |
| `test_hand_pose_unchanged` | At the default configuration all 24 hand and finger bodies sit exactly where Studio puts them |
| `test_joint_ranges_unchanged` | All 31 joint ranges equal Studio's |
| `test_constants_cover_all_joints` | Default pose, gains and effort limits defined for all 31 joints; 15 policy joints, 14 arm joints |
| `test_effort_limits_match_studio` | Our effort limits equal the torque range of each Studio motor |
| `test_default_pose_within_limits` | Default pose inside the joint ranges; soft limits inside the hard limits |
| `test_feet_touch_ground_at_default_pose` | Both soles within 5 mm of the floor at Studio's start height (measured: 1.6 mm) |

Run: `pytest pre_flight/tier0/01_model_loads -v -s`
