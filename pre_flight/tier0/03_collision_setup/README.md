# 03 Collision setup

Checks collisions against the design in the spec (section 7, "Collision design").

| Test | Pass condition |
| --- | --- |
| `test_collision_shape_count` | Exactly 21 collision shapes on (19 body shapes + 2 palm boxes), none on fingers |
| `test_finger_meshes_off` | Studio has 32 finger collision meshes; the training model has 0 |
| `test_foot_contact_settings` | Feet keep Studio's values: condim 6, friction (1.5, 0.3, 0.01), solref (0.005, 1); priority 1 |
| `test_other_contacts_frictionless` | Every non-foot shape has condim 1 and priority 0 |
| `test_no_overlap_at_default_pose` | No contacts between body parts at the default pose (arms down) |

Why priority 1 on the feet: when two shapes touch, MuJoCo normally uses the
larger of their two friction values. Priority makes the foot's own values win,
so randomizing the foot's friction during training actually changes the
friction the robot feels.

Note: MuJoCo keeps every contact time constant at least twice the physics step.
At the 5 ms training step, the feet's 5 ms time constant is applied as 10 ms.

Run: `pytest pre_flight/tier0/03_collision_setup -v -s`
