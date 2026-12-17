# T2 model source

Copied unmodified from the kitchen project:
`booster_kitchen_challenge/simulation/robot/robot_t2.basset`

| | |
| --- | --- |
| Booster Studio asset | `robot_t2`, built-in revision 2026.08.2 (`source_manifest.json`) |
| Model file | `T2_v1p2_31dof_revo2.xml` |
| SHA-256 of the `.basset` | `2e787e572f99720cb571e0dad0a7bbe9c75fd510dab163937052c64a6acf7352` |
| Copied on | 2026-12-17 |

Do not edit these files. All training changes (rigid hands, sole sites, payload
bodies, collision settings) are applied in code by `mjlab_t2/t2_model.py`.

To update after a new Studio release: replace this folder with the new
`model.mjspec.zip` contents and `manifest.json`, update the revision and SHA-256
in `mjlab_t2/t2_constants.py`, then run the Tier 0 checks.
