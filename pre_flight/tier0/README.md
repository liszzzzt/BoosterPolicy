# Tier 0: the T2 model on its own

Checks the training model built by `mjlab_t2/t2_model.py` from the Booster Studio
T2 model in `mjlab_t2/assets/t2_studio/`. Plain MuJoCo only, no mjlab and no GPU,
so it runs on any machine in a few seconds.

| Folder | What it checks |
| --- | --- |
| `01_model_loads/` | The model builds; mass, joint order, joint ranges and hand pose match Studio; the numbers in `t2_constants.py` agree with the model |
| `02_added_parts/` | Sole sites, angular momentum sensor and payload bodies exist and sit in the right place |
| `03_collision_setup/` | 21 collision shapes on, finger meshes off, foot contact settings, no overlapping parts at the default pose |

## Run

From the `BoosterPolicy` folder:

```bash
pip install -r pre_flight/requirements-tier0.txt
pytest pre_flight/tier0 -v -s
```

One folder at a time: `pytest pre_flight/tier0/02_added_parts -v -s`.

`-s` shows the measured values (mass, sole heights, yaw inertia, collision list)
next to each result. Expected: 20 passed.

Use MuJoCo 4.0.x, the version mjlab pins. MuJoCo 4.1 rejects an attribute
(`solmix`) in the Studio XML.
