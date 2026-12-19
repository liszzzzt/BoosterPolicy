# Tier 1: the T2 training task

Tier 1 builds the real training environment (`Mjlab-T2-Velocity-Flat`) and checks
it before any long training run. All checks share one environment with 16 robots;
building it compiles GPU kernels, which takes about a minute the first time and is
cached after that.

| Folder | What it checks |
|---|---|
| `01_env_builds` | Task is registered; actor 128 / critic 146 inputs in spec order; 15 actions in order waist, left leg, right leg; action scales; PD gains and torque limits; 5 ms / 20 ms / 20 s timing; randomization applied per robot |
| `02_arm_reference` | Arm reference generator: alpha schedule; arms stay still at alpha 0; joint speed ≤ 1 rad/s; smooth; inside soft limits; +0.1 s / +0.3 s previews exact; inactive arms never move; arm PD tracks the reference; 30% / 70% robot selection |
| `03_hoisted_hold` | Robot held in the air: legs hold the default pose; shoulder sag at a forward reach (~9°) and with 2 kg in each hand (~16°) |
| `04_standing_contacts` | Robots standing with zero output: both feet in contact, feet carry the weight, no self-contact, every reward term finite, standing-stance reward ≈ 1 |
| `05_payload` | Payload schedule (0 / ≤1 kg / ≤2 kg by iteration), 50% of hands loaded, CoM within 5 cm, critic sees the masses |
| `06_viewer` | Not a test: how to watch the task in the viewer |
| `07_speed` | Not a test: benchmark of what makes the simulation slow |
| `08_diagnostics` | Run 2 diagnostics registered, finite and sensible while standing |

Expected: **25 passed** in about a minute.

## Install (Ubuntu, once)

From the BoosterPolicy folder, with the `.venv` that already has mjlab:

```bash
source .venv/bin/activate
uv pip install --no-sources -e .
```

This registers the task with mjlab (entry point in `pyproject.toml`), so
`train Mjlab-T2-Velocity-Flat` and `play Mjlab-T2-Velocity-Flat` work.

## Run

```bash
pytest pre_flight/tier1 -v -s
```

Uses the GPU when one is available. Options: `T1_DEVICE=cpu` forces CPU,
`T1_NUM_ENVS=64` changes the number of robots.

## Notes

* Zero-output robots slowly tip over after 2–3 s: the ankle PD alone is barely
  stiffer than gravity's tipping torque. `04` checks only the first 0.6 s and
  prints how many tip over by 3 s, for information.
* MuJoCo Warp's "solver iterations limit reached" prints are switched off
  (`mjlab_t2/velocity/sim_cfg.py`); how often it happens is logged instead as
  `Episode_Metrics/solver_at_limit`. Other overflow warnings still print.
* The Studio XML's own `timestep` / `impratio` / `tolerance` are ignored (mjlab's
  5 ms step and solver settings are used). The warning about this is expected.
