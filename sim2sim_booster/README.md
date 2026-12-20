# Sim-to-sim test (booster_deploy, MuJoCo)

Runs the trained policy (the ONNX file) in Booster's deployment framework
`booster_deploy`, with plain CPU MuJoCo instead of mjlab. The same task code
(`t2_task.py`) can later drive the real T2 through booster_deploy's robot
controller.

| File | What it is |
|---|---|
| `t2_task.py` | booster_deploy task: our training gains, bent-knee default pose and torque limits; the policy class that builds the 128 inputs exactly as in training and turns the 15 outputs into joint targets |
| `arm_reference.py` | stand-in for MoveIt: arms `still`, `random` (like training) or `reach` (scripted forward reach), with the +0.1 s / +0.3 s previews |
| `models.py` | the two models: **a** = our training model exported to MuJoCo XML (+ floor, 31 torque motors, training physics options); **b** = Booster's official `T2_31dof.xml`, unchanged |
| `run_sim2sim.py` | scripted test (stand 10 s, walk, turn, sideways, backward, fast, stops) with a per-phase report; or `--interactive` (booster_deploy's own loop) |
| `setup.sh` | one-time: clones booster_deploy and booster_assets at pinned commits into `external/`, installs the few extra packages |

## Setup (once, Ubuntu)

```bash
cd ~/z5669162/BoosterPolicy && source .venv/bin/activate
bash sim2sim_booster/setup.sh
```

## Run

```bash
python sim2sim_booster/run_sim2sim.py --model a                  # training model, arms still
python sim2sim_booster/run_sim2sim.py --model a --arms random    # arms moving like training (alpha 0.6)
python sim2sim_booster/run_sim2sim.py --model b                  # Booster's official model
python sim2sim_booster/run_sim2sim.py --model b --arms random
```

Each run simulates 56 s and takes well under a minute (no viewer). Add
`--viewer` to watch in real time (needs a working OpenGL window, see the GLX
note in `pre_flight/tier1/06_viewer`). `--interactive` starts booster_deploy's
own loop with a viewer: type `vx vy yaw` and Enter in the terminal.

Other options: `--onnx <file>` (default: newest run), `--arms reach`,
`--alpha`, `--seed`, `--decimation 4` (5 ms physics step as in training instead
of booster_deploy's 2 ms).

## Reading the report

One line per phase: commanded vs actual speed (trunk frame, first second of
each phase skipped), max trunk tilt, and for standing phases the trunk drift,
the number of steps after the first second (a step = foot off the floor
>= 0.05 s and lifted >= 1 cm, as in the evaluation), and where the feet ended
up (front-back offset, spacing vs default, yaw difference; side by side = within
3 cm / 3 cm / 5 deg). The last line says whether the robot fell.

What it tests: (a) passing and (b) failing would mean the policy is sensitive
to model differences; (a) failing would mean an interface problem (inputs,
gains, timing) between training and deployment.

## Differences from training (on purpose)

- CPU MuJoCo with the PD computed in Python every physics step (2 ms), instead
  of MuJoCo Warp with MuJoCo's built-in PD at 5 ms.
- No domain randomization, no sensor noise or delay, no payloads, no pushes.
- Arm reference: no self-collision guard; every arm moves in `random` mode.
- Model (b): no hand models (about 1-1.5 kg less at the wrists), Booster's own
  contact and solver settings.
