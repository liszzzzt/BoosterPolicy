# sim2real_t2: T2 walking policy, test steps in sim and on the robot

One program runs every test step. Only `--target` changes between sim (MuJoCo
on the laptop) and real (the physical T2, from the Thor). Keys, steps, logs
and log reader are the same.

```
core/       robot-side code, no ROS / MuJoCo / mjlab: policy (ONNX), arm script, config, logger
deploy/     run_step.py, the sim target (backend_sim.py) and the real target (backend_real.py, draft)
steps/      one file per test step, numbered as in the test procedure
tools/      read_log.py (summary + plots), check_config.py (config matches training)
policies/   run3.onnx, run4.onnx
logs/       sim/ and real/, one folder per run: <date>_<time>_<policy>_<step>/
```

## Setup (sim, once)

From the BoosterPolicy folder, in the training venv:

```bash
source .venv/bin/activate
bash sim2real_t2/setup_sim.sh
cp logs/rsl_rl/t2_velocity/*_run3/*.onnx sim2real_t2/policies/run3.onnx
cp logs/rsl_rl/t2_velocity/*_run4/*.onnx sim2real_t2/policies/run4.onnx   # after run 4 is exported
python sim2real_t2/tools/check_config.py --onnx sim2real_t2/policies/*.onnx
```

If a run folder holds several ONNX files, copy the one from the last checkpoint.

## Running a step

```bash
python sim2real_t2/deploy/run_step.py <step> --policy run3|run4 --target sim --viewer
```

| Step | File | Policy |
|---|---|---|
| 1. Takeover via our pose, then stand | `01` | run 3 |
| 2. Direct takeover | `02` | run 3 |
| 3. Stand, arm motions (run 3 reduced set) | `03` | run 3 |
| 4. Slow walking | `04` | run 3 |
| 5. Faster walking | `05` | run 3 |
| 6. Takeover via our pose, then stand | `01` | run 4 |
| 7. Direct takeover | `02` | run 4 |
| 8. Stand, arm motions (full size) | `03` | run 4 |
| 9. Slow walking | `04` | run 4 |

Example: `python sim2real_t2/deploy/run_step.py 03 --policy run4 --target sim --viewer` is step 8.

**Keys** (keep the terminal focused, not the viewer window):

| Key | Action |
|---|---|
| Enter | Take over: our pose first (3 s smooth move) or direct, as the step file says; then the policy runs |
| `a` | Start the step's arm script (once the robot has settled) |
| `s` | Stop: damping mode |
| `q` / Ctrl-C | Quit (damping first if the policy is running) |
| Up / Down, Left / Right, `z` / `x`, space | Sim: walking command vx, vy, turn in steps of 0.1; space = zero. On the robot the joystick does this |

The program starts with the robot in Booster's standing mode (in sim: the
official pose, held with Booster's preparation gains) and prints a status
line twice a second: phase, time, command, trunk tilt, inference time, and the
current arm motion. There is no clipping and no tilt stop.

Options: `--model a|b` sim model (a training, b Booster official, default b);
`--keys "2:enter 6:a 60:s 61:q"` timed keys for an unattended run (add `--fast`
to run faster than real time).

## Joint probe (step 06)

Robot hanging in the gantry, feet off the ground. No policy: Enter takes over
and moves to our default pose (3 s), which is then held with the training
gains; `a` starts the probe, one waist / leg joint at a time (hold, +0.1 rad
step, back, slow and fast sine), about 2 min 40 s; `q` when it says finished.

```bash
python sim2real_t2/deploy/run_step.py 06 --target real --keyboard-cmd     # on the Thor
python sim2real_t2/deploy/run_step.py 06 --target sim --viewer            # same in sim (trunk held in the air)
python sim2real_t2/tools/probe_report.py <real probe run> <sim probe run>
```

The report gives per joint: holding offset and torque, step delay / rise /
overshoot, amplitude and lag at 0.5 Hz and 2 Hz, and how often the joint
sticks at slow motion; then left against right.

## Reading a log

```bash
python sim2real_t2/tools/read_log.py sim2real_t2/logs/sim/<run>
python sim2real_t2/tools/read_log.py <sim run> <real run>     # overlay, lined up at the takeover
```

It prints falls, trunk tilt, joint tracking error and torque use per joint
group, policy output range, loop timing, and (sim only) speed against the
command, and saves `summary.png` in the run folder.

Each row of the log (50 Hz): time, phase, the 128 policy inputs and 15
outputs, 31 targets with kp / kd, 31 joint angles / velocities / torques, IMU
orientation and gyro, the command, the 42 arm values, inference and loop time
(sim also: true trunk position and velocity). Chunks are saved every 10 s, so
an E-stop or crash loses at most 10 s.

## Real target (the Thor)

Once, in `~/.bashrc` on the Thor:

```bash
export ROS_DOMAIN_ID=0
source /opt/ros/kilted/setup.bash
source /opt/booster/BoosterRos2Interface/install/setup.bash
```

Then `bash sim2real_t2/setup_robot.sh` (installs onnxruntime; add `joystick`
to also set up the joystick reader). Copy `policies/run3.onnx` (and `run4.onnx`).

Run each step from an SSH shell inside `tmux`, with the same commands and
`--target real` (no `--viewer`). With `--keyboard-cmd` the walking commands come
from the arrow keys, `z` / `x` and space, exactly as in sim; without it, from
the joystick. Start and stop are the keys above.

`deploy/backend_real.py` follows booster_deploy's robot code (pinned 7bb1462).
