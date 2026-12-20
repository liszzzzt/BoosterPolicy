#!/usr/bin/env bash
# One-time setup for the sim-to-sim test. Run from anywhere, inside the
# BoosterPolicy .venv (the one with mjlab):
#   source .venv/bin/activate && bash sim2sim_booster/setup.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p external

# Booster's code, pinned to the commits this test was written against.
if [ ! -d external/booster_deploy ]; then
  git clone https://github.com/BoosterRobotics/booster_deploy.git external/booster_deploy
fi
git -C external/booster_deploy checkout -q 7bb1462
if [ ! -d external/booster_assets ]; then
  git clone https://github.com/BoosterRobotics/booster_assets.git external/booster_assets
fi
git -C external/booster_assets checkout -q 12a9751

# Only what booster_deploy needs on top of the training venv. Do NOT run
# "pip install -r external/booster_deploy/requirements.txt": it lists the PyPI
# "mujoco" package, which clashes with mjlab's mujoco-core (the earlier
# libmujoco.so error). evdev (joystick, real robot only) is skipped.
uv pip install scipy pyyaml onnxruntime
uv pip install --no-deps -e external/booster_assets

python -c "import booster_assets, mujoco, onnxruntime; print('sim2sim setup OK, MuJoCo', mujoco.__version__)"
