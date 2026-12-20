#!/usr/bin/env bash
# One-time setup for the sim target, inside the BoosterPolicy .venv (with mjlab):
#   source .venv/bin/activate && bash sim2real_t2/setup_sim.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p external policies logs

# Booster's T2 model (model b), pinned.
if [ ! -d external/booster_assets ]; then
  git clone https://github.com/BoosterRobotics/booster_assets.git external/booster_assets
fi
git -C external/booster_assets checkout -q 12a9751

# On top of the training venv. Not booster_assets' requirements (PyPI mujoco
# would clash with mjlab's mujoco).
uv pip install onnxruntime pyyaml matplotlib
uv pip install --no-deps -e external/booster_assets

python -c "import booster_assets, mujoco, onnxruntime, yaml; print('sim setup OK, MuJoCo', mujoco.__version__)"
python tools/check_config.py
