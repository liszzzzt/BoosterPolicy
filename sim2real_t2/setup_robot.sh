#!/usr/bin/env bash
# DRAFT, to be checked on the Thor: one-time setup for the real target.
# Run in a shell where ROS 2 and booster_interface are sourced, e.g.
#   source /opt/ros/kilted/setup.bash   (+ the workspace that has booster_interface)
#   bash sim2real_t2/setup_robot.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p external policies logs

# booster_deploy, pinned: the real backend uses its joystick reader.
if [ ! -d external/booster_deploy ]; then
  git clone https://github.com/BoosterRobotics/booster_deploy.git external/booster_deploy
fi
git -C external/booster_deploy checkout -q 7bb1462

# No mjlab, MuJoCo or torch needed on the robot.
python3 -m pip install --user numpy onnxruntime pyyaml evdev

python3 -c "import rclpy, booster_interface.msg, onnxruntime, yaml, evdev; print('robot setup OK')"
ros2 topic list | grep -q low_state && echo "/low_state is visible" || echo "WARNING: /low_state not visible"
