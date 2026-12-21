#!/usr/bin/env bash
# One-time setup for the real target on the Thor. Needs, in ~/.bashrc:
#   export ROS_DOMAIN_ID=0
#   source /opt/ros/kilted/setup.bash
#   source /opt/booster/BoosterRos2Interface/install/setup.bash
# Then: bash sim2real_t2/setup_robot.sh            (keyboard walking commands)
#       bash sim2real_t2/setup_robot.sh joystick   (also the joystick reader)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p external policies logs

# No mjlab, MuJoCo or torch needed on the robot.
python3 -m pip install --user --break-system-packages onnxruntime
python3 -c "import rclpy, booster_interface.msg, numpy, onnxruntime, yaml; print('robot setup OK')"

if [ "${1:-}" = "joystick" ]; then
  # booster_deploy, pinned: the real backend uses its joystick reader.
  if [ ! -d external/booster_deploy ]; then
    git clone https://github.com/BoosterRobotics/booster_deploy.git external/booster_deploy
  fi
  git -C external/booster_deploy checkout -q 7bb1462
  python3 -m pip install --user --break-system-packages evdev
  python3 -c "import evdev; print('joystick reader OK')"
fi
ros2 topic list | grep -q low_state && echo "/low_state is visible" || echo "WARNING: /low_state not visible"
