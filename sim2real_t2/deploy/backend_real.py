"""Real target: the physical T2 through Booster's ROS 2 interface.

DRAFT, not yet run on the robot: to be finished and checked on the Thor.
It follows booster_deploy's BoosterRobotPortal (pinned 7bb1462) closely:
  /low_state (booster_interface/LowState)  motor q / dq / tau_est in serial
                                           order (= Booster joint order), IMU
                                           rpy and gyro
  joint_ctrl (booster_interface/LowCmd)    per-motor q, kp, kd (serial order)
  booster_rpc_service                      mode changes: damping 0, walking 2,
                                           custom 3 (API 2000), status (2018)
Walking commands: the keyboard (run_step.py --keyboard-cmd), or the joystick,
read by booster_deploy's RemoteControlService (evdev gamepad, or the
/remote_controller_state topic) with its keyboard listener switched off so the
runner's keys are not stolen. Sticks give -1 .. 1; the runner scales them by
the step's limits. The joystick reader is only started when it is used.

Needs on the Thor: ROS 2 (rclpy), booster_interface (source
/opt/booster/BoosterRos2Interface/install/setup.bash, ROS_DOMAIN_ID=0), numpy,
onnxruntime, pyyaml. For the joystick only: booster_deploy (external/) and evdev.
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np

from core import robot_config as R
from core.walk_policy import quat_from_rpy

_MODES = {"damping": 0, "walking": 2, "custom": 3}
_API_CHANGE_MODE, _API_GET_STATUS = 2000, 2018


class RealBackend:
  name = "real"

  def __init__(self, use_joystick: bool = False):
    import rclpy
    from booster_interface.msg import LowCmd, LowState, MotorCmd
    from booster_interface.srv import RpcService
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    if not rclpy.ok():
      rclpy.init()
    self.rclpy = rclpy
    self._lock = threading.Lock()
    self._state: dict | None = None
    self._n_states = 0
    self._running = True

    # Publisher and RPC client.
    self.node = rclpy.create_node("sim2real_t2_cmd")
    self.pub = self.node.create_publisher(
      LowCmd, "joint_ctrl", QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
    )
    self.low_cmd = LowCmd()
    self.low_cmd.cmd_type = LowCmd.CMD_TYPE_SERIAL
    for _ in range(R.NUM_JOINTS):
      m = MotorCmd()
      m.q = m.dq = m.tau = m.kp = m.kd = m.weight = 0.0
      self.low_cmd.motor_cmd.append(m)
    self.RpcService = RpcService
    self.rpc = self.node.create_client(RpcService, "booster_rpc_service")

    # /low_state on its own thread.
    self.sub_node = rclpy.create_node("sim2real_t2_state")
    self.sub_node.create_subscription(
      LowState, "/low_state", self._on_low_state,
      QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST),
    )
    self.executor = SingleThreadedExecutor()
    self.executor.add_node(self.sub_node)
    self.spin_thread = threading.Thread(target=self._spin, daemon=True)
    self.spin_thread.start()

    self.joystick = self._make_joystick() if use_joystick else None
    if not use_joystick:
      self.joystick_name = "not used (keyboard commands)"
    self.mode = "walking"  # assumed: the robot stands in Booster's walking mode when we start
    self._next = time.perf_counter()

    t0 = time.time()
    while self._state is None and time.time() - t0 < 5.0:
      time.sleep(0.05)
    if self._state is None:
      raise RuntimeError("no /low_state message within 5 s - is the robot on and the ROS 2 domain right?")
    print(f"[real] /low_state is arriving; joystick: {self.joystick_name}")

  def _spin(self) -> None:
    while self._running and self.rclpy.ok():
      self.executor.spin_once(timeout_sec=0.1)

  def _on_low_state(self, msg) -> None:
    q = np.array([m.q for m in msg.motor_state_serial])
    dq = np.array([m.dq for m in msg.motor_state_serial])
    tau = np.array([m.tau_est for m in msg.motor_state_serial])
    rpy = np.array(msg.imu_state.rpy, dtype=float)
    gyro = np.array(msg.imu_state.gyro, dtype=float)
    with self._lock:
      self._state = {"q": q, "dq": dq, "tau": tau, "quat": quat_from_rpy(*rpy), "gyro": gyro, "rpy": rpy}
      self._n_states += 1

  def _make_joystick(self):
    import sys

    sys.path.insert(0, _booster_deploy_path())
    from booster_deploy.utils.remote_control_service import RemoteControlService

    class JoystickOnly(RemoteControlService):
      def _start_keyboard_thread(self):  # the runner owns the keyboard
        self._stdin_tty, self._old_termios = False, None

    js = JoystickOnly()
    self.joystick_name = getattr(getattr(js, "joystick", None), "name", None) or (
      "/remote_controller_state topic" if js.ros_node is not None else "none found"
    )
    return js

  # -- the same interface as the sim backend ------------------------------------

  def read_state(self) -> dict:
    with self._lock:
      return dict(self._state)

  def sticks(self) -> np.ndarray:
    """Joystick (vx, vy, yaw) in -1 .. 1."""
    js = self.joystick
    return np.array([js.get_vx_cmd(), js.get_vy_cmd(), js.get_vyaw_cmd()])

  def send(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
    for i, m in enumerate(self.low_cmd.motor_cmd):
      m.q, m.kp, m.kd = float(q[i]), float(kp[i]), float(kd[i])
    self.pub.publish(self.low_cmd)

  def prime_hold(self) -> None:
    """Hold the current pose with preparation gains; the motor controller keeps
    this command across the switch to custom mode (as booster_deploy does)."""
    self.send(self.read_state()["q"], R.PREPARE_KP, R.PREPARE_KD)
    time.sleep(0.1)

  def set_mode(self, mode: str) -> bool:
    name = {"booster_standing": "walking"}.get(mode, mode)
    want = _MODES[name]
    if not self.rpc.wait_for_service(timeout_sec=5.0):
      print("[real] booster_rpc_service is not available")
      return False
    for _ in range(20):
      ok, _ = self._call(_API_CHANGE_MODE, {"mode": want})
      if ok:
        ok2, status = self._call(_API_GET_STATUS)
        if ok2 and status is not None and int(status.get("current_mode", -1)) == want:
          self.mode = mode
          print(f"\n[real] robot mode: {name}")
          return True
      time.sleep(0.5)
    print(f"[real] could not switch to {name} mode")
    return False

  def _call(self, api_id: int, body: dict | None = None):
    from booster_interface.msg import BoosterApiReqMsg

    req = self.RpcService.Request()
    req.msg = BoosterApiReqMsg()
    req.msg.api_id = api_id
    req.msg.body = json.dumps(body) if body is not None else ""
    fut = self.rpc.call_async(req)
    self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=2.0)
    res = fut.result()
    if res is None or res.msg.status != 0:
      return False, None
    try:
      return True, json.loads(res.msg.body) if res.msg.body else None
    except json.JSONDecodeError:
      return True, None

  def wait_tick(self) -> bool:
    self._next += R.POLICY_DT
    while True:
      delay = self._next - time.perf_counter()
      if delay <= 0:
        break
      time.sleep(min(delay, 0.0005))
    if delay < -R.POLICY_DT:  # far behind (e.g. after a mode change): restart the clock
      self._next = time.perf_counter()
    return True

  def close(self) -> None:
    self._running = False
    if self.joystick is not None:
      try:
        self.joystick.close()
      except Exception:
        pass
    self.spin_thread.join(timeout=1.0)
    if self.rclpy.ok():
      self.rclpy.shutdown()

  def meta(self) -> dict:
    return {"target": "real", "joystick": self.joystick_name}


def _booster_deploy_path() -> str:
  import os

  here = os.path.dirname(os.path.abspath(__file__))
  return os.path.join(os.path.dirname(here), "external", "booster_deploy")
