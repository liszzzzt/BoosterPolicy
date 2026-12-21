"""Sim target: plain MuJoCo, standing in for the robot.

What the runner sees is the same as on the robot: 31 joint angles,
velocities and torques in Booster order, the IMU (orientation and gyro), and
a joint command (target, kp, kd per joint) held for 20 ms. The PD law runs
every 2 ms physics step, clipped to the torque limits, like the motor drivers.

Robot modes, as stand-ins for Booster's:
  booster_standing   hold Booster's official standing pose with Booster's
                     preparation gains (the robot starts here)
  custom             the runner's joint commands
  damping            kp 0, preparation kd (the robot sinks, as in the gantry)

hang=True (probe steps): the trunk is held 0.35 m higher than standing, so the
feet are off the ground, as the robot hanging in the gantry.

Extra truth for the log (not available on the robot): trunk position and
velocity in the world.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from core import robot_config as R

from . import models

PHYSICS_DT = 0.002
DECIMATION = int(round(R.POLICY_DT / PHYSICS_DT))  # 10


class SimBackend:
  name = "sim"

  def __init__(self, model: str = "a", viewer: bool = False, realtime: bool = True, hang: bool = False):
    path = models.model_path(model)
    self.m = mujoco.MjModel.from_xml_path(path)
    models.check_joint_order(self.m)
    self.m.opt.timestep = PHYSICS_DT
    self.d = mujoco.MjData(self.m)
    height = models.standing_height(self.m, R.OFFICIAL_POS)
    self.hang = hang
    self.d.qpos[:3] = (0.0, 0.0, height + (0.35 if hang else 0.0))
    self.d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    self.d.qpos[7:] = R.OFFICIAL_POS
    mujoco.mj_forward(self.m, self.d)
    self.root_hold = self.d.qpos[:7].copy()
    self.model_name, self.model_path = model, path
    self.realtime = realtime
    self.mode = "booster_standing"
    self.cmd_q, self.cmd_kp, self.cmd_kd = R.OFFICIAL_POS.copy(), R.PREPARE_KP.copy(), R.PREPARE_KD.copy()
    self.viewer = None
    if viewer:
      from mujoco import viewer as mj_viewer

      self.viewer = mj_viewer.launch_passive(self.m, self.d, show_left_ui=False, show_right_ui=False)
      self.viewer.cam.elevation = -15
      self.viewer.cam.distance = 3.0
    self._next = time.perf_counter()
    print(f"[sim] model ({model}) {path}\n[sim] start: Booster standing pose, trunk at {self.d.qpos[2]:.3f} m"
          + (" (hanging, feet off the ground)" if hang else ""))

  # -- the same interface as the real backend --------------------------------------

  def read_state(self) -> dict:
    d = self.d
    return {
      "q": d.qpos[7:].copy(),
      "dq": d.qvel[6:].copy(),
      "tau": d.qfrc_actuator[6:].copy(),
      "quat": d.qpos[3:7].copy(),
      "gyro": d.qvel[3:6].copy(),  # free joint angular velocity is in the trunk frame
      "root_pos": d.qpos[:3].copy(),
      "root_vel_w": d.qvel[:3].copy(),
    }

  def send(self, q: np.ndarray, kp: np.ndarray, kd: np.ndarray) -> None:
    self.cmd_q, self.cmd_kp, self.cmd_kd = q.copy(), kp.copy(), kd.copy()

  def set_mode(self, mode: str) -> bool:
    self.mode = mode
    if mode == "damping":
      self.send(self.d.qpos[7:], np.zeros(R.NUM_JOINTS), R.PREPARE_KD)
    elif mode == "booster_standing":
      self.send(R.OFFICIAL_POS, R.PREPARE_KP, R.PREPARE_KD)
    print(f"\n[sim] robot mode: {mode}")
    return True

  def prime_hold(self) -> None:
    """Hold the current pose with preparation gains (sent just before custom mode)."""
    self.send(self.d.qpos[7:], R.PREPARE_KP, R.PREPARE_KD)

  def wait_tick(self) -> bool:
    """Advance 20 ms; in real time when asked. False when the viewer is closed."""
    for _ in range(DECIMATION):
      q, dq = self.d.qpos[7:], self.d.qvel[6:]
      tau = self.cmd_kp * (self.cmd_q - q) - self.cmd_kd * dq
      self.d.ctrl[:] = np.clip(tau, -R.EFFORT, R.EFFORT)
      mujoco.mj_step(self.m, self.d)
      if self.hang:  # trunk held in place (gantry)
        self.d.qpos[:7] = self.root_hold
        self.d.qvel[:6] = 0.0
    if self.viewer is not None:
      if not self.viewer.is_running():
        return False
      self.viewer.cam.lookat[:] = self.d.qpos[:3]
      self.viewer.sync()
    if self.realtime:
      self._next += R.POLICY_DT
      delay = self._next - time.perf_counter()
      if delay > 0:
        time.sleep(delay)
      else:
        self._next = time.perf_counter()
    return True

  def close(self) -> None:
    if self.viewer is not None:
      self.viewer.close()

  def meta(self) -> dict:
    return {"target": "sim", "model": self.model_name, "model_path": self.model_path, "hang": self.hang}
