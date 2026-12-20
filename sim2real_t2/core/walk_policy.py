"""The walking policy, framework-free: numpy + onnxruntime.

Inputs (128), exactly as the mjlab actor saw them in training:
   0-2    gyro (trunk angular velocity, trunk frame)          rad/s
   3-5    projected gravity (gravity direction, trunk frame)  unit vector
   6-36   31 joint angles minus the default pose, Booster order
  37-67   31 joint velocities, Booster order                  rad/s
  68-82   the policy's previous 15 outputs
  83-85   velocity command (vx, vy, yaw rate), trunk frame
  86-127  arm reference: 14 arm targets now, +0.1 s, +0.3 s, minus default
No clipping and no history (training used neither).

Outputs (15) -> targets for waist and legs: default + ACTION_SCALE * output.
The caller adds the arm targets (arm script, later MoveIt) and the head
(default), and sends all 31 with the training KP / KD.
"""

from __future__ import annotations

import hashlib

import numpy as np

from . import robot_config as R


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
  """World gravity direction (0, 0, -1) in the trunk frame."""
  w, x, y, z = quat_wxyz
  # Third row of the rotation matrix (world z axis in body frame), negated.
  return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
  """(w, x, y, z) from roll-pitch-yaw, extrinsic XYZ (as booster_deploy reads the IMU)."""
  cr, sr = np.cos(roll / 2), np.sin(roll / 2)
  cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
  cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
  return np.array([
    cr * cp * cy + sr * sp * sy,
    sr * cp * cy - cr * sp * sy,
    cr * sp * cy + sr * cp * sy,
    cr * cp * sy - sr * sp * cy,
  ])


def file_sha256(path: str) -> str:
  with open(path, "rb") as f:
    return hashlib.sha256(f.read()).hexdigest()[:16]


class WalkPolicy:
  def __init__(self, onnx_path: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # a 128-512-256-128 MLP: one thread is fastest
    self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
    inp = self.session.get_inputs()[0]
    out = self.session.get_outputs()[0]
    self.input_name = inp.name
    assert inp.shape[-1] == R.NUM_OBS, f"policy expects {inp.shape[-1]} inputs, not {R.NUM_OBS}"
    assert out.shape[-1] == R.NUM_ACTIONS, f"policy gives {out.shape[-1]} outputs, not {R.NUM_ACTIONS}"
    self.path = onnx_path
    self.sha256 = file_sha256(onnx_path)
    self.last_action = np.zeros(R.NUM_ACTIONS, np.float32)

  def reset(self) -> None:
    self.last_action[:] = 0.0

  def observation(self, gyro, quat_wxyz, q, dq, command, arm_obs) -> np.ndarray:
    return np.concatenate([
      gyro,
      projected_gravity(quat_wxyz),
      q - R.DEFAULT_POS,
      dq,
      self.last_action,
      command,
      arm_obs,
    ]).astype(np.float32)

  def step(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One inference. Returns (15 outputs, 15 waist/leg targets)."""
    action = self.session.run(None, {self.input_name: obs.reshape(1, -1)})[0].reshape(-1).astype(np.float32)
    self.last_action = action.copy()
    return action, R.DEFAULT_POS[R.POLICY_IDS] + R.ACTION_SCALE * action
