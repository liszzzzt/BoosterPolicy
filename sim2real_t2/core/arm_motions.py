"""Scripted arm motions for the standing and walking tests.

Each motion is a list of left-arm waypoints (absolute joint targets in
LEFT_ARM_JOINTS order); the right arm mirrors it. A motion runs:
  default -> waypoint 1 -> ... -> waypoint N -> default
with a minimum-jerk move into each pose (MOVE_S, made longer when needed so
no joint goes faster than MAX_SPEED, the limit the policies were trained
with), HOLD_S at each waypoint and
REST_S at default after the return. Each motion plays once with the left
arm, then the right arm, then both.

The script is a pure function of time since it started, so the +0.1 s and
+0.3 s previews the policy reads are exact.

Sets, picked by the policy name (run3 if the name has no set of its own):
  run5  run 4's motions inside run 5's trained range (t2_constants
        RUN5_ARM_RANGES): the overhead reach becomes a forward reach at
        shoulder height.
  run4  full size, the kitchen poses run 4 was trained on (t2_constants
        KITCHEN_ARM_POSES; checked on the model: no arm-body contact).
  run3  reduced to what run 3 was trained on (shoulder pitch -0.70 .. +1.10,
        sideways lift about 50 deg, elbow yaw -1.13 .. -0.105). In sim (21 Dec)
        run 3 swayed more with the full set and fell at the overhead reach.
"""

from __future__ import annotations

import numpy as np

from . import robot_config as R

MOVE_S, HOLD_S, REST_S = 2.5, 3.0, 3.0
MAX_SPEED = 1.0  # rad/s, peak joint speed (training: arm reference max_joint_speed)
REPEATS = 1
PREVIEW_S = (0.1, 0.3)
MIRROR = np.array([1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0])  # left -> right arm

# Left arm: shoulder pitch, shoulder roll, elbow pitch, elbow yaw (bend), wrist pitch, yaw, roll.
MOTIONS = {
  "run4": {
    1: ("forward pick-up", [(-1.0, -1.3, 0.0, -1.2, 0.0, 0.0, 0.0)]),
    2: ("lift away from the body", [(0.2, -0.2, 0.0, -0.5, 0.0, 0.0, 0.0)]),
    3: ("backward 45 deg", [(1.0, -1.3, 0.0, -0.5, 0.0, 0.0, 0.0)]),
    4: ("high reach", [(-2.5, -1.3, 0.0, -0.3, 0.0, 0.0, 0.0)]),
    5: ("carry across", [(-1.0, -1.3, 0.0, -1.2, 0.0, 0.0, 0.0), (-1.2, -0.5, 0.0, -1.0, 0.0, 0.0, 0.0)]),
  },
  "run5": {
    1: ("forward pick-up", [(-1.0, -1.3, 0.0, -1.2, 0.0, 0.0, 0.0)]),
    2: ("lift away from the body", [(0.2, -0.2, 0.0, -0.5, 0.0, 0.0, 0.0)]),
    3: ("backward 45 deg", [(1.0, -1.3, 0.0, -0.5, 0.0, 0.0, 0.0)]),
    4: ("reach forward, shoulder height", [(-1.2, -1.3, 0.0, -0.15, 0.0, 0.0, 0.0)]),
    5: ("carry across", [(-1.0, -1.3, 0.0, -1.2, 0.0, 0.0, 0.0), (-1.0, -0.5, 0.0, -1.0, 0.0, 0.0, 0.0)]),
  },
  "run3": {
    1: ("forward pick-up", [(-0.7, -1.3, 0.0, -1.0, 0.0, 0.0, 0.0)]),
    2: ("lift away from the body", [(0.2, -0.5, 0.0, -0.5, 0.0, 0.0, 0.0)]),
    3: ("backward 45 deg", [(1.0, -1.3, 0.0, -0.5, 0.0, 0.0, 0.0)]),
    4: ("high reach", [(-0.7, -1.0, 0.0, -0.15, 0.0, 0.0, 0.0)]),  # elbow nearly straight (soft limit -0.105)
    5: ("carry across", [(-0.7, -1.3, 0.0, -1.0, 0.0, 0.0, 0.0), (-0.7, -0.8, 0.0, -1.0, 0.0, 0.0, 0.0)]),
  },
}

DEFAULT_LEFT = R.DEFAULT_POS[R.ARM_IDS][:7]
DEFAULT_ARMS = R.DEFAULT_POS[R.ARM_IDS]


def _min_jerk(s: float) -> float:
  s = min(max(s, 0.0), 1.0)
  return s**3 * (10 - 15 * s + 6 * s * s)


class ArmScript:
  """Arm targets (14, Booster order) as a function of time since start()."""

  def __init__(self, motion_set: str, motion_ids: list[int]):
    self.segments: list[tuple[float, np.ndarray, np.ndarray, str]] = []  # (duration, from, to, label)
    for mid in motion_ids:
      name, waypoints = MOTIONS[motion_set][mid]
      for side in ("left", "right", "both"):
        for rep in range(REPEATS):
          label = f"motion {mid} {name}, {side}"
          poses = [DEFAULT_ARMS] + [self._both(np.array(w), side) for w in waypoints] + [DEFAULT_ARMS]
          for a, b in zip(poses[:-1], poses[1:]):
            # Peak speed of a minimum-jerk move is 1.875 * distance / time.
            move = max(MOVE_S, 1.875 * float(np.abs(b - a).max()) / MAX_SPEED)
            self.segments.append((move, a, b, label))
            hold = REST_S if b is DEFAULT_ARMS else HOLD_S
            self.segments.append((hold, b, b, label))
    self.total_s = sum(s[0] for s in self.segments)
    self.t0: float | None = None

  @staticmethod
  def _both(left: np.ndarray, side: str) -> np.ndarray:
    arms = DEFAULT_ARMS.copy()
    if side in ("left", "both"):
      arms[:7] = left
    if side in ("right", "both"):
      arms[7:] = left * MIRROR
    return arms

  def start(self, now: float) -> None:
    self.t0 = now

  def _at(self, t: float) -> tuple[np.ndarray, str]:
    if self.t0 is None or t < self.t0:
      return DEFAULT_ARMS, "arms at default"
    tau = t - self.t0
    for dur, a, b, label in self.segments:
      if tau < dur:
        return a + _min_jerk(tau / dur) * (b - a), label
      tau -= dur
    return DEFAULT_ARMS, "arm script finished"

  def targets(self, t: float) -> np.ndarray:
    return self._at(t)[0]

  def label(self, t: float) -> str:
    return self._at(t)[1]

  def observation(self, t: float) -> np.ndarray:
    """42 values: targets now, +0.1 s, +0.3 s, minus default."""
    return np.concatenate([self.targets(t + dt) - DEFAULT_ARMS for dt in (0.0,) + PREVIEW_S])


class NoArms(ArmScript):
  def __init__(self):
    self.segments, self.total_s, self.t0 = [], 0.0, None
