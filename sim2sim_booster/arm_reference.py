"""Arm reference for sim-to-sim: a stand-in for MoveIt, matching training.

The policy reads 42 arm numbers every step: the 14 arm joint targets now, in
0.1 s and in 0.3 s, each minus the default arm pose (same order as training:
left arm 7, right arm 7, see t2_constants.ARM_JOINTS). This module produces
them as a pure function of time, so the previews are exact.

Modes
  still   arms hold the default pose
  random  like training: per arm, minimum-jerk moves of 1-3 s (slower if needed
          to stay under 1 rad/s) to random targets default + alpha*u*delta
          (delta = min(half the joint range, 1.5 rad), clamped to 90% of the
          range), each followed by a 0.5-3 s hold
  reach   scripted: both arms swing forward to a horizontal reach, hold, return,
          repeat (a repeatable test of the forward-reach load)

Differences from training: no self-collision guard, and every arm is active
(training kept 30% of robots' arms still).
"""

from __future__ import annotations

import numpy as np

PREVIEW_TIMES = (0.1, 0.3)


def min_jerk(s: np.ndarray | float) -> np.ndarray | float:
  s = np.clip(s, 0.0, 1.0)
  return s**3 * (10.0 - 15.0 * s + 6.0 * s * s)


class Segments:
  """Piecewise trajectory of one arm: a list of (t_start, duration, q_from, q_to)
  moves; between moves the arm holds the last target."""

  def __init__(self, q0: np.ndarray):
    self.q0 = q0.copy()
    self.moves: list[tuple[float, float, np.ndarray, np.ndarray]] = []

  def add(self, t_start: float, duration: float, q_to: np.ndarray) -> None:
    q_from = self.moves[-1][3] if self.moves else self.q0
    self.moves.append((t_start, duration, q_from.copy(), q_to.copy()))

  def at(self, t: float) -> np.ndarray:
    q = self.q0
    for t0, dur, qa, qb in self.moves:
      if t < t0:
        break
      q = qa + min_jerk((t - t0) / dur) * (qb - qa)
    return q


class ArmReference:
  def __init__(
    self,
    default_arm: np.ndarray,  # (14,)
    joint_range: np.ndarray,  # (14, 2) hard limits
    mode: str = "still",
    alpha: float = 0.6,
    duration: float = 600.0,
    seed: int = 0,
    start_time: float = 0.0,
  ):
    self.default = default_arm.astype(np.float64)
    self.mode = mode
    mid = joint_range.mean(-1)
    half = (joint_range[:, 1] - joint_range[:, 0]) / 2
    self.soft_lo, self.soft_hi = mid - 0.9 * half, mid + 0.9 * half
    self.delta = np.minimum(half, 1.5)
    self.arms = [Segments(self.default[:7]), Segments(self.default[7:])]
    rng = np.random.default_rng(seed)
    if mode == "random":
      for a, sl in enumerate((slice(0, 7), slice(7, 14))):
        t, q = start_time, self.default[sl].copy()
        while t < duration:
          u = rng.uniform(-1, 1, 7)
          target = np.clip(self.default[sl] + alpha * u * self.delta[sl], self.soft_lo[sl], self.soft_hi[sl])
          dur = max(rng.uniform(1.0, 3.0), 1.875 * np.abs(target - q).max() / 1.0)
          self.arms[a].add(t, dur, target)
          t += dur + rng.uniform(0.5, 3.0)
          q = target
    elif mode == "reach":
      # Shoulder pitch -1.3 rad puts the hand straight out in front (Tier 1, 03).
      for a, sl in enumerate((slice(0, 7), slice(7, 14))):
        reach = self.default[sl].copy()
        reach[0] = -1.3
        t = start_time
        while t < duration:
          self.arms[a].add(t, 2.0, reach)
          self.arms[a].add(t + 4.0, 2.0, self.default[sl])
          t += 8.0
    elif mode != "still":
      raise ValueError(f"unknown arm mode {mode!r}")

  def targets(self, t: float) -> np.ndarray:
    """Absolute arm joint targets (14,) at time t."""
    return np.concatenate([self.arms[0].at(t), self.arms[1].at(t)])

  def observation(self, t: float) -> np.ndarray:
    """The policy's 42 arm inputs: [now, +0.1 s, +0.3 s] minus default."""
    times = [t] + [t + dt for dt in PREVIEW_TIMES]
    return np.concatenate([self.targets(x) - self.default for x in times]).astype(np.float32)
