"""Joint probe: move one waist / leg joint at a time, everything else held.

For the robot hanging in the gantry (feet off the ground), with the training
gains. For each of the 15 policy joints, in POLICY_JOINTS order:
  hold      1.0 s  at default                       -> steady offset
  step      1.5 s  default + AMP                    -> delay, rise, overshoot
  back      1.5 s  default                          -> same, other direction
  slow sine 4.0 s  AMP * sin(2 pi 0.5 t), 2 cycles   -> friction (sticking)
  fast sine 1.5 s  AMP/2 * sin(2 pi 2 t), 3 cycles   -> response at speed
  rest      1.0 s  default
10.5 s per joint, about 2 min 40 s in all. A pure function of time, like the
arm script; the log records which joint and segment each row belongs to.
"""

from __future__ import annotations

import numpy as np

from . import robot_config as R

AMP = 0.1  # rad
SEGMENTS = (  # (name, duration s)
  ("hold", 1.0),
  ("step", 1.5),
  ("back", 1.5),
  ("slow_sine", 4.0),
  ("fast_sine", 1.5),
  ("rest", 1.0),
)
SEG_NAMES = [s[0] for s in SEGMENTS]
PER_JOINT_S = sum(s[1] for s in SEGMENTS)
JOINT_IDS = list(R.POLICY_IDS)  # Booster-order indices of the 15 probed joints
TOTAL_S = PER_JOINT_S * len(JOINT_IDS)


class JointProbe:
  def __init__(self):
    self.t0: float | None = None
    self.total_s = TOTAL_S

  def start(self, now: float) -> None:
    self.t0 = now

  def at(self, now: float) -> tuple[np.ndarray, int, int]:
    """(31 targets, probed joint index in Booster order or -1, segment index or -1)."""
    q = R.DEFAULT_POS.copy()
    if self.t0 is None or now < self.t0:
      return q, -1, -1
    tau = now - self.t0
    k = int(tau // PER_JOINT_S)
    if k >= len(JOINT_IDS):
      return q, -1, -1
    j = JOINT_IDS[k]
    ts = tau - k * PER_JOINT_S
    for si, (name, dur) in enumerate(SEGMENTS):
      if ts < dur:
        if name == "step":
          q[j] += AMP
        elif name == "slow_sine":
          q[j] += AMP * np.sin(2 * np.pi * 0.5 * ts)
        elif name == "fast_sine":
          q[j] += 0.5 * AMP * np.sin(2 * np.pi * 2.0 * ts)
        return q, j, si
      ts -= dur
    return q, -1, -1

  def label(self, now: float) -> str:
    _, j, si = self.at(now)
    if j < 0:
      return "probe idle" if self.t0 is None or now < self.t0 else "probe finished"
    return f"probe {R.JOINT_NAMES[j]} {SEG_NAMES[si]}"
