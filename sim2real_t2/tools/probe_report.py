"""Joint probe report: one row per probed joint, real against sim.

  python sim2real_t2/tools/probe_report.py <probe run>                  # one run
  python sim2real_t2/tools/probe_report.py <real probe run> <sim probe run>

Per joint (segments from core/probe.py):
  offset    mean (target - q) while holding the default pose        rad
  hold tau  mean torque while holding                                Nm
  delay     time until q has moved 10% of the step                  ms (step up / back, mean)
  rise      10% -> 90% of the step                                  ms
  over      overshoot past the step                                 % of the step
  slow amp  q amplitude / target amplitude at 0.5 Hz                (1 = follows fully)
  slow lag  phase lag at 0.5 Hz                                     ms
  stick     share of the slow sine where q stands still while the target moves
  fast amp, fast lag   the same at 2 Hz
Then left against right for the leg joints.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core import probe as P  # noqa: E402
from core import robot_config as R  # noqa: E402
from core.logger import load_run  # noqa: E402

DT = R.POLICY_DT
SHORT = {
  "waist_pitch_joint": "waist_pitch", "waist_roll_joint": "waist_roll", "waist_yaw_joint": "waist_yaw",
}


def short(name: str) -> str:
  return SHORT.get(name, name.replace("_joint", "").replace("left_", "L_").replace("right_", "R_"))


def step_metrics(t, tgt, q, q_start, q_end):
  amp = q_end - q_start
  if abs(amp) < 1e-6:
    return np.nan, np.nan, np.nan
  prog = (q - q_start) / amp
  t = t - t[0]
  i10 = np.argmax(prog >= 0.1) if (prog >= 0.1).any() else None
  i90 = np.argmax(prog >= 0.9) if (prog >= 0.9).any() else None
  delay = t[i10] * 1000 if i10 is not None else np.nan
  rise = (t[i90] - t[i10]) * 1000 if (i10 is not None and i90 is not None) else np.nan
  over = max(0.0, (prog.max() - 1.0) * 100)
  return delay, rise, over


def sine_fit(t, x, f):
  """Amplitude and phase of x at frequency f (least squares, mean removed)."""
  w = 2 * np.pi * f
  A = np.stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)], 1)
  a, b, _ = np.linalg.lstsq(A, x, rcond=None)[0]
  return np.hypot(a, b), np.arctan2(b, a)


def analyse(folder: str) -> tuple[dict, dict]:
  meta, c = load_run(folder)
  if "probe_joint" not in c:
    raise SystemExit(f"{folder}: no probe data (not a joint probe run)")
  t, pj, ps = c["t"], c["probe_joint"], c["probe_seg"]
  out = {}
  for j in P.JOINT_IDS:
    seg = lambda name: (pj == j) & (ps == P.SEG_NAMES.index(name))  # noqa: E731
    r = {}
    h = seg("hold")
    if h.sum() < 5:
      continue
    hq = h.copy()
    hq[np.where(h)[0][: int(0.3 / DT)]] = False  # skip the first 0.3 s
    r["offset"] = (c["q_target"][hq, j] - c["q"][hq, j]).mean()
    r["hold_tau"] = c["tau"][hq, j].mean()
    q0 = c["q"][hq, j].mean()
    m = []
    for name, sgn in (("step", 1.0), ("back", -1.0)):
      s = seg(name)
      start = q0 if name == "step" else q0 + P.AMP
      m.append(step_metrics(t[s], c["q_target"][s, j], c["q"][s, j], start, start + sgn * P.AMP))
    m = np.array(m)
    r["delay"], r["rise"], r["over"] = np.nanmean(m, 0)
    for name, f in (("slow_sine", 0.5), ("fast_sine", 2.0)):
      s = seg(name)
      ts = t[s] - t[s][0]
      at, pt = sine_fit(ts, c["q_target"][s, j], f)
      aq, pq = sine_fit(ts, c["q"][s, j], f)
      lag = ((pt - pq + np.pi) % (2 * np.pi) - np.pi) / (2 * np.pi * f) * 1000
      key = "slow" if f < 1 else "fast"
      r[f"{key}_amp"], r[f"{key}_lag"] = aq / at, lag
      if key == "slow":
        dtgt = np.abs(np.gradient(c["q_target"][s, j], DT))
        moving = dtgt > 0.05
        r["stick"] = (np.abs(c["dq"][s, j])[moving] < 0.02).mean() if moving.any() else np.nan
    out[j] = r
  return meta, out


COLS = [("offset", "{:+.3f}"), ("hold_tau", "{:+.1f}"), ("delay", "{:.0f}"), ("rise", "{:.0f}"), ("over", "{:.0f}"),
        ("slow_amp", "{:.2f}"), ("slow_lag", "{:.0f}"), ("stick", "{:.2f}"), ("fast_amp", "{:.2f}"), ("fast_lag", "{:.0f}")]


def fmt(r, k, f):
  v = r.get(k, np.nan)
  return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)


def main() -> None:
  folders = [f.rstrip("/") for f in sys.argv[1:]]
  if not folders:
    raise SystemExit(__doc__)
  runs = [analyse(f) for f in folders]
  labels = [m.get("target", "?") for m, _ in runs]
  head = "joint        " + "".join(f"{k:>9s}" for k, _ in COLS)
  print(f"\nunits: offset rad, hold_tau Nm, delay/rise/lag ms, over %; runs: {', '.join(f'{l}={os.path.basename(f)}' for l, f in zip(labels, folders))}")
  print(head)
  for j in P.JOINT_IDS:
    for (meta, res), lab in zip(runs, labels):
      if j not in res:
        continue
      print(f"{short(R.JOINT_NAMES[j]):10s} {lab[:4]:4s}" + "".join(f"{fmt(res[j], k, f):>9s}" for k, f in COLS))
    if len(runs) > 1:
      print()
  # Left against right, first run.
  meta, res = runs[0]
  print(f"\nleft against right ({labels[0]}):")
  print("joint        " + "".join(f"{k:>9s}" for k, _ in COLS))
  for jl in [R.JOINT_NAMES.index(n) for n in R.LEFT_LEG_JOINTS]:
    jr = R.JOINT_NAMES.index(R.JOINT_NAMES[jl].replace("left_", "right_"))
    for j in (jl, jr):
      if j in res:
        print(f"{short(R.JOINT_NAMES[j]):14s}" + "".join(f"{fmt(res[j], k, f):>9s}" for k, f in COLS))


if __name__ == "__main__":
  main()
