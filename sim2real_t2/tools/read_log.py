"""Summary and plots of one or more run logs (sim and real alike).

  python sim2real_t2/tools/read_log.py <run folder> [<run folder> ...]

Prints per run: phase times, trunk tilt, falls, joint tracking error and
torque use per joint group, policy output range, loop timing, and (sim only,
where the true trunk velocity is known) speed against command. Saves
summary.png in each run folder; with several runs, also overlay.png in the
first one, with the runs lined up at their takeover.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core import robot_config as R  # noqa: E402
from core.logger import load_run  # noqa: E402
from core.walk_policy import projected_gravity  # noqa: E402

PHASES = {0: "Booster standing", 1: "moving to our pose", 2: "policy", 3: "damping"}
GROUPS = {
  "waist": R.WAIST_JOINTS, "legs": R.LEFT_LEG_JOINTS + R.RIGHT_LEG_JOINTS,
  "arms": R.ARM_JOINTS, "head": R.HEAD_JOINTS,
}
FALL_TILT_DEG, FALL_HEIGHT = 70.0, 0.55


def ids(names):
  return [R.JOINT_NAMES.index(n) for n in names]


def tilt_deg(quat: np.ndarray) -> np.ndarray:
  g = np.stack([projected_gravity(q) for q in quat])
  return np.degrees(np.arccos(np.clip(-g[:, 2], -1, 1)))


def body_velocity(quat: np.ndarray, v_w: np.ndarray) -> np.ndarray:
  """World linear velocity -> trunk frame (x forward, y left)."""
  out = np.zeros_like(v_w)
  for i, (q, v) in enumerate(zip(quat, v_w)):
    w, x, y, z = q
    rot = np.array([
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    out[i] = rot.T @ v
  return out


def summarize(folder: str) -> dict:
  meta, c = load_run(folder)
  t, phase = c["t"], c["phase"]
  tilt = tilt_deg(c["quat"])
  pol = phase == 2
  print(f"\n=== {os.path.basename(folder)}")
  print(f"  {meta.get('target')} | step {meta.get('step')} | policy {meta.get('policy')} "
        f"(sha {meta.get('onnx_sha256')}) | model {meta.get('model', '-')} | commands {meta.get('command_source')}")
  for p, name in PHASES.items():
    m = phase == p
    if m.any():
      print(f"  {name:<20} {t[m][0]:7.1f} - {t[m][-1]:7.1f} s ({m.sum() * R.POLICY_DT:6.1f} s)")
  if not pol.any():
    print("  the policy never ran")
    return {"meta": meta, "c": c, "tilt": tilt}

  t_pol = t[pol][0]
  fell = (tilt > FALL_TILT_DEG) & pol
  if "root_pos" in c:
    fell |= (c["root_pos"][:, 2] < FALL_HEIGHT) & pol
  print(f"  fall: {'YES at %.1f s' % t[fell][0] if fell.any() else 'no'}")
  print(f"  trunk tilt (policy): mean {tilt[pol].mean():.1f}, max {tilt[pol].max():.1f} deg")
  if "root_pos" in c:
    p = c["root_pos"][pol]
    print(f"  trunk height (policy): min {p[:, 2].min():.3f} m; horizontal travel {np.linalg.norm(p[-1, :2] - p[0, :2]):.2f} m")

  err = np.abs(c["q_target"] - c["q"])[pol]
  tau_frac = np.abs(c["tau"])[pol] / R.EFFORT
  print("  joint group      |target - q| mean / max (rad)   |torque| / limit  mean / max   time > 90%")
  for g, names in GROUPS.items():
    j = ids(names)
    print(f"    {g:<6}         {err[:, j].mean():.3f} / {err[:, j].max():.3f}"
          f"                    {tau_frac[:, j].mean():.2f} / {tau_frac[:, j].max():.2f}"
          f"          {(tau_frac[:, j] > 0.9).any(1).mean() * 100:5.1f} %")
  worst = np.argsort(-tau_frac.max(0))[:3]
  print("  highest torque: " + ", ".join(f"{R.JOINT_NAMES[i]} {tau_frac[:, i].max():.2f}" for i in worst))
  a = c["action"][pol]
  print(f"  policy outputs: |mean| {np.abs(a).mean():.2f}, max {np.abs(a).max():.2f}")
  dt = np.diff(t) * 1000
  print(f"  loop: period mean {dt.mean():.1f} ms, max {dt.max():.1f} ms; inference mean {c['infer_ms'][pol].mean():.2f} "
        f"ms, max {c['infer_ms'][pol].max():.2f} ms; loop work max {c['loop_ms'].max():.1f} ms")

  if "root_vel_w" in c:
    v = body_velocity(c["quat"], c["root_vel_w"])
    yaw_rate = c["gyro"][:, 2]
    cmd = c["command"]
    moving = pol & (np.abs(cmd).sum(1) > 0.05)
    if moving.any():
      e = np.abs(np.stack([v[:, 0], v[:, 1], yaw_rate], 1) - cmd)[moving]
      print(f"  speed vs command while commanded (sim truth): |err| vx {e[:, 0].mean():.2f}, vy {e[:, 1].mean():.2f} "
            f"m/s, yaw {e[:, 2].mean():.2f} rad/s")
  return {"meta": meta, "c": c, "tilt": tilt, "t_pol": t_pol}


def plot(runs: list[dict], path: str) -> None:
  try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
  except ImportError:
    print("  (matplotlib not installed: no plots)")
    return
  fig, ax = plt.subplots(5, 1, figsize=(12, 13), sharex=True)
  for r in runs:
    c, meta = r["c"], r["meta"]
    t0 = r.get("t_pol", 0.0) if len(runs) > 1 else 0.0
    t = c["t"] - t0
    lab = f"{meta.get('target')} {meta.get('policy')} {meta.get('model', '')}".strip()
    ax[0].plot(t, r["tilt"], label=lab)
    err = np.abs(c["q_target"] - c["q"])
    ax[1].plot(t, err[:, ids(GROUPS["legs"])].mean(1), label=lab)
    ax[2].plot(t, (np.abs(c["tau"]) / R.EFFORT)[:, ids(GROUPS["legs"] + GROUPS["waist"])].max(1), label=lab)
    ax[3].plot(t, c["command"][:, 0], "--", label=f"{lab} vx cmd")
    if "root_vel_w" in c:
      ax[3].plot(t, body_velocity(c["quat"], c["root_vel_w"])[:, 0], label=f"{lab} vx")
    ax[4].plot(t, c["phase"], label=lab)
  ax[0].set_ylabel("trunk tilt (deg)")
  ax[1].set_ylabel("legs |target - q|\nmean (rad)")
  ax[2].set_ylabel("legs+waist max\n|torque| / limit")
  ax[3].set_ylabel("vx (m/s)")
  ax[4].set_ylabel("phase")
  ax[4].set_yticks(list(PHASES), list(PHASES.values()))
  ax[4].set_xlabel("time since takeover (s)" if len(runs) > 1 else "time (s)")
  for a in ax:
    a.grid(alpha=0.3)
    a.legend(fontsize=7, loc="upper right")
  fig.tight_layout()
  fig.savefig(path, dpi=90)
  plt.close(fig)
  print(f"  plot: {path}")


def main() -> None:
  folders = [f.rstrip("/") for f in sys.argv[1:]]
  if not folders:
    raise SystemExit(__doc__)
  runs = [summarize(f) for f in folders]
  for f, r in zip(folders, runs):
    plot([r], os.path.join(f, "summary.png"))
  if len(runs) > 1:
    plot(runs, os.path.join(folders[0], "overlay.png"))


if __name__ == "__main__":
  main()
