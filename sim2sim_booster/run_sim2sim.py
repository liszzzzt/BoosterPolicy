"""Sim-to-sim test of the T2 walking policy in booster_deploy's MuJoCo controller.

Usage (from the BoosterPolicy folder, after sim2sim_booster/setup.sh):
  python sim2sim_booster/run_sim2sim.py --model a                 # training model, scripted test
  python sim2sim_booster/run_sim2sim.py --model b --arms random   # official model, arms moving
  python sim2sim_booster/run_sim2sim.py --model a --viewer        # watch it (needs a working OpenGL window)
  python sim2sim_booster/run_sim2sim.py --model b --interactive   # booster_deploy's own loop: type "vx vy yaw"

Scripted test (commands in the trunk frame):
   stand 10 s | forward 0.5 m/s 5 s | stop 3 s | turn left 0.5 rad/s 5 s | stop 3 s |
   left 0.3 m/s 5 s | stop 3 s | backward 0.3 m/s 5 s | stop 3 s | forward 1.0 m/s 5 s | stop 5 s
Per phase it reports: fall, trunk drift and max tilt (standing), commanded vs
actual speed (walking, first second skipped), extra steps and foot placement
at the end of each stop.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import models  # noqa: E402

PHASES = [  # (name, seconds, vx, vy, yaw)
  ("stand", 10.0, 0.0, 0.0, 0.0),
  ("forward 0.5", 5.0, 0.5, 0.0, 0.0),
  ("stop", 3.0, 0.0, 0.0, 0.0),
  ("turn left 0.5", 5.0, 0.0, 0.0, 0.5),
  ("stop", 3.0, 0.0, 0.0, 0.0),
  ("left 0.3", 5.0, 0.0, 0.3, 0.0),
  ("stop", 3.0, 0.0, 0.0, 0.0),
  ("backward 0.3", 5.0, -0.3, 0.0, 0.0),
  ("stop", 3.0, 0.0, 0.0, 0.0),
  ("forward 1.0", 5.0, 1.0, 0.0, 0.0),
  ("stop", 5.0, 0.0, 0.0, 0.0),
]
FALL_HEIGHT = 0.55
FALL_TILT_DEG = 70.0
STEP_MIN_AIR, STEP_MIN_LIFT = 0.05, 0.01
STOP_OFFSET, STOP_YAW_DEG = 0.03, 5.0


def newest_onnx() -> str:
  files = sorted(glob.glob(os.path.join(ROOT, "logs", "rsl_rl", "t2_velocity", "*", "*.onnx")), key=os.path.getmtime)
  if not files:
    raise SystemExit("no ONNX file under logs/rsl_rl/t2_velocity - pass --onnx")
  return files[-1]


def yaw_of(quat_wxyz: np.ndarray) -> float:
  w, x, y, z = quat_wxyz
  return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tilt_deg(quat_wxyz: np.ndarray) -> float:
  w, x, y, z = quat_wxyz
  return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))


class Probe:
  """Reads what the scripted test measures from the MuJoCo state."""

  def __init__(self, ctrl):
    import mujoco

    from mjlab_t2 import t2_constants as C

    self.m, self.d = ctrl.mj_model, ctrl.mj_data
    self.mj = mujoco
    self.floor = self.m.geom("floor").id
    self.foot_geom = [self.m.geom(C.FOOT_GEOMS[s]).id for s in ("left", "right")]
    self.foot_body = [self.m.body(C.FOOT_BODIES[s]).id for s in ("left", "right")]
    d0 = mujoco.MjData(self.m)
    d0.qpos[:] = self.d.qpos
    mujoco.mj_kinematics(self.m, d0)
    self.w0 = abs(d0.xpos[self.foot_body[0]][1] - d0.xpos[self.foot_body[1]][1])
    self.foot_z0 = [d0.xpos[b][2] for b in self.foot_body]
    self.air_t = np.zeros(2)
    self.air_h = np.zeros(2)
    self.prev_contact = np.ones(2, bool)

  def trunk(self):
    q = self.d.qpos
    return q[:3].copy(), q[3:7].copy()

  def body_velocity(self) -> np.ndarray:
    """(vx, vy, yaw rate) in the trunk frame."""
    quat = self.d.qpos[3:7]
    R = np.zeros(9)
    self.mj.mju_quat2Mat(R, quat)
    v_body = R.reshape(3, 3).T @ self.d.qvel[:3]
    return np.array([v_body[0], v_body[1], self.d.qvel[5]])

  def contacts(self) -> np.ndarray:
    c = np.zeros(2, bool)
    for i in range(self.d.ncon):
      g1, g2 = self.d.contact[i].geom1, self.d.contact[i].geom2
      for k, g in enumerate(self.foot_geom):
        if (g1 == g and g2 == self.floor) or (g2 == g and g1 == self.floor):
          c[k] = True
    return c

  def count_steps(self, dt: float) -> int:
    """Touchdowns after >= 0.05 s in the air and >= 1 cm lift (as in eval)."""
    c = self.contacts()
    h = np.array([self.d.xpos[b][2] - z0 for b, z0 in zip(self.foot_body, self.foot_z0)])
    self.air_t = np.where(c, self.air_t, self.air_t + dt)
    self.air_h = np.where(c, self.air_h, np.maximum(self.air_h, h))
    steps = int((c & ~self.prev_contact & (self.air_t >= STEP_MIN_AIR) & (self.air_h >= STEP_MIN_LIFT)).sum())
    self.air_t = np.where(c, 0.0, self.air_t)
    self.air_h = np.where(c, 0.0, self.air_h)
    self.prev_contact = c
    return steps

  def feet(self):
    """Front-back offset, spacing error (vs default) and yaw difference of the feet."""
    _, quat = self.trunk()
    yaw = yaw_of(quat)
    p = [self.d.xpos[b] for b in self.foot_body]
    dw = p[0] - p[1]
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = c * dw[0] + s * dw[1], -s * dw[0] + c * dw[1]
    fyaw = [yaw_of(self.d.xquat[b]) for b in self.foot_body]
    dpsi = math.degrees(math.atan2(math.sin(fyaw[0] - fyaw[1]), math.cos(fyaw[0] - fyaw[1])))
    return dx, abs(dy) - self.w0, dpsi


def build_controller(args):
  import mujoco

  from mjlab_t2 import t2_constants as C

  from t2_task import make_task_cfg

  path = models.model_path(args.model)
  m = mujoco.MjModel.from_xml_path(path)
  models.check_joint_order(m)
  default = np.array([C.DEFAULT_JOINT_POS[j] for j in C.JOINT_NAMES])
  height = models.standing_height(m, default)
  cfg = make_task_cfg(args.onnx, path, height, decimation=args.decimation,
                      arm_mode=args.arms, arm_alpha=args.alpha, arm_seed=args.seed)
  from booster_deploy.controllers.mujoco_controller import MujocoController

  ctrl = MujocoController(cfg)
  print(f"Model ({args.model}): {path}\n  standing height {height:.3f} m, physics dt "
        f"{cfg.mujoco.physics_dt * 1000:.1f} ms, policy dt {cfg.policy_dt * 1000:.0f} ms")
  return ctrl, cfg


def scripted(args):
  ctrl, cfg = build_controller(args)
  ctrl.update_vel_command = lambda: None  # commands come from the script, not stdin
  probe = Probe(ctrl)
  dt = cfg.policy_dt
  viewer = None
  if args.viewer:
    import mujoco.viewer

    viewer = mujoco.viewer.launch_passive(ctrl.mj_model, ctrl.mj_data)
  ctrl.update_state()
  ctrl.start()
  rows, fell_at = [], None
  t_total = 0.0
  for name, secs, vx, vy, wz in PHASES:
    cmd = ctrl.vel_command
    cmd.lin_vel_x, cmd.lin_vel_y, cmd.ang_vel_yaw = vx, vy, wz
    p0, _ = probe.trunk()
    vel, tilt_max, steps = [], 0.0, 0
    n = int(round(secs / dt))
    for k in range(n):
      t0 = time.perf_counter()
      ctrl.update_state()
      targets = ctrl.policy_step()
      if not ctrl.is_running:
        fell_at = fell_at or f"{name} (policy stopped: tilt)"
        break
      ctrl.ctrl_step(targets)
      t_total += dt
      pos, quat = probe.trunk()
      tilt_max = max(tilt_max, tilt_deg(quat))
      if pos[2] < FALL_HEIGHT or tilt_deg(quat) > FALL_TILT_DEG:
        fell_at = f"{name} at {t_total:.1f} s"
        break
      if k * dt >= 1.0:
        vel.append(probe.body_velocity())
      steps += probe.count_steps(dt)
      if viewer is not None:
        if not viewer.is_running():
          return
        viewer.sync()
        time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    p1, _ = probe.trunk()
    row = {"phase": name, "cmd": (vx, vy, wz), "tilt_max": tilt_max}
    if vel:
      row["vel"] = np.mean(vel, axis=0)
    if vx == vy == wz == 0.0:
      row["drift"] = float(np.linalg.norm(p1[:2] - p0[:2]))
      row["steps"] = steps
      row["feet"] = probe.feet()
    rows.append(row)
    if fell_at:
      break
  if viewer is not None:
    viewer.close()
  report(args, rows, fell_at)


def report(args, rows, fell_at):
  print(f"\nSim-to-sim, model ({args.model}), arms: {args.arms}" + (f" (alpha {args.alpha})" if args.arms == "random" else ""))
  print(f"{'phase':16s} {'command vx vy yaw':>20s} {'actual vx vy yaw':>22s} {'max tilt':>9s}  standing")
  for r in rows:
    c = "{:5.2f} {:5.2f} {:5.2f}".format(*r["cmd"])
    a = "{:6.2f} {:6.2f} {:6.2f}".format(*r["vel"]) if "vel" in r else ""
    stand = ""
    if "drift" in r:
      dx, dyw, dpsi = r["feet"]
      ok = abs(dx) < STOP_OFFSET and abs(dyw) < STOP_OFFSET and abs(dpsi) < STOP_YAW_DEG
      stand = (f"drift {r['drift'] * 100:4.1f} cm, {r['steps']} steps (after 1 s), "
               f"feet dx {dx * 100:+.1f} cm, spacing {dyw * 100:+.1f} cm, yaw {dpsi:+.1f} deg "
               f"{'side by side' if ok else 'NOT side by side'}")
    print(f"{r['phase']:16s} {c:>20s} {a:>22s} {r['tilt_max']:8.1f}°  {stand}")
  print("\nResult: " + (f"FELL during {fell_at}" if fell_at else "no fall, all phases completed"))


def interactive(args):
  ctrl, _ = build_controller(args)
  ctrl.run()  # booster_deploy's own loop with viewer; type "vx vy yaw" + Enter in this terminal


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--model", choices=["a", "b"], default="a", help="a: training model, b: Booster official")
  p.add_argument("--onnx", default=None, help="policy file (default: newest run)")
  p.add_argument("--arms", choices=["still", "random", "reach"], default="still")
  p.add_argument("--alpha", type=float, default=0.6, help="arm amplitude for --arms random")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--decimation", type=int, default=10,
                 help="physics steps per policy step: 10 = 2 ms (booster_deploy default), 4 = 5 ms (training)")
  p.add_argument("--viewer", action="store_true", help="show the scripted test in a MuJoCo window, real time")
  p.add_argument("--interactive", action="store_true", help="booster_deploy's own loop: type commands")
  args = p.parse_args()
  args.onnx = os.path.abspath(args.onnx) if args.onnx else newest_onnx()
  print(f"Policy: {args.onnx}")
  if args.interactive:
    interactive(args)
  else:
    scripted(args)


if __name__ == "__main__":
  main()
