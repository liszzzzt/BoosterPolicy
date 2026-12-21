"""Run one test step, in sim or on the robot. Same program, same keys.

  python sim2real_t2/deploy/run_step.py 01 --policy run3 --target sim --viewer
  python sim2real_t2/deploy/run_step.py 01 --policy run3 --target real

Step: a file in sim2real_t2/steps/, by number or name ("01", "01_takeover_stand").
Policy: run3 | run4 (sim2real_t2/policies/<name>.onnx) or --onnx <file>. The
policy name also picks the arm set (core/arm_motions.py: run3, run4, run5).

Keys (in this terminal):
  Enter      take over: our pose first (smooth 3 s move) or direct, as the
             step file says; then the policy runs
  a          start the step's arm script
  s          stop: damping mode
  q          quit (switches to damping first if the policy is running)
  Ctrl-C     same as q
Walking commands: the joystick on the robot. In sim (or with --keyboard-cmd):
  Up / Down  vx +-0.1    Left / Right  vy +-0.1    z / x  turn left / right 0.1
  space      zero command
Commands are limited to the step file's limits.

Phases (logged): 0 Booster standing, 1 moving to our pose, 2 policy (or probe), 3 damping.

Probe steps (step file "mode: probe", e.g. 06_joint_probe): no policy. After the
takeover the program holds the default pose with the training gains; "a"
starts the joint probe (core/probe.py), one waist / leg joint at a time. For
the robot hanging in the gantry, feet off the ground; in sim the trunk is
held in the air ("hang: true").
No clipping, no tilt stop: the E-stop is the safety.
"""

from __future__ import annotations

import argparse
import glob
import os
import select
import signal
import sys
import termios
import threading
import time
import tty

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SIM2REAL = os.path.dirname(HERE)
sys.path.insert(0, SIM2REAL)

from core import robot_config as R  # noqa: E402
from core.arm_motions import ArmScript, NoArms  # noqa: E402
from core.logger import RunLogger  # noqa: E402
from core.probe import JointProbe  # noqa: E402
from core.walk_policy import WalkPolicy, projected_gravity  # noqa: E402

WAIT, MOVE, POLICY, DAMPING = 0, 1, 2, 3
PHASE_NAMES = {WAIT: "Booster standing", MOVE: "moving to our pose", POLICY: "policy", DAMPING: "damping"}
MOVE_S = 3.0
CMD_STEP = 0.1


# ---------------------------------------------------------------------------- inputs


class Keys:
  """Single key presses from the terminal (cbreak mode), plus timed keys."""

  ARROWS = {"A": "up", "B": "down", "C": "right", "D": "left"}

  def __init__(self, timed: list[tuple[float, str]]):
    self.queue: list[str] = []
    self.lock = threading.Lock()
    self.timed = sorted(timed)
    self.tty = sys.stdin.isatty()
    self.old = None
    if self.tty:
      self.old = termios.tcgetattr(sys.stdin.fileno())
      tty.setcbreak(sys.stdin.fileno())
      threading.Thread(target=self._read, daemon=True).start()

  def _read(self) -> None:
    buf = ""
    while True:
      if not select.select([sys.stdin], [], [], 0.1)[0]:
        continue
      buf += sys.stdin.read(1)
      if buf.startswith("\x1b"):
        if len(buf) < 3:
          continue
        key = self.ARROWS.get(buf[2], "")
      else:
        key = {"\n": "enter", "\r": "enter", " ": "space"}.get(buf, buf)
      buf = ""
      if key:
        with self.lock:
          self.queue.append(key)

  def poll(self, t: float) -> list[str]:
    while self.timed and self.timed[0][0] <= t:
      with self.lock:
        self.queue.append(self.timed.pop(0)[1])
    with self.lock:
      keys, self.queue = self.queue, []
    return keys

  def restore(self) -> None:
    if self.old is not None:
      termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old)


def parse_timed_keys(text: str | None) -> list[tuple[float, str]]:
  """'2:enter 5:a 8:up 8:up 20:s' -> [(2.0, 'enter'), ...] (seconds since start)."""
  out = []
  for item in (text or "").split():
    t, key = item.split(":", 1)
    out.append((float(t), key))
  return out


class Command:
  def __init__(self, limits: dict):
    self.fwd, self.back = limits.get("vx_forward", 0.0), limits.get("vx_backward", 0.0)
    self.vy, self.yaw = limits.get("vy", 0.0), limits.get("yaw", 0.0)
    self.kb = np.zeros(3)

  def key(self, k: str) -> bool:
    delta = {"up": (CMD_STEP, 0, 0), "down": (-CMD_STEP, 0, 0), "left": (0, CMD_STEP, 0),
             "right": (0, -CMD_STEP, 0), "z": (0, 0, CMD_STEP), "x": (0, 0, -CMD_STEP)}
    if k == "space":
      self.kb[:] = 0.0
      return True
    if k in delta:
      self.kb = self.clamp(self.kb + np.array(delta[k]))
      return True
    return False

  def clamp(self, v: np.ndarray) -> np.ndarray:
    return np.array([np.clip(v[0], -self.back, self.fwd), np.clip(v[1], -self.vy, self.vy), np.clip(v[2], -self.yaw, self.yaw)])

  def from_sticks(self, s: np.ndarray) -> np.ndarray:
    vx = s[0] * (self.fwd if s[0] >= 0 else self.back)
    return np.array([vx, s[1] * self.vy, s[2] * self.yaw])


# ---------------------------------------------------------------------------- setup


def find_step(name: str) -> tuple[str, dict]:
  files = sorted(glob.glob(os.path.join(SIM2REAL, "steps", f"{name}*.yaml")))
  if len(files) != 1:
    raise SystemExit(f"step {name!r}: found {[os.path.basename(f) for f in files]} in sim2real_t2/steps")
  with open(files[0]) as f:
    return os.path.splitext(os.path.basename(files[0]))[0], yaml.safe_load(f)


def tilt_deg(quat: np.ndarray) -> float:
  return float(np.degrees(np.arccos(np.clip(-projected_gravity(quat)[2], -1.0, 1.0))))


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("step")
  ap.add_argument("--policy", default="run3", help="run3 | run4 (policies/<name>.onnx); also picks the arm set")
  ap.add_argument("--onnx", help="policy file instead of policies/<policy>.onnx")
  ap.add_argument("--target", choices=["sim", "real"], default="sim")
  ap.add_argument("--model", choices=["a", "b"], default="b", help="sim model: a training, b Booster official")
  ap.add_argument("--viewer", action="store_true", help="sim: show the MuJoCo viewer")
  ap.add_argument("--fast", action="store_true", help="sim: run as fast as possible (with --keys)")
  ap.add_argument("--keys", help="timed keys, seconds since start: '2:enter 5:a 60:s 61:q'")
  ap.add_argument("--keyboard-cmd", action="store_true", help="real: walking commands from the keyboard")
  args = ap.parse_args()

  step_name, step = find_step(args.step)
  probe_mode = step.get("mode", "policy") == "probe"
  onnx = args.onnx or os.path.join(SIM2REAL, "policies", f"{args.policy}.onnx")
  if probe_mode:
    args.policy = "probe"
  elif not os.path.exists(onnx):
    raise SystemExit(f"no policy file {onnx} (see the README: copy the ONNX file there)")
  from core.arm_motions import MOTIONS

  arm_set = next((k for k in MOTIONS if k in args.policy), "run3")
  motions = step.get("arm_motions") or []
  arms = ArmScript(arm_set, motions) if motions else NoArms()
  policy = None if probe_mode else WalkPolicy(onnx)
  probe = JointProbe() if probe_mode else None
  cmd = Command(step.get("command_limits", {}))
  start = step["start"]
  assert start in ("our_pose", "direct"), start

  if args.target == "sim":
    from deploy.backend_sim import SimBackend

    robot = SimBackend(args.model, viewer=args.viewer, realtime=not args.fast, hang=bool(step.get("hang", False)))
  else:
    from deploy.backend_real import RealBackend

    robot = RealBackend(use_joystick=not args.keyboard_cmd)
  use_sticks = args.target == "real" and not args.keyboard_cmd

  stamp = time.strftime("%Y%m%d_%H%M%S")
  folder = os.path.join(SIM2REAL, "logs", args.target, f"{stamp}_{args.policy}_{step_name}")
  log = RunLogger(folder, {
    "step": step_name, "step_cfg": step, "policy": args.policy, "onnx": None if probe_mode else onnx,
    "onnx_sha256": None if probe_mode else policy.sha256,
    "arm_set": arm_set, **robot.meta(), "command_source": "joystick" if use_sticks else "keyboard",
  })

  print(f"\n=== {step_name}: {step.get('description', '').strip()}")
  if probe_mode:
    print(f"joint probe: no policy; {len(R.POLICY_JOINTS)} joints, {probe.total_s:.0f} s after 'a'")
  else:
    print(f"policy {args.policy} ({os.path.basename(onnx)}, sha {policy.sha256}), arm set {arm_set}, motions {motions or 'none'}")
  print(f"start: {start}; limits {step.get('command_limits', {})}; planned {step.get('duration_s', '?')} s; log {folder}")
  print("keys: Enter take over | a " + ("start the joint probe" if probe_mode else "arm script") + " | s stop (damping) | q quit" +
        ("" if use_sticks else " | arrows / z x / space: command") + "\n")

  keys = Keys(parse_timed_keys(args.keys))
  stop = {"flag": False}
  signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))

  phase, t_phase, move_from = WAIT, 0.0, None
  t0, tick = time.perf_counter(), 0
  last_status, done_note = 0.0, False
  zeros_obs, zeros_act = np.zeros(R.NUM_OBS, np.float32), np.zeros(R.NUM_ACTIONS, np.float32)
  try:
    while not stop["flag"]:
      t_loop = time.perf_counter()
      # Sim time is the tick count (exact 20 ms steps); the robot uses the wall clock.
      now = tick * R.POLICY_DT if args.target == "sim" else t_loop - t0
      tick += 1
      for k in keys.poll(now):
        if k == "enter" and phase == WAIT:
          robot.prime_hold()
          if not robot.set_mode("custom"):
            print("could not enter custom mode; still in Booster's mode")
            continue
          if policy is not None:
            policy.reset()
          if start == "our_pose":
            phase, t_phase, move_from = MOVE, now, robot.read_state()["q"]
          else:
            phase, t_phase = POLICY, now
          print(f"\n[{now:6.1f} s] take over ({start})")
        elif k == "a" and phase == POLICY and probe_mode:
          probe.start(now)
          print(f"\n[{now:6.1f} s] joint probe started ({probe.total_s:.0f} s)")
        elif k == "a" and phase == POLICY and motions:
          arms.start(now)
          print(f"\n[{now:6.1f} s] arm script started ({arms.total_s:.0f} s)")
        elif k in ("s", "q") and phase in (MOVE, POLICY):
          robot.set_mode("damping")
          phase, t_phase = DAMPING, now
          print(f"\n[{now:6.1f} s] stopped: damping")
          if k == "q":
            stop["flag"] = True
        elif k == "q":
          stop["flag"] = True
        elif not use_sticks and cmd.key(k):
          print(f"\n[{now:6.1f} s] command vx {cmd.kb[0]:+.1f} vy {cmd.kb[1]:+.1f} yaw {cmd.kb[2]:+.1f}")

      st = robot.read_state()
      command = cmd.from_sticks(robot.sticks()) if use_sticks else cmd.kb.copy()
      obs, action, infer_ms = zeros_obs, zeros_act, 0.0
      if phase == WAIT:
        q_t, kp, kd = (R.OFFICIAL_POS, R.PREPARE_KP, R.PREPARE_KD)  # logged only; Booster holds the robot
      elif phase == MOVE:
        s = min((now - t_phase) / MOVE_S, 1.0)
        q_t, kp, kd = move_from + s * (R.DEFAULT_POS - move_from), R.PREPARE_KP, R.PREPARE_KD
        robot.send(q_t, kp, kd)
        if s >= 1.0:
          phase, t_phase = POLICY, now
          print(f"\n[{now:6.1f} s] our pose reached: " + ("holding it (a: start the probe)" if probe_mode else "policy starts"))
      probe_joint, probe_seg = -1, -1
      if phase == POLICY and probe_mode:
        q_t, probe_joint, probe_seg = probe.at(now)
        kp, kd = R.KP, R.KD
        robot.send(q_t, kp, kd)
      elif phase == POLICY:
        arm_obs = arms.observation(now)
        obs = policy.observation(st["gyro"], st["quat"], st["q"], st["dq"], command, arm_obs)
        ti = time.perf_counter()
        action, leg_t = policy.step(obs)
        infer_ms = (time.perf_counter() - ti) * 1000
        q_t = R.DEFAULT_POS.copy()
        q_t[R.POLICY_IDS] = leg_t
        q_t[R.ARM_IDS] = arms.targets(now)
        kp, kd = R.KP, R.KD
        robot.send(q_t, kp, kd)
        if not done_note and now - t_phase > step.get("duration_s", 1e9):
          done_note = True
          print(f"\n[{now:6.1f} s] planned step time reached - press s to stop")
      elif phase == DAMPING:
        q_t, kp, kd = st["q"], np.zeros(R.NUM_JOINTS), R.PREPARE_KD

      row = {
        "t": now, "phase": phase, "q": st["q"], "dq": st["dq"], "tau": st["tau"], "quat": st["quat"],
        "gyro": st["gyro"], "command": command, "arm_obs": arms.observation(now), "obs": obs, "action": action,
        "q_target": q_t, "kp": kp, "kd": kd, "infer_ms": infer_ms, "loop_ms": (time.perf_counter() - t_loop) * 1000,
        "probe_joint": probe_joint, "probe_seg": probe_seg,
      }
      if "root_pos" in st:
        row["root_pos"], row["root_vel_w"] = st["root_pos"], st["root_vel_w"]
      log.add(row)

      if now - last_status >= 0.5:
        last_status = now
        h = f" h {st['root_pos'][2]:.2f} m" if "root_pos" in st else ""
        arm_txt = f" | {arms.label(now)}" if motions and phase == POLICY else ""
        if probe_mode and phase == POLICY:
          arm_txt = f" | {probe.label(now)}"
        print(f"\r[{now:6.1f} s] {PHASE_NAMES[phase]:<18} t {now - t_phase:5.1f} s | cmd {command[0]:+.2f} "
              f"{command[1]:+.2f} {command[2]:+.2f} | tilt {tilt_deg(st['quat']):4.1f} deg{h} | "
              f"infer {infer_ms:.2f} ms{arm_txt}".ljust(150), end="", flush=True)
      if not robot.wait_tick():
        break
  finally:
    if phase in (MOVE, POLICY):
      robot.set_mode("damping")
    keys.restore()
    log.close()
    robot.close()
    print(f"\nlog saved: {folder}\nread it:   python sim2real_t2/tools/read_log.py {folder}")


if __name__ == "__main__":
  main()
