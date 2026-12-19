"""Evaluate a trained T2 walking policy against the spec's success criteria.

Runs the exported ONNX actor (the file we would deploy) in the training
simulation with scripted scenarios and prints a pass/fail table.

  1. Walking      20 s of random commands (final ranges, 25% standing), arms at
                  alpha 0.6, 0-2 kg payloads, training-strength pushes every 4-8 s
                  -> falls, tracking error, joint-limit / torque / gait summary
  2. Stopping     walk 3 s with a random command, then stop; 1.5 s later the
                  feet must be side by side; no steps afterwards while arms move
  3. Pushes       a 0.5 m/s horizontal kick while standing and while walking
                  at 0.5 m/s -> falls within 2 s
  4. Payloads     10 s of random commands with exactly 0, 1 and 2 kg in both
                  hands -> falls and tracking per mass

Usage (from the BoosterPolicy folder):
  python evaluation/eval_policy.py                    # newest run's ONNX
  python evaluation/eval_policy.py --onnx <file.onnx> --envs 512
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

# Pass thresholds (spec section 11, "Success").
MAX_FALL_FRACTION = 0.05  # walking: >= 95% of robots last the 20 s (mean ep length > 19 s)
MAX_LIN_ERR = 0.10  # m/s, mean per-step error while moving
MAX_YAW_ERR = 0.15  # rad/s
STOP_OFFSET = 0.03  # m, front-back offset and spacing error
STOP_YAW = math.radians(5.0)
STOP_TIME = 1.5  # s after the stop command
STEP_MIN_AIR = 0.05  # s; shorter lift-offs are not counted as steps
STEP_MIN_LIFT = 0.01  # m
MIN_STOP_PASS = 0.95
MIN_PUSH_RECOVER = 0.95
MAX_PAYLOAD_FALLS = 0.02
TRAIN_PUSH = {"x": 0.5, "y": 0.5, "roll": 0.4, "pitch": 0.4, "yaw": 0.5}
FINAL_RANGES = {"x": (-0.6, 1.0), "y": (-0.5, 0.5), "yaw": (-0.8, 0.8)}

ROWS: list[tuple[str, str, str, bool]] = []


def report(name: str, value: str, target: str, ok: bool) -> None:
  ROWS.append((name, value, target, ok))
  print(f"  {'PASS' if ok else 'FAIL'}  {name}: {value}  (target {target})")


def newest_onnx() -> str:
  files = sorted(glob.glob(os.path.join(ROOT, "logs", "rsl_rl", "t2_velocity", "*", "*.onnx")),
                 key=os.path.getmtime)
  if not files:
    raise SystemExit("no ONNX file under logs/rsl_rl/t2_velocity - pass --onnx")
  return files[-1]


class OnnxPolicy:
  """The exported actor, run with ONNX Runtime. The export has a fixed batch
  size of 1 (one robot, as deployed); for evaluation the batch dimension is
  made variable in memory (the file is not changed). If that is not possible,
  robots are evaluated one call at a time."""

  def __init__(self, path: str):
    import onnx
    import onnxruntime as ort

    model = onnx.load(path)
    for v in list(model.graph.input) + list(model.graph.output):
      v.type.tensor_type.shape.dim[0].dim_param = "batch"
    self.batched = True
    try:
      self.sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
      self.inp = self.sess.get_inputs()[0].name
      self.sess.run(None, {self.inp: np.zeros((2, 128), np.float32)})
    except Exception:
      self.batched = False
      self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
      self.inp = self.sess.get_inputs()[0].name
      print("  note: ONNX batch dimension is fixed; evaluating one robot per call (slower)")

  def __call__(self, obs: torch.Tensor) -> torch.Tensor:
    x = obs.detach().cpu().numpy().astype(np.float32)
    if self.batched:
      out = self.sess.run(None, {self.inp: x})[0]
    else:
      out = np.concatenate([self.sess.run(None, {self.inp: x[i:i + 1]})[0] for i in range(len(x))])
    return torch.from_numpy(out).to(obs.device)


def make_env(num_envs: int, device: str, noise: bool):
  import mujoco_warp  # noqa: F401
  from mjlab.envs import ManagerBasedRlEnv

  import mjlab_t2.velocity  # noqa: F401
  from mjlab_t2.velocity.env_cfgs import t2_flat_env_cfg

  cfg = t2_flat_env_cfg()
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = 3600.0  # scenarios end themselves; only falls reset a robot
  cfg.curriculum = {}
  cfg.events.pop("push_robot")  # pushes are applied by the scenarios
  cfg.events.pop("payload_change")
  cfg.observations["actor"].enable_corruption = noise
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x, twist.ranges.lin_vel_y = FINAL_RANGES["x"], FINAL_RANGES["y"]
  twist.ranges.ang_vel_z = FINAL_RANGES["yaw"]
  cfg.commands["arm_ref"].alpha_override = 0.6
  return ManagerBasedRlEnv(cfg, device=device)


class Runner:
  def __init__(self, env, policy):
    self.env, self.policy = env, policy
    self.robot = env.scene["robot"]
    self.twist = env.command_manager.get_term("twist")
    self.n, self.dev = env.num_envs, env.device
    self.obs = None
    self.scripted = False

  # -- control -------------------------------------------------------------------

  def reset(self):
    self.obs, _ = self.env.reset()

  def script_commands(self, on: bool):
    """on: commands come from set_command; off: the env samples them."""
    self.scripted = on
    self.twist.cfg.resampling_time_range = (1e9, 1e9) if on else (3.0, 8.0)
    if on:
      self.twist.is_standing_env[:] = False
      self.twist.is_world_env[:] = False
      self.twist.is_heading_env[:] = False
    else:
      self.twist.time_left[:] = 0.0  # resample now

  def set_command(self, cmd: torch.Tensor):
    self.cmd = cmd.clone()

  def set_payload(self, fixed_kg: float | None, max_kg: float = 2.0, load_prob: float = 0.5):
    import mujoco_warp

    from mjlab_t2.velocity.mdp import payload_mass

    p = self.env.event_manager.get_term_cfg("payload_reset").params
    p["max_mass_schedule"] = ((0.0, max_kg),)
    p["fixed_mass"] = fixed_kg
    p["load_prob"] = 1.0 if fixed_kg is not None else load_prob
    payload_mass(self.env, None, **p)  # now, and again whenever a robot resets
    self.env.sim.recompute_constants(mujoco_warp.SetConstGroup.ALL)

  def push(self, env_ids: torch.Tensor, ranges: dict | None = None, magnitude: float | None = None):
    """Add a velocity kick: per-axis uniform ranges (training style), or an
    exact horizontal speed in a random direction."""
    if len(env_ids) == 0:
      return
    vel = self.robot.data.root_link_vel_w[env_ids].clone()  # (k, 6) world
    k = len(env_ids)
    if magnitude is not None:
      ang = torch.rand(k, device=self.dev) * 2 * math.pi
      vel[:, 0] += magnitude * torch.cos(ang)
      vel[:, 1] += magnitude * torch.sin(ang)
    else:
      for i, key in enumerate(("x", "y", None, "roll", "pitch", "yaw")):
        if key:
          vel[:, i] += (torch.rand(k, device=self.dev) * 2 - 1) * ranges[key]
    self.robot.write_root_link_velocity_to_sim(vel, env_ids=env_ids)

  def step(self):
    if self.scripted:
      self.twist.vel_command_b[:] = self.cmd
    with torch.no_grad():
      action = self.policy(self.obs["actor"])
    self.obs, _, terminated, truncated, _ = self.env.step(action)
    return terminated & ~truncated  # True where a robot fell this step

  # -- measurements ----------------------------------------------------------------

  def tracking_errors(self):
    cmd = self.twist.vel_command_b
    lin = (cmd[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2]).norm(dim=-1)
    yaw = (cmd[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]).abs()
    moving = cmd.norm(dim=-1) > 0.1
    return lin, yaw, moving

  def feet(self):
    from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

    from mjlab_t2 import t2_constants as C

    if not hasattr(self, "_site_ids"):
      self._site_ids = self.robot.find_sites([C.SOLE_SITES["left"], C.SOLE_SITES["right"]], preserve_order=True)[0]
      self._body_ids = self.robot.find_bodies([C.FOOT_BODIES["left"], C.FOOT_BODIES["right"]], preserve_order=True)[0]
    d = self.robot.data
    sole = d.site_pos_w[:, self._site_ids]
    delta = quat_apply_inverse(yaw_quat(d.root_link_quat_w), sole[:, 0] - sole[:, 1])
    fq = d.body_link_quat_w[:, self._body_ids]
    yaw = torch.atan2(2 * (fq[..., 0] * fq[..., 3] + fq[..., 1] * fq[..., 2]),
                      1 - 2 * (fq[..., 2] ** 2 + fq[..., 3] ** 2))
    dpsi = torch.atan2(torch.sin(yaw[:, 0] - yaw[:, 1]), torch.cos(yaw[:, 0] - yaw[:, 1]))
    return delta[:, 0], delta[:, 1].abs(), dpsi

  def contacts(self):
    return (self.env.scene["feet_ground_contact"].data.found > 0).view(self.n, -1)[:, :2]


def random_moving_command(n: int, dev, min_norm: float = 0.2) -> torch.Tensor:
  cmd = torch.zeros(n, 3, device=dev)
  todo = torch.ones(n, dtype=torch.bool, device=dev)
  while todo.any():
    k = int(todo.sum())
    c = torch.stack([
      torch.empty(k, device=dev).uniform_(*FINAL_RANGES["x"]),
      torch.empty(k, device=dev).uniform_(*FINAL_RANGES["y"]),
      torch.empty(k, device=dev).uniform_(*FINAL_RANGES["yaw"]),
    ], -1)
    cmd[todo] = c
    todo = cmd.norm(dim=-1) < min_norm
  return cmd


# -- scenarios -----------------------------------------------------------------------


def scenario_walking(r: Runner, seconds: float = 20.0):
  print("\n1. Walking: random commands, arms alpha 0.6, 0-2 kg, pushes every 4-8 s")
  r.reset()
  r.script_commands(False)
  r.set_payload(None, max_kg=2.0)
  dt, steps = r.env.step_dt, int(seconds / r.env.step_dt)
  next_push = torch.empty(r.n, device=r.dev).uniform_(4.0, 8.0)
  t = 0.0
  fell = torch.zeros(r.n, dtype=torch.bool, device=r.dev)
  t_first_fall = torch.full((r.n,), seconds, device=r.dev)
  sums = {"lin_m": 0.0, "yaw_m": 0.0, "cnt_m": 0.0, "lin_s": 0.0, "yaw_s": 0.0, "cnt_s": 0.0}
  diag_sum: dict[str, torch.Tensor] = {}
  for _ in range(steps):
    t += dt
    due = (t >= next_push).nonzero().flatten()
    r.push(due, ranges=TRAIN_PUSH)
    next_push[due] += torch.empty(len(due), device=r.dev).uniform_(4.0, 8.0)
    f = r.step()
    newly = f & ~fell
    t_first_fall[newly] = t
    fell |= f
    lin, yaw, moving = r.tracking_errors()
    alive = ~fell
    m, s = (moving & alive).float(), (~moving & alive).float()
    sums["lin_m"] += float((lin * m).sum()); sums["yaw_m"] += float((yaw * m).sum()); sums["cnt_m"] += float(m.sum())
    sums["lin_s"] += float((lin * s).sum()); sums["yaw_s"] += float((yaw * s).sum()); sums["cnt_s"] += float(s.sum())
    diag = r.env._t2_diagnostics
    for key, val in diag.values.items():
      if key.startswith(("lim_", "tau_", "vel_", "pelvis", "torso", "waist", "steps_per")):
        diag_sum[key] = diag_sum.get(key, 0.0) + val.float().mean()
  frac_fell = float(fell.float().mean())
  report("Walking falls (20 s, pushes on)", f"{frac_fell:.1%} of robots fell; mean time before a fall {float(t_first_fall.mean()):.1f} s",
         f"<= {MAX_FALL_FRACTION:.0%}, mean > 19 s", frac_fell <= MAX_FALL_FRACTION)
  lin_m = sums["lin_m"] / max(sums["cnt_m"], 1); yaw_m = sums["yaw_m"] / max(sums["cnt_m"], 1)
  report("Tracking while moving, linear", f"{lin_m:.3f} m/s", f"< {MAX_LIN_ERR}", lin_m < MAX_LIN_ERR)
  report("Tracking while moving, yaw", f"{yaw_m:.3f} rad/s", f"< {MAX_YAW_ERR}", yaw_m < MAX_YAW_ERR)
  print(f"  info  standing drift: {sums['lin_s'] / max(sums['cnt_s'], 1):.3f} m/s, {sums['yaw_s'] / max(sums['cnt_s'], 1):.3f} rad/s")

  means = {k: float(v) / steps for k, v in diag_sum.items()}
  diag = r.env._t2_diagnostics
  for key in ("swing_peak_L", "swing_peak_R", "knee_stance_L", "knee_swing_L"):
    if key in diag.values:
      means[key] = float(diag.values[key].mean())
  print("  info  gait: swing peak L/R {:.3f}/{:.3f} m, steps/s L/R {:.2f}/{:.2f}, knee stance {:.2f} rad, knee swing peak {:.2f} rad".format(
    means.get("swing_peak_L", 0), means.get("swing_peak_R", 0), means.get("steps_per_s_L", 0),
    means.get("steps_per_s_R", 0), means.get("knee_stance_L", 0), means.get("knee_swing_L", 0)))
  print("  info  upper body: pelvis tilt {:.1f} deg, torso tilt {:.1f} deg, |waist pitch| {:.1f} deg, |waist roll| {:.1f} deg".format(
    means.get("pelvis_tilt_deg", 0), means.get("torso_tilt_deg", 0), means.get("waist_pitch_deg", 0), means.get("waist_roll_deg", 0)))
  print("  info  per policy joint (time past soft limit / mean torque of limit / time saturated / time above 50% of max speed):")
  from mjlab_t2 import t2_constants as C
  from mjlab_t2.velocity.mdp.diagnostics import short_name
  for j in C.POLICY_JOINTS:
    s = short_name(j)
    print(f"        {s:16s} {means.get('lim_frac_' + s, 0):6.1%}   {means.get('tau_frac_' + s, 0):6.1%}   {means.get('tau_sat_' + s, 0):6.1%}   {means.get('vel_over50_' + s, 0):6.1%}")
  print(f"        {'arms (any)':16s} {means.get('lim_frac_arms', 0):6.1%}")


def scenario_stopping(r: Runner, n_target: int = 100):
  print("\n2. Stopping: walk 3 s, stop, check the feet 1.5 s later")
  from mjlab_t2.velocity.env_cfgs import default_sole_spacing

  w0 = default_sole_spacing()
  dt = r.env.step_dt
  passed = total = fallen = 0
  pose_ok_total = no_steps_total = 0
  rounds = 0
  while total < n_target and rounds < 5:  # a policy that keeps falling ends after 5 rounds
    rounds += 1
    r.reset()
    r.script_commands(True)
    r.set_payload(None, max_kg=2.0)
    r.set_command(random_moving_command(r.n, r.dev))
    fell = torch.zeros(r.n, dtype=torch.bool, device=r.dev)
    for _ in range(int(3.0 / dt)):
      fell |= r.step()
    r.set_command(torch.zeros(r.n, 3, device=r.dev))
    for _ in range(int(STOP_TIME / dt)):
      fell |= r.step()
    dx, dy, dpsi = r.feet()
    pose_ok = (dx.abs() < STOP_OFFSET) & ((dy - w0).abs() < STOP_OFFSET) & (dpsi.abs() < STOP_YAW)
    # A "step" counts only if the foot was off the floor for >= 0.05 s and
    # lifted >= 1 cm, so a foot rocking on its edge is not counted.
    prev = r.contacts()
    air_t = torch.zeros(r.n, 2, device=r.dev)
    air_h = torch.zeros(r.n, 2, device=r.dev)
    touchdowns = torch.zeros(r.n, device=r.dev)
    for _ in range(int(2.5 / dt)):
      fell |= r.step()
      c = r.contacts()
      h = r.env.scene["foot_height_scan"].data.heights.view(r.n, -1)[:, :2]
      air_t = torch.where(c, air_t, air_t + dt)
      air_h = torch.where(c, air_h, torch.maximum(air_h, h))
      real_step = c & ~prev & (air_t >= STEP_MIN_AIR) & (air_h >= STEP_MIN_LIFT)
      touchdowns += real_step.sum(-1)
      air_t = torch.where(c, torch.zeros_like(air_t), air_t)
      air_h = torch.where(c, torch.zeros_like(air_h), air_h)
      prev = c
    ok = ~fell
    no_steps = touchdowns == 0
    passed += int((pose_ok & no_steps & ok).sum())
    pose_ok_total += int((pose_ok & ok).sum())
    no_steps_total += int((no_steps & ok).sum())
    total += int(ok.sum())
    fallen += int(fell.sum())
  frac = passed / max(total, 1)
  t = max(total, 1)
  report("Stopping pose", f"{frac:.1%} of {total} stops ({pose_ok_total / t:.0%} feet side by side, {no_steps_total / t:.0%} no extra steps)",
         f">= {MIN_STOP_PASS:.0%} of >= {n_target} stops", frac >= MIN_STOP_PASS and total >= n_target)
  if fallen:
    print(f"  info  {fallen} robots fell during the stop test and were not counted")


def scenario_pushes(r: Runner, kick: float = 0.5):
  print(f"\n3. Pushes: {kick} m/s kick, standing and walking at 0.5 m/s")
  dt = r.env.step_dt
  for label, speed in (("standing", 0.0), ("walking", 0.5)):
    r.reset()
    r.script_commands(True)
    r.set_payload(None, max_kg=2.0)
    cmd = torch.zeros(r.n, 3, device=r.dev)
    if speed > 0:
      ang = torch.rand(r.n, device=r.dev) * 2 * math.pi
      cmd[:, 0], cmd[:, 1] = speed * torch.cos(ang), 0.5 * speed * torch.sin(ang)
    r.set_command(cmd)
    pre = torch.zeros(r.n, dtype=torch.bool, device=r.dev)
    for _ in range(int(3.0 / dt)):
      pre |= r.step()
    r.push(torch.arange(r.n, device=r.dev), magnitude=kick)
    fell = torch.zeros(r.n, dtype=torch.bool, device=r.dev)
    for _ in range(int(2.0 / dt)):
      fell |= r.step()
    valid = ~pre
    nv = int(valid.sum())
    rec = 1.0 - float((fell & valid).sum()) / max(nv, 1)
    enough = nv >= r.n // 2  # robots that fell before the push are not counted
    report(f"Push recovery, {label}", f"{rec:.1%} of {nv} robots ({r.n - nv} fell before the push)",
           f">= {MIN_PUSH_RECOVER:.0%}, at least half the robots still up at the push", rec >= MIN_PUSH_RECOVER and enough)


def scenario_payloads(r: Runner, seconds: float = 10.0):
  print("\n4. Payloads: exactly 0, 1, 2 kg in both hands, random commands, no pushes")
  dt = r.env.step_dt
  for kg in (0.0, 1.0, 2.0):
    r.reset()
    r.script_commands(False)
    r.set_payload(kg)
    fell = torch.zeros(r.n, dtype=torch.bool, device=r.dev)
    lin_sum = cnt = 0.0
    for _ in range(int(seconds / dt)):
      fell |= r.step()
      lin, _, moving = r.tracking_errors()
      m = (moving & ~fell).float()
      lin_sum += float((lin * m).sum()); cnt += float(m.sum())
    frac = float(fell.float().mean())
    report(f"Payload {kg:.0f} kg per hand", f"{frac:.1%} fell, tracking {lin_sum / max(cnt, 1):.3f} m/s",
           f"falls <= {MAX_PAYLOAD_FALLS:.0%}", frac <= MAX_PAYLOAD_FALLS)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--onnx", default=None)
  p.add_argument("--envs", type=int, default=None)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  p.add_argument("--no-noise", action="store_true", help="turn off observation noise")
  p.add_argument("--scenarios", nargs="+", default=["walking", "stopping", "pushes", "payloads"])
  p.add_argument("--quick", action="store_true", help="short scenarios (smoke test)")
  a = p.parse_args()
  onnx = a.onnx or newest_onnx()
  n = a.envs or (512 if a.device.startswith("cuda") else 16)
  print(f"Policy: {onnx}\nRobots: {n} on {a.device}, observation noise {'off' if a.no_noise else 'on'}")
  t0 = time.time()
  env = make_env(n, a.device, noise=not a.no_noise)
  r = Runner(env, OnnxPolicy(onnx))
  q = a.quick
  if "walking" in a.scenarios:
    scenario_walking(r, seconds=2.0 if q else 20.0)
  if "stopping" in a.scenarios:
    scenario_stopping(r, n_target=8 if q else 100)
  if "pushes" in a.scenarios:
    scenario_pushes(r)
  if "payloads" in a.scenarios:
    scenario_payloads(r, seconds=1.0 if q else 10.0)
  print("\n" + "=" * 78)
  print(f"{'Check':36s} {'Result':6s}  Value")
  for name, value, target, ok in ROWS:
    print(f"{name:36s} {'PASS' if ok else 'FAIL':6s}  {value}  [{target}]")
  print(f"\n{sum(ok for *_, ok in ROWS)}/{len(ROWS)} passed in {time.time() - t0:.0f} s")
  env.close()


if __name__ == "__main__":
  main()
