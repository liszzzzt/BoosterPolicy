"""07 - Where does the T2 simulation time go? (benchmark, not a test)

Builds the training environment several times, each with one change, steps it
with random actions (like early training: lots of falling) and prints physics
throughput and how often the contact solver hits its iteration limit.

  baseline        the training config as is
  no_payload_evt  without the mid-episode payload event (it recomputes model
                  constants for every robot each time any robot's payload changes)
  feet_condim3    feet with 3 contact directions instead of Studio's 6:
                  sliding friction only (fewest solver rows)
  feet_condim4    feet with 4: sliding + twisting friction, no rolling friction
  palm_box        palm collision as a small box instead of the 23.6k-vertex mesh
  all_three       all three changes together

Usage (from the BoosterPolicy folder):
  python pre_flight/tier1/07_speed/bench_speed.py              # 4096 robots, all variants (~10 min)
  python pre_flight/tier1/07_speed/bench_speed.py --envs 1024 --variants baseline feet_condim3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import mujoco
import torch


def make_cfg(variant: str, num_envs: int):
  from mjlab.tasks.registry import load_env_cfg

  import mjlab_t2.velocity  # noqa: F401
  from mjlab_t2 import t2_constants as C
  from mjlab_t2.t2_model import build_t2_spec

  cfg = load_env_cfg("Mjlab-T2-Velocity-Flat")
  cfg.scene.num_envs = num_envs
  changes = {"no_payload_evt", "feet_condim3", "palm_box"} if variant == "all_three" else {variant}
  condim = 3 if "feet_condim3" in changes else 4 if "feet_condim4" in changes else None
  if "no_payload_evt" in changes:
    cfg.events.pop("payload_change")
  if condim or "palm_box" in changes:

    def spec_fn():
      spec = build_t2_spec()
      for g in spec.geoms:
        if condim and g.name in C.FOOT_GEOMS.values():
          g.condim = condim
        if "palm_box" in changes and g.name in C.PALM_GEOMS.values():
          g.type = mujoco.mjtGeom.mjGEOM_BOX
          g.size = [0.045, 0.02, 0.06]
          g.meshname = ""
      return spec

    cfg.scene.entities["robot"].spec_fn = spec_fn
  return cfg


def run(variant: str, num_envs: int, steps: int, device: str) -> dict:
  import warp as wp
  from mjlab.envs import ManagerBasedRlEnv

  env = ManagerBasedRlEnv(make_cfg(variant, num_envs), device=device)
  env.reset()
  n_act = env.action_manager.total_action_dim
  iters = env.cfg.sim.mujoco.iterations
  niter = wp.to_torch(env.sim.wp_data.solver_niter)

  def act():
    return torch.randn(num_envs, n_act, device=device) * 0.5

  for _ in range(30):  # warm-up: kernel compile, graph capture
    env.step(act())
  torch.cuda.synchronize() if device.startswith("cuda") else None
  at_limit, t = 0.0, time.perf_counter()
  for _ in range(steps):
    env.step(act())
    at_limit += (niter >= iters).float().mean().item()
  torch.cuda.synchronize() if device.startswith("cuda") else None
  dt = time.perf_counter() - t
  out = {
    "variant": variant,
    "env_steps_per_s": num_envs * steps / dt,
    "ms_per_env_step": 1000 * dt / steps,
    "solver_at_limit": at_limit / steps,
    "nefc_mean": float(wp.to_torch(env.sim.wp_data.nefc).float().mean()),
  }
  env.close()
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--envs", type=int, default=4096)
  p.add_argument("--steps", type=int, default=200)
  p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  p.add_argument(
    "--variants", nargs="+",
    default=["baseline", "no_payload_evt", "feet_condim4", "feet_condim3", "palm_box", "all_three"],
  )
  p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
  a = p.parse_args()
  if a.child:  # one variant per process, so GPU memory is freed between them
    print("RESULT " + json.dumps(run(a.variants[0], a.envs, a.steps, a.device)))
    return
  rows = []
  for v in a.variants:
    print(f"[bench] {v} ...", flush=True)
    cmd = [sys.executable, __file__, "--child", "--envs", str(a.envs), "--steps", str(a.steps),
           "--device", a.device, "--variants", v]
    out = subprocess.run(cmd, capture_output=True, text=True)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")]
    if not line:
      print(out.stdout[-2000:], out.stderr[-3000:])
      raise SystemExit(f"variant {v} failed")
    rows.append(json.loads(line[-1][7:]))
  base = rows[0]["env_steps_per_s"]
  print(f"\n{a.envs} robots, {a.steps} steps, {a.device}")
  print(f"{'variant':16s} {'steps/s':>10s} {'ms/step':>8s} {'vs first':>9s} {'solver@limit':>13s} {'rows/robot':>11s}")
  for r in rows:
    print(f"{r['variant']:16s} {r['env_steps_per_s']:10.0f} {r['ms_per_env_step']:8.1f} "
          f"{r['env_steps_per_s'] / base:8.2f}x {r['solver_at_limit']:12.1%} {r['nefc_mean']:11.1f}")
  print("\nFor reference: G1 trained at ~98,000 steps/s on this GPU; T2 baseline in training ~25,000.")


if __name__ == "__main__":
  main()
