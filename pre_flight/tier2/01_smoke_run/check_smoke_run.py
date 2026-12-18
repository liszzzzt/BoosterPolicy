"""Tier 2 - check a finished 100-iteration smoke run (run on the 4090).

Usage, from the BoosterPolicy folder, after the smoke run:
  python pre_flight/tier2/01_smoke_run/check_smoke_run.py            # newest run
  python pre_flight/tier2/01_smoke_run/check_smoke_run.py <run_dir>

Checks (spec section "Tier 2"):
  1. Logs: every logged number is finite (no NaN); every reward term of the task
     is logged; mean episode length and mean reward went up.
  2. ONNX: the exported actor loads in ONNX Runtime with a 128-number input and
     gives 15 outputs; its actions equal the PyTorch checkpoint's (rebuilt from
     the saved weights) on random inputs; its metadata (joint order, action
     scale, default pose, gains) matches t2_constants.
  3. Speed: robot-steps per second and the estimated time for 10,000 iterations.
"""

from __future__ import annotations

import glob
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

FAILED: list[str] = []


def check(ok: bool, msg: str) -> None:
  print(("  PASS  " if ok else "  FAIL  ") + msg)
  if not ok:
    FAILED.append(msg)


def newest_run() -> str:
  runs = sorted(glob.glob(os.path.join(ROOT, "logs", "rsl_rl", "t2_velocity", "*")), key=os.path.getmtime)
  if not runs:
    raise SystemExit("no runs under logs/rsl_rl/t2_velocity - start the smoke run first")
  return runs[-1]


def check_logs(run: str) -> None:
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

  from mjlab_t2.velocity.env_cfgs import t2_flat_env_cfg

  print("\n1. Training logs")
  ea = EventAccumulator(run, size_guidance={"scalars": 0})
  ea.Reload()
  tags = ea.Tags()["scalars"]
  series = {t: np.array([e.value for e in ea.Scalars(t)]) for t in tags}
  bad = [t for t, v in series.items() if not np.isfinite(v).all()]
  check(not bad, f"all {len(tags)} logged numbers finite" + (f" (not finite: {bad})" if bad else ""))

  expected = {f"Episode_Reward/{n}" for n in t2_flat_env_cfg().rewards}
  missing = sorted(expected - set(tags))
  check(not missing, f"all {len(expected)} reward terms logged" + (f" (missing: {missing})" if missing else ""))

  iters = len(series.get("Train/mean_reward", []))
  check(iters >= 50, f"{iters} iterations logged (expect 100)")

  def first_last(tag, k=5):
    v = series[tag]
    return v[:k].mean(), v[-k:].mean()

  for tag, label in (("Train/mean_episode_length", "mean episode length"), ("Train/mean_reward", "mean reward")):
    a, b = first_last(tag)
    check(b > a, f"{label} went up: {a:.2f} -> {b:.2f}")
  if "Episode_Metrics/solver_at_limit" in series:
    print(f"  info  solver at its iteration limit: {series['Episode_Metrics/solver_at_limit'][-5:].mean():.1%} of steps")
  if "Policy/mean_std" in series:
    a, b = first_last("Policy/mean_std")
    print(f"  info  action std: {a:.2f} -> {b:.2f}")

  return series


def check_speed(series) -> None:
  print("\n3. Speed")
  fps = series["Perf/total_fps"][3:].mean()  # skip the first iterations (warm-up)
  t_iter = (series["Perf/collection_time"][3:] + series["Perf/learning_time"][3:]).mean()
  hours = 10_000 * t_iter / 3600
  print(f"  info  {fps:,.0f} robot-steps/s, {t_iter:.2f} s per iteration -> 10,000 iterations ~ {hours:.1f} h")
  check(t_iter < 3.0, "under 3 s per iteration (training is not slowed by warning prints)")


def actor_from_checkpoint(path: str):
  import torch

  sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
  mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
  layers = sorted({int(m.group(1)) for k in sd if (m := re.match(r"mlp\.(\d+)\.weight", k))})

  def act(x: np.ndarray) -> np.ndarray:
    h = (torch.from_numpy(x) - mean) / (std + 1e-2)  # rsl_rl EmpiricalNormalization
    for i, n in enumerate(layers):
      h = h @ sd[f"mlp.{n}.weight"].T + sd[f"mlp.{n}.bias"]
      if i < len(layers) - 1:
        h = torch.nn.functional.elu(h)
    return h.detach().numpy()

  return act


def check_onnx(run: str) -> None:
  import onnxruntime as ort

  from mjlab_t2 import t2_constants as C
  from mjlab_t2.t2_robot import T2_ACTION_SCALE

  print("\n2. ONNX export")
  files = glob.glob(os.path.join(run, "*.onnx"))
  check(len(files) == 1, f"one ONNX file in the run folder ({len(files)} found)")
  if not files:
    return
  sess = ort.InferenceSession(files[0], providers=["CPUExecutionProvider"])
  inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
  check(inp.shape[-1] == 128, f"input size {inp.shape[-1]} (expect 128)")
  check(out.shape[-1] == 15, f"output size {out.shape[-1]} (expect 15)")

  ckpts = sorted(glob.glob(os.path.join(run, "model_*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
  act = actor_from_checkpoint(ckpts[-1])
  rng = np.random.default_rng(0)
  errs = []
  for _ in range(20):
    x = rng.normal(0, 1, (1, 128)).astype(np.float32)
    errs.append(np.abs(sess.run(None, {inp.name: x})[0] - act(x)).max())
  check(max(errs) < 1e-4, f"ONNX actions equal the checkpoint {os.path.basename(ckpts[-1])} (max diff {max(errs):.1e})")

  meta = sess.get_modelmeta().custom_metadata_map
  names = meta.get("joint_names", "").split(",")
  check(names == list(C.JOINT_NAMES), "metadata joint order = Booster order (31 joints)")
  scale = [float(v) for v in meta.get("action_scale", "").split(",") if v]
  want = [T2_ACTION_SCALE[n] for n in C.POLICY_JOINTS]
  check(len(scale) == 15 and np.allclose(scale, want, atol=1e-3), "metadata action scale = 0.25 * effort / kp")
  dq = [float(v) for v in meta.get("default_joint_pos", "").split(",") if v]
  check(np.allclose(dq, [C.DEFAULT_JOINT_POS[n] for n in C.JOINT_NAMES], atol=1e-3), "metadata default pose")
  kp = [float(v) for v in meta.get("joint_stiffness", "").split(",") if v]
  check(np.allclose(kp, [C.JOINT_GAINS[n][0] for n in C.JOINT_NAMES], atol=1e-2), "metadata kp")
  print(f"  info  observation order in the file: {meta.get('observation_names')}")


def main():
  run = sys.argv[1] if len(sys.argv) > 1 else newest_run()
  print(f"Run: {run}")
  series = check_logs(run)
  check_onnx(run)
  check_speed(series)
  print("\n" + ("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED"))
  sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
  main()
