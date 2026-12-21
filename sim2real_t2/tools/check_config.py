"""Check that core/robot_config.py and the arm motions still match training.

Run on the training machine (needs mjlab_t2):
  python sim2real_t2/tools/check_config.py [--onnx sim2real_t2/policies/run3.onnx]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM2REAL = os.path.dirname(HERE)
sys.path.insert(0, SIM2REAL)
sys.path.insert(0, os.path.dirname(SIM2REAL))

from core import robot_config as R  # noqa: E402
from core.arm_motions import MIRROR, MOTIONS  # noqa: E402
from mjlab_t2 import t2_constants as C  # noqa: E402
from mjlab_t2.t2_robot import T2_ACTION_SCALE  # noqa: E402


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--onnx", nargs="*", default=[])
  args = ap.parse_args()
  ok = True

  def check(name, cond):
    nonlocal ok
    print(f"  {'ok  ' if cond else 'FAIL'} {name}")
    ok &= bool(cond)

  J = C.JOINT_NAMES
  check("joint order", R.JOINT_NAMES == list(J))
  check("policy joints", R.POLICY_JOINTS == list(C.POLICY_JOINTS))
  check("default pose", np.allclose(R.DEFAULT_POS, [C.DEFAULT_JOINT_POS[j] for j in J]))
  check("kp", np.allclose(R.KP, [C.JOINT_GAINS[j][0] for j in J]))
  check("kd", np.allclose(R.KD, [C.JOINT_GAINS[j][1] for j in J]))
  check("torque limits", np.allclose(R.EFFORT, [C.EFFORT_LIMITS[j] for j in J]))
  check("action scale", np.allclose(R.ACTION_SCALE, [T2_ACTION_SCALE[j] for j in C.POLICY_JOINTS]))
  off = dict(C.DEFAULT_JOINT_POS, **C.OFFICIAL_STAND_POSE)
  check("official pose", np.allclose(R.OFFICIAL_POS, [off[j] for j in J]))
  check("arm mirror", np.allclose(MIRROR, C.ARM_MIRROR_SIGNS))
  poses = {tuple(p) for p in C.KITCHEN_ARM_POSES.values()}
  run4 = {tuple(w) for _, wps in MOTIONS["run4"].values() for w in wps}
  check("run 4 arm waypoints are training kitchen poses", run4 <= poses)

  from mjlab_t2.t2_model import build_t2_model

  m = build_t2_model()
  arm_lim = np.array([m.jnt_range[m.joint(j).id] for j in C.LEFT_ARM_JOINTS])
  mid, half = arm_lim.mean(1), (arm_lim[:, 1] - arm_lim[:, 0]) / 2
  for s in ("run3", "run4", "run5"):
    w = np.array([w for _, wps in MOTIONS[s].values() for w in wps])
    check(f"{s} arm waypoints inside the soft limits", (np.abs(w - mid) <= 0.9 * half + 1e-6).all())
  w3 = np.array([w for _, wps in MOTIONS["run3"].values() for w in wps])
  d = R.DEFAULT_POS[R.ARM_IDS][:7]
  reach = np.minimum(half, 1.5) * 0.6
  check("run3 arm waypoints inside run 3's trained range (default +- 0.6 * min(half range, 1.5))",
        (np.abs(w3 - d) <= reach + 1e-6).all())

  w5 = np.array([w for _, wps in MOTIONS["run5"].values() for w in wps])
  lo5 = np.array([r[0] for r in C.RUN5_ARM_RANGES]); hi5 = np.array([r[1] for r in C.RUN5_ARM_RANGES])
  check("run5 arm waypoints inside run 5's trained range (RUN5_ARM_RANGES)", ((w5 >= lo5 - 1e-6) & (w5 <= hi5 + 1e-6)).all())

  for path in args.onnx:
    import onnxruntime as ort

    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    i, o = s.get_inputs()[0].shape[-1], s.get_outputs()[0].shape[-1]
    check(f"{os.path.basename(path)}: {i} inputs, {o} outputs", (i, o) == (R.NUM_OBS, R.NUM_ACTIONS))
  print("ALL OK" if ok else "SOME CHECKS FAILED")
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
