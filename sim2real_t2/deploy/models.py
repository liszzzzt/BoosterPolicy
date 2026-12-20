"""The two T2 models for the sim target (sim only: needs mjlab_t2 and MuJoCo).

  a  "training": our training model (Booster Studio T2 with rigid Revo2 hands,
     from mjlab_t2.t2_model), saved as a plain MuJoCo XML with what
     booster_deploy expects added: a floor, and 31 torque motors in Booster
     joint order with +-effort limits. Physics options match mjlab training
     (implicitfast integrator, pyramidal cone, impratio 1). Same physics as
     training, different loop (CPU MuJoCo, PD computed in Python every 2 ms
     physics step, like the robot's motor drivers): failures here point at
     the interface.
  b  "official": Booster's T2_31dof.xml from booster_assets, unchanged (no
     hand models, its own contact and solver settings). Failures here, when
     (a) works, point at sensitivity to model differences.
"""

from __future__ import annotations

import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM2REAL = os.path.dirname(HERE)
ROOT = os.path.dirname(SIM2REAL)
sys.path.insert(0, ROOT)

from mjlab_t2 import t2_constants as C  # noqa: E402

GENERATED_DIR = os.path.join(SIM2REAL, "sim_models")
TRAINING_XML = os.path.join(GENERATED_DIR, "t2_training_model.xml")
OFFICIAL_REL = os.path.join("robots", "T2", "T2_31dof", "T2_31dof.xml")


def export_training_model(path: str = TRAINING_XML) -> str:
  """Write model (a). Mesh paths are absolute for this machine, so the file is
  regenerated on each machine (it is ignored by git)."""
  from mjlab_t2.t2_model import build_t2_spec

  spec = build_t2_spec()
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
  spec.option.impratio = 1.0
  spec.option.tolerance = 1e-8
  # Studio's solmix=1000 on the feet is irrelevant (foot priority decides the
  # contact parameters) and MuJoCo >= 4.1 rejects the attribute: reset it.
  for g in spec.geoms:
    if g.name in C.FOOT_GEOMS.values():
      g.solmix = 1.0
  spec.worldbody.add_geom(
    name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], condim=3,
    friction=[1.0, 0.005, 0.0001], rgba=[0.6, 0.65, 0.7, 1],
  )
  spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
  for name in C.JOINT_NAMES:
    lim = C.EFFORT_LIMITS[name]
    act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.ctrlrange = [-lim, lim]
    act.ctrllimited = True
  model = spec.compile()  # validate
  assert model.nu == 31 and model.nq == 38, (model.nu, model.nq)
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "w") as f:
    f.write(spec.to_xml())
  mujoco.MjModel.from_xml_path(path)  # the written file loads
  return path


def official_model_path() -> str:
  from booster_assets import BOOSTER_ASSETS_DIR

  return os.path.join(str(BOOSTER_ASSETS_DIR), OFFICIAL_REL)


def model_path(which: str) -> str:
  if which == "a":
    return export_training_model()
  if which == "b":
    return official_model_path()
  raise ValueError("model must be 'a' (training) or 'b' (official)")


def check_joint_order(model: mujoco.MjModel) -> None:
  """booster_deploy reads qpos[7:] as the joints in Booster order."""
  names = [model.joint(i).name for i in range(1, model.njnt)]
  motors = [model.joint(model.actuator_trnid[i, 0]).name for i in range(model.nu)]
  if names != list(C.JOINT_NAMES) or motors != list(C.JOINT_NAMES):
    raise RuntimeError("model joint / motor order is not Booster's order")


def standing_height(model: mujoco.MjModel, default_joint_pos: np.ndarray, clearance: float = 0.005) -> float:
  """Trunk height that puts the lowest foot-box corner `clearance` above the
  floor at the given pose."""
  d = mujoco.MjData(model)
  d.qpos[:] = 0
  d.qpos[3] = 1.0
  d.qpos[7:] = default_joint_pos
  mujoco.mj_kinematics(model, d)
  lowest = np.inf
  for side in ("left", "right"):
    g = model.geom(C.FOOT_GEOMS[side]).id
    R = d.geom_xmat[g].reshape(3, 3)
    half = model.geom_size[g]
    for sx in (-1, 1):
      for sy in (-1, 1):
        for sz in (-1, 1):
          corner = d.geom_xpos[g] + R @ (half * np.array([sx, sy, sz]))
          lowest = min(lowest, corner[2])
  return float(clearance - lowest)
