"""Training runner for the T2 task: mjlab's velocity runner, with one change.

When a run resumes from a checkpoint (train --agent.resume True ...) and
env_cfgs.FRESH_OPTIMIZER_ON_RESUME is set, the policy, critic and iteration
count are loaded but not the optimizer state: the learning rate starts again
at the configured 1e-3 and adapts from there. (Run 4 loaded run 3's optimizer,
whose adaptive learning rate had reached the 1e-5 floor, and barely learned.)
mjlab still restores the environment's step counter, which the curricula read.
"""

from __future__ import annotations

from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from . import env_cfgs


class T2OnPolicyRunner(VelocityOnPolicyRunner):
  def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None):
    if load_cfg is None and env_cfgs.FRESH_OPTIMIZER_ON_RESUME and self.alg.optimizer is not None:
      load_cfg = {"actor": True, "critic": True, "optimizer": False, "iteration": True, "rnd": True}
      print(f"[T2 runner] loading {path} without its optimizer state: learning rate {self.alg.learning_rate:g}")
    return super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
