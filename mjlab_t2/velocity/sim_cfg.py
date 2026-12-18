"""Simulation config: mjlab's, plus control over MuJoCo Warp's overflow prints.

MuJoCo Warp prints a line from inside the GPU kernel every time a world hits
the solver iteration limit ("solver iterations limit reached ..."). With 4,096
robots, most of them falling early in training, that floods the console. The
switch is compiled into the kernels, so it must be set right after the model is
created, before mjlab captures its CUDA graphs. mjlab has no setting for it, so
this subclass adds one.

Only the two "ran out of iterations" warnings are turned off. Real overflows
(contact buffers, constraint rows, ...) still print, because they mean lost
contacts. How often the solver hits its limit is still logged, as the metric
Episode_Metrics/solver_at_limit (see t2_terms.solver_at_limit).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import mujoco_warp as mjwarp

from mjlab.sim import SimulationCfg


@dataclass(kw_only=True)
class T2SimulationCfg(SimulationCfg):
  silence_overflow: tuple[str, ...] = ("ITERATIONS", "LS_ITERATIONS")

  def apply_wp_opt(self, wp_opt: mjwarp.Option) -> None:
    super().apply_wp_opt(wp_opt)
    mask = int(wp_opt.warn_overflow)
    for name in self.silence_overflow:
      mask &= ~int(mjwarp.OverflowType[name])
    wp_opt.warn_overflow = mask

  @classmethod
  def from_base(cls, base: SimulationCfg, **kwargs) -> T2SimulationCfg:
    values = {f.name: getattr(base, f.name) for f in fields(base) if f.init}
    values.update(kwargs)
    return cls(**values)
