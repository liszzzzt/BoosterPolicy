"""08 - Run 2 training diagnostics are registered, finite and sensible.

Robots stand on the floor with zero policy output for 0.6 s; then every
diagnostic metric is read and checked.
"""

import math

import torch

from mjlab_t2.velocity.mdp import diagnostic_metric_cfgs


def test_all_diagnostics_registered(env):
  names = set(env.metrics_manager.active_terms)
  missing = sorted(set(diagnostic_metric_cfgs()) - names)
  assert not missing, f"diagnostics missing from the metrics manager: {missing}"
  print(f"  {len(diagnostic_metric_cfgs())} diagnostic metrics registered")


def test_values_finite_and_sensible(fresh):
  env = fresh
  zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
  for _ in range(30):
    env.step(zero)
  v = env._t2_diagnostics.values
  for key in diagnostic_metric_cfgs():
    if key in v:
      assert torch.isfinite(v[key]).all(), f"{key} not finite"
  mean = {k: float(t.float().mean()) for k, t in v.items()}
  # Standing at the bent default with zero output:
  print(f"  knee in stance L/R: {mean['knee_stance_L']:.3f}/{mean['knee_stance_R']:.3f} rad (default 0.3)")
  assert abs(mean["knee_stance_L"] - 0.3) < 0.1
  print(f"  pelvis tilt {mean['pelvis_tilt_deg']:.2f} deg, torso tilt {mean['torso_tilt_deg']:.2f} deg")
  assert mean["pelvis_tilt_deg"] < 10 and mean["torso_tilt_deg"] < 10
  print(f"  standing speed error {mean['err_lin_standing']:.3f} m/s")
  assert mean["err_lin_standing"] < 0.3
  for key in ("lim_frac_L_knee", "lim_frac_R_knee", "tau_sat_L_knee"):
    assert mean[key] == 0.0, f"{key} should be 0 when standing at the default pose"
  frac = {k: mean[k] for k in mean if k.startswith("tau_frac_")}
  top = max(frac, key=frac.get)
  print(f"  highest mean torque use: {top[9:]} at {frac[top]:.0%} of its limit")
  assert all(0.0 <= f <= 1.0 + 1e-6 for f in frac.values())
