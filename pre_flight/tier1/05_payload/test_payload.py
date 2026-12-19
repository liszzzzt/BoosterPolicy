"""05 - Payload schedule (run-1 iterations, scaled to this run's length):
none before 5,000, up to 1 kg until 7,500, up to 2 kg after; each hand loaded with probability 0.5; centre of mass
within 5 cm of the palm; the critic sees the masses."""

import pytest
import torch

from mjlab_t2 import t2_constants as C
from mjlab_t2.velocity import mdp as t2_mdp
from mjlab_t2.velocity.env_cfgs import it, sched


@pytest.fixture
def payload(fresh):
  env = fresh
  cfg = env.event_manager.get_term_cfg("payload_reset")
  robot = env.scene["robot"]
  local, _ = robot.find_bodies(list(C.PAYLOAD_BODIES.values()), preserve_order=True)
  ids = robot.indexing.body_ids[torch.tensor(local, device=env.device)]
  saved = env.common_step_counter

  def sample(iteration, rounds=200):
    env.common_step_counter = it(iteration)
    masses, offsets = [], []
    for _ in range(rounds):
      t2_mdp.payload_mass(env, None, **cfg.params)
      masses.append(env.sim.model.body_mass[:, ids].clone())
      offsets.append(env.sim.model.body_ipos[:, ids].clone())
    return torch.stack(masses), torch.stack(offsets)

  yield env, sample, ids
  env.common_step_counter = saved
  env.sim.model.body_mass[:, ids] = 0.0
  env.sim.model.body_ipos[:, ids] = 0.0


def test_schedule(payload):
  env, sample, _ = payload
  m, _ = sample(0, rounds=5)
  assert (m == 0).all(), "no payload before the first payload stage"
  m, _ = sample(sched(5000) - 1, rounds=5)
  assert (m == 0).all()
  m1, _ = sample(sched(6000))
  m2, _ = sample(sched(9000))
  print(f"  it {sched(6000):.0f}: max {m1.max():.3f} kg, loaded {(m1 > 0).float().mean():.3f}")
  print(f"  it {sched(9000):.0f}: max {m2.max():.3f} kg, loaded {(m2 > 0).float().mean():.3f}")
  assert m1.max() <= 1.0 and m1.max() > 0.9
  assert m2.max() <= 2.0 and m2.max() > 1.8
  assert abs((m2 > 0).float().mean().item() - 0.5) < 0.05


def test_offset_within_5cm(payload):
  env, sample, _ = payload
  _, off = sample(sched(9000))
  r = off.norm(dim=-1)
  print(f"  payload CoM offset: max {r.max() * 100:.2f} cm, mean {r.mean() * 100:.2f} cm")
  assert r.max() <= 0.05 + 1e-6


def test_critic_sees_payload(payload):
  env, sample, ids = payload
  sample(sched(9000), rounds=1)
  obs = t2_mdp.payload_masses(env)
  assert torch.allclose(obs, env.sim.model.body_mass[:, ids])
