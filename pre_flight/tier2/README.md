# Tier 2: smoke run

A 100-iteration training run on the 4090 (~4 minutes), then one script checks it.

| Folder | What it checks |
|---|---|
| `01_smoke_run` | No NaN in any logged number; every reward term logged; episode length and reward go up; the ONNX actor runs in ONNX Runtime (128 in, 15 out) and gives the same actions as the PyTorch checkpoint; ONNX metadata (joint order, action scale, default pose, kp) matches `t2_constants`; speed and the estimated time for 10,000 iterations |

## Run

```bash
source .venv/bin/activate
uv pip install onnxruntime        # once
train Mjlab-T2-Velocity-Flat --env.scene.num-envs 4096 --agent.max-iterations 100 --agent.logger tensorboard
python pre_flight/tier2/01_smoke_run/check_smoke_run.py
```

The script checks the newest run under `logs/rsl_rl/t2_velocity`; pass a run folder
to check another. Expected: `ALL PASSED`.
