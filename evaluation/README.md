# Evaluation

`eval_policy.py` checks a trained policy against the spec's success criteria
(section 11). It runs the exported **ONNX** actor, the file we would deploy, in
the training simulation, with domain randomization and observation noise on.

```bash
python evaluation/eval_policy.py                     # newest run under logs/rsl_rl/t2_velocity
python evaluation/eval_policy.py --onnx <file.onnx>  # a specific policy
```

Takes a few minutes on the 4090 with 512 robots. Options: `--envs N`,
`--no-noise` (observation noise off), `--scenarios walking stopping pushes payloads`
(run a subset), `--quick` (very short scenarios, smoke test only).

| Scenario | What happens | Checks |
|---|---|---|
| 1. Walking | 20 s of random commands (final ranges, 25% standing), arms at alpha 0.6, 0-2 kg payloads, training-strength pushes every 4-8 s | at most 5% of robots fall; mean speed error while moving < 0.10 m/s and turn-rate error < 0.15 rad/s. Also prints gait, upper body and a per-joint table (time past soft limit, mean torque as a share of the limit, time saturated) |
| 2. Stopping | walk 3 s with a random command, then stop; repeated until 100 stops | 1.5 s after the stop: front-back foot offset < 3 cm, spacing within 3 cm of default, foot yaw difference < 5 deg; then no further steps for 2.5 s while the arms keep moving. Pass: >= 95% of stops |
| 3. Pushes | 0.5 m/s horizontal kick in a random direction, while standing and while walking at 0.5 m/s | >= 95% of robots recover (no fall within 2 s) |
| 4. Payloads | 10 s of random commands with exactly 0, 1 and 2 kg in both hands, no pushes | at most 2% fall at each mass; tracking printed |

The table at the end lists every check with PASS/FAIL. Robots that fall reset
automatically and are not counted in later measurements of the same scenario.

The exported ONNX file has a fixed batch size of 1 (one robot, as deployed);
the script makes the batch size variable in memory for evaluation and leaves
the file unchanged.
