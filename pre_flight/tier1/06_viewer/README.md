# 06 Viewer

Not a test. Opens the task in mjlab's viewer with a policy that outputs zeros,
so you can see the robot, the arm reference motion (play mode uses alpha 0.6),
contacts and commands. Expect the robot to tip over after a few seconds.

```bash
play Mjlab-T2-Velocity-Flat --agent zero --num-envs 4
```

To keep robots from resetting after they tip over, add `--no-terminations`.
To watch a trained policy: `play Mjlab-T2-Velocity-Flat --checkpoint-file latest`
(newest run under `logs/rsl_rl/t2_velocity`, highest-numbered checkpoint; or give a
`model_<N>.pt` path instead of `latest`). Play mode moves the arms at full
amplitude (alpha 0.6). A policy trained for fewer than ~4,000 iterations has not
learned arm motion yet; keep the arms still with:

```bash
T2_PLAY_ARM_ALPHA=0 play Mjlab-T2-Velocity-Flat --num-envs 4 --checkpoint-file latest
```

Things worth looking at: arms moving smoothly, never through the body; both
feet flat on the floor at the start; the robot standing at the right height.
