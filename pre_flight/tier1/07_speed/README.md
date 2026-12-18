# 07 Speed (benchmark, not a test)

Finds where the simulation time goes. Builds the training environment once per
variant (each in its own process), steps it with random actions for 200 steps
and prints robot-steps per second, how often the contact solver ran out of
iterations, and the average number of solver rows per robot.

```bash
python pre_flight/tier1/07_speed/bench_speed.py        # 4096 robots, 6 variants, ~10 min
```

Variants: `baseline` (training config), `no_payload_evt` (no mid-episode payload
changes), `feet_condim4` / `feet_condim3` (4 or 3 foot contact directions instead
of Studio's 6), `palm_box` (box palm collision instead of the 23.6k-vertex mesh),
`all_three` (no payload event + condim 3 + palm box).

Sandbox CPU result with 16 robots (the GPU will differ, which is why this exists):
condim 4 feet ~1.1x faster, condim 3 ~1.3x; solver at its limit 2-7% of steps with
Studio's condim 6 feet vs under 1% with 3 or 4.
