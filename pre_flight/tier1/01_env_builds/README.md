# 01 Environment builds

Builds `Mjlab-T2-Velocity-Flat` and compares it with the spec: the observation
terms and sizes of actor (128) and critic (146), in order; the 15 policy outputs
and their order and scales (0.25 × effort / kp); nominal kp, kd and torque limits
for all 31 actuators; physics 5 ms, policy 20 ms, episode 20 s; and that startup
randomization (foot friction 0.3–1.6, kd) differs between robots.
