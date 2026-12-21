# 02 Arm reference

The arm reference generator stands in for MoveIt during training. With the
robots hoisted (no falls), this checks: the piecewise-linear alpha schedule; arms do not move at alpha 0; with alpha 0.6
for 8 s, no joint exceeds 1 rad/s, accelerations stay small (minimum-jerk), all
targets stay within soft limits, the +0.1 s and +0.3 s previews equal what the
reference really does 5 and 15 steps later, and only active arms move; the arm
PD follows the reference; and the 30% "both arms still" / 70% "arm active"
selection. Run 5: at alpha 1 every random target lies in the per-joint range
(RUN5_ARM_RANGES, right arm mirrored) and the samples reach both ends. Run 4
option (off in run 5): in a mirrored robot the right arm reference equals the
mirrored left arm at every moment.
