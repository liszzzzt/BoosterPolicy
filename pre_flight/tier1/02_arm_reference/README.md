# 02 Arm reference

The arm reference generator stands in for MoveIt during training. With the
robots hoisted (no falls), this checks: the alpha schedule (0 until iteration
2,000, 0.3 at 4,000, 0.6 at 8,000); arms do not move at alpha 0; with alpha 0.6
for 8 s, no joint exceeds 1 rad/s, accelerations stay small (minimum-jerk), all
targets stay within soft limits, the +0.1 s and +0.3 s previews equal what the
reference really does 5 and 15 steps later, and only active arms move; the arm
PD follows the reference; and the 30% "both arms still" / 70% "arm active"
selection. Run 4: with pose probability 1, every new target is a kitchen pose
(right arm mirrored) within 0.15 rad, inside the soft limits; in a mirrored
robot the right arm reference equals the mirrored left arm at every moment.
