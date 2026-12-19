# 08 Diagnostics

Run 2 adds training diagnostics: per-joint limit and torque use, gait, upper
body and per-step tracking error (see `mjlab_t2/velocity/mdp/diagnostics.py`).
This checks that all of them are registered with mjlab's metrics manager, and
that after 0.6 s of standing with zero output they are finite and sensible:
knee angle near the 0.3 rad default, pelvis and torso nearly upright, small
standing speed error, no knee limit or torque saturation, torque fractions
between 0 and 1.
