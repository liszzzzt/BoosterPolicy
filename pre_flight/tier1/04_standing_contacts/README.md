# 04 Standing contacts

Robots stand on the floor with zero policy output for 0.6 s. Checks: no robot
falls, trunk stays near 0.979 m, both feet report contact, the vertical foot
force equals the robot's weight (±10%), no self-contact, every reward term is
finite (each term is called directly, since mjlab replaces NaN rewards by 0),
and the standing-stance reward is close to 1. Also checks sole heights and air
time, and the default sole spacing used by the stance reward. The last test
prints how many zero-output robots tip over within 3 s (information only).
