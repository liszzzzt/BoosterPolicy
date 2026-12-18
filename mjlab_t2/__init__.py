"""Booster T2 task package for mjlab: model, constants and training configs."""

# Import mjlab first when it is installed. mjlab loads our task module
# (mjlab_t2.velocity) through its entry point while it initializes; doing that
# here first avoids a circular import when someone imports
# mjlab_t2.t2_robot before mjlab. Tier 0 runs without mjlab, so it is optional.
try:
  import mjlab  # noqa: F401
except ImportError:
  pass
