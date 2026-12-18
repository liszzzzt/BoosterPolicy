# 01 Smoke run

Checks a finished 100-iteration training run:

1. **Logs:** every logged number is finite, every reward term of the task appears,
   and mean episode length and mean reward are higher over the last 5 iterations
   than the first 5. Also prints the solver-at-limit rate and the action std.
2. **ONNX:** the exported actor loads in ONNX Runtime, takes 128 inputs and gives
   15 outputs, and matches the PyTorch checkpoint (rebuilt from its saved weights:
   input normalization, then the 512-256-128 ELU network) to within 1e-4 on 20
   random inputs. Its metadata (joint order, action scale, default pose, kp)
   matches `t2_constants`; that metadata is what deployment will read.
3. **Speed:** robot-steps per second, seconds per iteration, and hours for the
   full 10,000 iterations. Fails above 3 s per iteration.
