# lift-tracked (fine-tuned lift-v1), v2

v2 (2026-10-17): v1 trained a further 30M steps (48M -> 78M) after the sim gripper got the real arm's 50 % torque limit
(which also makes the jaw close at the real speed) and the tracker the real arm's grasp rule. Command: `train.py --task
lift-tracked --resume policy-tracked --pregrasp 0.3 --envs 8 --steps 3e7 --seed 0`, run
`runs/lift-tracked_s0_20261016-230945` (final model).

Sim, `real.py` loop with the tracker, 100 poses: **61/100** on held-out test poses (seeds 10000+); on validation poses
(20000+) 60/100, v1 in the same sim 57/100, the 58M / 68M checkpoints 59 / 61. The retrain mostly keeps v1's level
under the slower jaw rather than improving on it.

v1 (2026-10-07): lift-v1 trained 10M steps (38M -> 48M) in `TrackedLiftEnv` (one noisy detection, then `VialTracker`):
63/100 in the old sim (lift-v1: 51/100). Use with `real.py run --policy policy-tracked ...`.
