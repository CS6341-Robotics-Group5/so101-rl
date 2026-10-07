# lift-tracked (fine-tuned lift-v1)

lift-v1 trained a further 10M steps (38M -> 48M) in `TrackedLiftEnv`: it sees the vial the way the real arm does (one
noisy detection, then `VialTracker`). Command: `train.py --task lift-tracked --resume policy --pregrasp 0.3 --envs 8
--steps 1e7 --seed 0`, run `runs/lift-tracked_s0_20261007-152658` (final model).

Sim test, `real.py` loop with the tracker, 100 held-out poses (seeds 10000-10099): **63/100** (lift-v1: 51/100;
the 40M / 44M / 48M checkpoints: 59 / 60 / 58). Use it with `real.py run --policy policy-tracked ...`.
