# Round 1: conditions A, B, C (2026-11-26, sim only)

One round of the proposal's experiment, at matched compute: each condition tried 1500 extra demonstration scenes on
top of the same base (demos/place_slow.npz, 4 666 / 4 163 / 4 524 demos after the round), 3 behaviour-cloning copies
(seeds 0-2), the best kept by loop.py on its own validation. Trained on an RTX 5080 laptop GPU (~18 min a copy).

| Condition | Extra scenes from | Kept / tried | Failures learned from |
|---|---|---|---|
| A | random scenes | 1041 / 1500 | (none) |
| B | variations of policy-slow's sim failures (`real_runs/20261125-212428-simfail`, 400 attempts) | 538 / 1500 | 125 |
| C | variations of real failures triaged policy weakness or borderline (`trials_v2.csv` `sim_near`) | 899 / 1500 | 15 (of 40) |

## Common comparison (`failure_loop/compare.py`, every policy on the same scenes)

Placed, %, with a 95 % interval (normal approximation):

| | test (400) | real_C (200) | real_all (200) | sim_B (200) | tip_test (200) | tip_real (49) |
|---|---|---|---|---|---|---|
| policy-slow | 69.8 ± 4.5 | 38.5 ± 6.7 | 57.5 ± 6.9 | 38.0 ± 6.7 | 17.5 ± 5.3 | 26.5 ± 12.4 |
| A uniform | 71.2 ± 4.4 | 34.0 ± 6.6 | 56.0 ± 6.9 | 40.0 ± 6.8 | 15.5 ± 5.0 | 4.1 ± 5.5 |
| B sim failures | 71.8 ± 4.4 | 58.5 ± 6.8 | 66.5 ± 6.5 | 40.5 ± 6.8 | 15.5 ± 5.0 | 8.2 ± 7.7 |
| C real failures | 61.5 ± 4.8 | 69.0 ± 6.4 | 73.0 ± 6.2 | 38.0 ± 6.7 | 22.5 ± 5.8 | 8.2 ± 7.7 |

- test: random scenes from the test seeds (10000+), never used to make or pick a copy.
- real_C / real_all: fresh variations (seed 900000) of the 15 real failures C learned from / of all 40 completed real
  failures. sim_B: of B's 125 sim failures. These four run in the real-arm view (tracked_place.TrackedPlaceEnv).
- tip_test / tip_real: random test scenes / the 49 logged real scenes on the sim arm carrying the real arm's measured
  tip error (tip_error.json).

## Reading

- On scenes like the real failures, C > B > A: 69.0 vs 58.5 vs 34.0 (real_C), 73.0 vs 66.5 vs 56.0 (real_all).
  Learning from real failures helps most where the real arm failed; sim failures help part of the way.
- C costs ordinary scenes: 61.5 vs ~70 on test. All of C's extra scenes were failure variations; the proposal's
  fixed mixture of uniform and failure scenes is the next round to run.
- B did not improve on its own sim failures (~38-40 for all): the script itself fails many of those scenes (538 of
  1500 kept).
- None of the retrained copies helps against the arm's measured tip error; on the 49 real scenes they score below
  policy-slow (n = 49, wide intervals). The triage said so: most real failures are a calibration gap, not a policy
  weakness, and more practice in an exact sim doesn't fix it.

## Caveats

One round, sim only, best of 3 copies per condition. C's copy was picked on variations of its own failures (another
seed), a small home advantage on real_C; real_all is the fairer column. Intervals are per cell; a paired test on the
shared scenes (compare.json `hits`) would be the proper check. Not yet tested on the real arm.

Files: `compare.json` (every episode's result), `loop_*.json` (loop.py's reports), `pipeline.log` (run_abc.ps1).
