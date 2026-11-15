# Direction 1: Real2Sim2Real (sim-trained policies, failure-guided loop)

Train lift and place in MuJoCo, run them on the real arm, rebuild the real failures in sim, retrain on them. Plan:
[../directions.md](../directions.md). Lab history (all directions): [../real-ledger.md](../real-ledger.md).

| File | What |
|---|---|
| [policies.html](policies.html) | Every lift and place policy, how each was made, what went wrong, options for robust RL, reading order for the code |
| [lift-ledger.md](lift-ledger.md) | Every lift training run (PPO) |
| [place-ledger.md](place-ledger.md) | Every place training run: pure PPO (runs 1–10), behaviour cloning, the failure-guided loop, place-wide |

## Status (2026-11-15)

- **Policies:** place = `lift_and_place/policy-slow/` (copied script at its own speed; 76 % on `real_place.py --sim`,
  not yet on the real arm). Lift only = `lift/policy-tracked/` (PPO; 61/100 sim, 19/52 real). place-wide (63.5 %) is
  kept as the baseline; place-v3 and lift-v1 are in `archive/` (see archive/README.md). Real place before policy-slow: 5/43.
- **Known flaw (2026-11-15):** while lowering the vial into the slot, the wrist-camera holder presses on the rack's top
  (20–30 N in sim, ~1 s per placement, 4 of 5 scenes checked). The script does it, so the copies do too. See
  place-ledger.md.
- **Brittleness measured:** with realistic per-episode errors (servo strength, calibration, camera offset) place-wide
  drops 67.5 → 15 % and lift-tracked 40 → 10 %.
- **Servo load:** both arms have 12 V servos, the rating the sim models (2.94 N m). The real shoulder lift still lags
  11–19° on every fast swing, at full torque.
- **Hardware:** the old follower's shoulder-lift gears failed on 2026-11-12 (session 9 in the lab ledger), after
  weeks of full-torque swings. Replace the servo; add servo-side torque / acceleration / speed limits.
- **Retraining with randomization (overnight 2026-11-12, no gain):** place = residual RL on frozen place-wide (`archive/lift_and_place/residual.py`);
  lift = lift-tracked fine-tuned with PPO (`archive/lift/robust.py`). Both in a randomized sim with a strain penalty.
- **Condition C (real failures) and the loop:** handed to the team; `lift_and_place/failure_loop/` (`fail2sim.py`, `loop.py`) runs it on policy-slow.
