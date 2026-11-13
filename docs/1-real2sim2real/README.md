# Direction 1: Real2Sim2Real (sim-trained policies, failure-guided loop)

Train lift and place in MuJoCo, run them on the real arm, rebuild the real failures in sim, retrain on them. Plan:
[../directions.md](../directions.md). Lab history (all directions): [../real-ledger.md](../real-ledger.md).

| File | What |
|---|---|
| [policies.html](policies.html) | Every lift and place policy, how each was made, what went wrong, options for robust RL, reading order for the code |
| [lift-ledger.md](lift-ledger.md) | Every lift training run (PPO) |
| [place-ledger.md](place-ledger.md) | Every place training run: pure PPO (runs 1–10), behaviour cloning, the failure-guided loop, place-wide |

## Status (2026-11-12)

- **Policies:** lift-tracked v2 (PPO; 61/100 sim, 19/52 real), place-v3 (copied script; 78.5 % narrow scenes,
  31 % on today's wide scenes), place-wide (copied script; 54–67 %). Real place: 5/38 before today, 0/5 today.
- **Brittleness measured:** with realistic per-episode errors (servo strength, calibration, camera offset) place-wide
  drops 67.5 → 15 % and lift-tracked 40 → 10 %.
- **Servo voltage:** the sim's servos are the 12 V rating (2.94 N m); the old follower these policies run on is
  7.4 V (~1.9 N m). The real arm lags 11–19° on every fast swing, at full torque.
- **Hardware:** the old follower's shoulder-lift gears failed on 2026-11-12 (session 9 in the lab ledger), after
  weeks of full-torque swings. Replace the servo; add servo-side torque / acceleration / speed limits.
- **Retraining for 7.4 V (overnight 2026-11-12):** place = residual RL on frozen place-wide (`lift_and_place/residual.py`);
  lift = lift-tracked fine-tuned with PPO (`lift/robust.py`). Both in a randomized sim with a strain penalty.
- **Condition C (real failures) and the loop:** handed to the team; `fail2sim.py` / `loop.py` exist.
