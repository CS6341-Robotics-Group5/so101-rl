# Direction 1: Real2Sim2Real (sim-trained policy, failure-guided loop)

Train pick-and-place in MuJoCo, run it on the real arm, rebuild the real failures in sim, retrain on them.
Lab history: [../real-ledger.md](../real-ledger.md). Every place training run: [place-ledger.md](place-ledger.md).

## Status (2026-12-10)

- **Policy on the arm:** `lift_and_place/policy-C-r2/`, round 2 of the failure-guided loop. Placed 17 of 33 first tries
  (52 %), against 10 of 38 (26 %) for the base `policy-slow`. Not a paired test.
- **What fixed the sideways misses below:** the wall camera reads a marker board on the wrist just before the grasp and the
  release, and shifts the target by the error it sees (the gripper check).
- **The loop:** in sim, retraining on real failures did no better than extra random scenes once 5 copies per condition were
  compared. Most real failures are sim gaps, which retraining on scenes can't fix.
- Failures, causes and fixes: [failures_and_fixes.md](../../lift_and_place/failure_loop/results/failures_and_fixes.md).

## Earlier status (2026-11-19)

- **Policy:** `lift_and_place/policy-slow/` (behaviour clone of the scripted expert; 66 % in sim with the real arm's
  view). Older policies and the lift-only PPO work are on the branch `yusuf-full`.
- **Real arm:** grasps miss ~3 cm to the left. The arm's own estimate of where its jaws are (forward kinematics from
  the joint readings) is ~3 cm off in the grasp pose; touch calibration brings it to 1.2 cm on jaws-down poses only.
  Both cameras agree with a tape measure to ~1.5 cm.
- **Fix in progress:** read the vial from the wrist camera (ArUco markers on the cap) during the grasp, so the vial is
  measured from the jaw and the arm's error cancels. In sim, feeding that reading to the existing policy raises
  placing from 26 % to 69 % with 2° joint / 1 cm camera errors. Needs a wrist camera mount that sees the cap during
  the grasp, then a retrain with the jaw-relative vial as input.
- **Tried, no gain:** randomized-dynamics retraining (residual RL 2–4 %, lift PPO fine-tune), PPO after the copy.
- **Failure loop:** `lift_and_place/failure_loop/` (`fail2sim.py`, `loop.py`) turns real failures from
  `real_runs/*/trials.csv` into sim scenes and retrains policy-slow on them.
