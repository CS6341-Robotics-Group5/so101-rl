# Place training ledger

Every place training run, what changed, and what we learned. Newest last. Same rules as the [lift ledger](lift-ledger.md).

**How runs are scored:** 50 scenes never used in training (seeds 10000–10049), normal start (vial lying on the mat, `pregrasp = prehover = 0`). Success at the end of the 10 s episode = `place.is_placed`: released, cap up, within 1.5 cm of the target slot, lower end ≥ 3 cm inside, still, rack not moved. Ties are broken with 200 scenes. Watch a few success videos before trusting a number.

TensorBoard's `rollout/success_rate` includes the head-start episodes, so it reads high.

## Baselines (no learning)

| What | Result |
|---|---|
| Scripted pick-and-place, 20 random scenes (notebook 04) | 19/20 |
| Untrained (random) policy | 0 % |

## Runs

| # | Run folder | Change from the previous run | Steps, time | Real test | What we learned |
|---|---|---|---|---|---|
| 1 | `place_s0_20261004-192211` | First run: spec reward, `--pregrasp 0.2 --prehover 0.2` | stopped at ~22M, 1.5 h | 0 % | Learned grip → lift → turn upright → line up over the slot (0.1–1.9 mm off center in prehover starts), then **hovered**: reward flat at ~1,900 from 11M. Going down lost lift reward and earned nothing until the vial's bottom passed the rack top. Fix: once lined up, lift counts as done and "down" pays all the way from 3 cm above the rack |
