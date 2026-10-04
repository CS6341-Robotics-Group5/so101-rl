# Lift training ledger

Every lift training run, what changed, and what we learned. Newest last.

**How runs are scored:** 50 vial poses never used in training (seeds 10000–10049), normal start (vial lying on the mat, `pregrasp=0`). Success at the end of the 7.5 s episode means the vial is grasped, touches only the hand, its **lower end** is at least 5 cm above its resting height, and it moves slower than 5 cm/s. Earlier rules were weaker; every run below was re-scored with this one ("real test").

TensorBoard's `rollout/success_rate` is not the real test: it uses training episodes, which include the easy pregrasp starts.

## Runs

| # | Run folder | Change from the previous run | Steps, time | Real test | What we learned |
|---|---|---|---|---|---|
| 1 | `lift_s0_20260924-163655` | First lift run. Success = vial **center** 5 cm up while grasped. Fixed learning rate | 20M, 2.25 h | **10 %** | It scored 36 % under its own rule, but most of those "successes" flung the vial or stood it on end |
| 2 | `lift_s0_20261003-160858` | Steady-hold rule (< 5 cm/s) + speed cost; learning rate decays to 0; bigger batches | 12M, 35 min | 0 % | Training success climbed 0 → 25 %, but by tipping the vial upright, not lifting it (found later) |
| 3 | `lift_s0_20261003-165206` | Same settings, 50M, 4 envs | stopped at 17.5M | 0 % | Stuck at "reach and touch" (reward ~740) from 4M on |
| 4 | `lift_s0_20261003-184550` | Same settings, 50M, 8 envs | stopped at 20.4M | 0 % | Same plateau. Not the env count, not the learning rate: lifting was found by luck, or never |
| 5 | `lift_s0_20261003-225030` | `--pregrasp 0.3` (30 % of episodes start grasped), resumed from run 2 | +50M, 2.5 h | 0 % | Scored 30 % under the center rule: **all 15 were upright vials** held 1–2 cm off the mat. Reward hack found |
| 6 | `lift_s0_20261004-074329` | Lift measured at the vial's **lower end**; fresh start, pregrasp 0.3 | 50M, 2 h | **42 %** | First real lifts. 44/50 reach a steady lift at some point, but the arm **jitters** (actions flip ±1 every step), so "steady" holds only on alternate steps |
| 7 | `lift_s0_20261004-095431` | Cost for changing the action (`SMOOTH = 0.1`), resumed from run 6 | +25M, 1.3 h | 48 % | Jitter still there: the habit was too ingrained to unlearn at a low, falling learning rate |
| 8 | `lift_s0_20261004-113258` | Same reward as run 7, **fresh start** | 50M, 2.2 h | 50 poses: 80 % at 9M, 88–96 % from 12M on, final 92 %. **Best: 38M, 94 % on 200 poses** → `policies/lift-v1/` | Jitter never forms. Vial held at 0.2 cm/s; 40/50 hold it still ≥ 2 s (9M). Training success 86 % by 4M, ~90 % later |

## Why run 8 worked

Three separate problems were stacked on top of each other. Each fix only showed its value once the one before it was in place.

1. **The success check could be faked (runs 1–5).** Height was measured at the vial's center. Standing a lying vial on end raises its center ~5 cm, so "grab one end, tip it up" counted as a lift, and it's much easier than a real lift. RL finds the easiest thing that scores. **Fix:** measure the lower end. Tipping no longer pays, so only real lifts do.
2. **Lifting was found by luck (runs 3–4).** The policy had to stumble into a grasp before it could ever see the lift reward. Most runs never did, and settled for the steady reward from reaching and touching. **Fix:** `--pregrasp 0.3` starts some episodes already holding the vial, so every training batch shows what lifting is worth.
3. **The arm jittered (runs 6–7).** Nothing in the reward said "move smoothly", so the policy flipped between full-strength actions every step. The vial shook at ~17 cm/s on every other step and failed the steady-hold rule half the time. So even a good hold earned the success reward only half the time, and the policy couldn't learn that holding still pays. **Fix:** a small cost for changing the action, **from the start**. Holding still now earns the full success reward every step, a clear signal, and training success jumped from ~40 % to ~86 %.

**Why "from the start" mattered (run 7 vs run 8):** run 7 added the same cost to run 6's already-trained policy. A resumed run continues the old learning-rate schedule, which was nearly finished (≈ 1e-4, falling to 0). That's enough to polish a policy, but not to unlearn a habit it has practiced for 50M steps. Starting fresh, the habit never forms.

## Lessons

- **Watch what a success looks like** before trusting the number (videos, the vial's tilt, how long it's held). Runs 1–5 looked like 25–50 % and were really ~0–10 %.
- **Score on a fixed test set with a normal start**, not the TensorBoard curve.
- **Reward fixes are best tested fresh.** Resuming carries the old habits along with the old skills.
- **One seed per run.** Differences of ±6 % (3 of 50 episodes) are noise.

## Open issues

- The saved policy curls the arm back toward its base and holds the vial 7–10 cm up, close to the robot.

- Some joints sit pushed against their limits while holding (constant full-strength actions). Harmless in sim; on the real arm the servos would strain against their end stops (Spec 3).
- The policy grabs near the cap and lifts the vial tilted up to ~40°, not with the scripted top-down grasp across the middle. Fine for lifting; revisit for placing in the rack.
