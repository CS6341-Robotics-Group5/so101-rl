# Puck ledger

Lab and offline log for the sling-puck task (`puck/`): shoot a puck through the divider gap with the rubber band.
The vial task's log is `real-ledger.md`; the first two puck sessions (21 and 22, 12-04 to 12-08) are written up there.
Correction to Session 22: 10 M training steps take ~40 min on 4 cores, not ~3 h.

Board frame: x along the board from the robot's end wall, y across (+y = wall-camera side), band at x = 50 mm,
divider at 165 mm. Stock gap 34 mm; printed red divider 50 mm. Puck 24 mm across, 2.6 g.

## Session 23 · 2026-12-11 · first shot through the gap

**Result: 1 of 22 through** (34 mm gap, `puck_light_narrow`). Logs: `puck/real_runs/20261211-*`.

- *Jaw marker reattached.* The marker now sits ~70 mm from the tip (53 mm on 12-08), so the tip reading is more
  sensitive to the jaw's pose (~5 mm jitter). `JAW_TIP_UV` re-picked from 28 frames of a shot, jaw down. A first pick
  from one frame with the jaw raised was ~2 cm off (shot missed and circled, `151226`).
- *`--seconds`.* The policy does not see the clock; more time lets it nudge the puck to its spot and retry. A 20 s
  shot went through where 6 s shots had not.
- *What the policy does.* Direct pull for a puck at y = -10 to -5 mm; otherwise it nudges the puck there first.
  Release = slide the jaw sideways toward +y.
- *Offline that night.* Jaw-puck friction randomised 0.01-0.6 in sim (it was frictionless) and half the sim starts
  drawn near the 21 real failing starts (`puck/fail_starts.json`). Retrain = `puck_light_fric`, 77.5 % in that sim.
  Friction alone costs success in sim but bends the release only 3-8 deg.

## Session 24 · 2026-12-13 · the release is crooked, and why

**Result, `puck_light_fric`, 20 s shots:** 34 mm gap 1 of 3 (`161747`); printed 50 mm gap 3 of 10 (`162908`);
`165454` 0 of 4 (recorded as 34 mm; divider not confirmed). Logs: `puck/real_runs/20261213-*`.

- *The miss.* 26 real releases over 12-11 and 12-13: median 17 deg off toward the far side (-y), 22 of 26 to that
  side, most reach the divider 5-7 cm off centre. A wider gap alone does not fix it.
- *Cause, from a phone video.* As the jaw slides off toward +y, the band squeezes the puck out toward -y, like a
  pip between fingers. The sim's band was a rigid shallow V cup that holds the puck sideways; the real band does not.
- *Runner.* 2 s more video after a win; `gap_mm` saved in `setup.json` (`PUCK_GAP_MM=50` for the red divider).
- *Found afterwards.* The real loop runs at ~10 steps a second, not the 20 it aims for (400 steps took 41 s). So
  "20 s" was ~40 s, the camera log cannot resolve the puck's speed, and the runner told the policy twice the true
  puck speed. The runner now uses and logs the true step time (`dt`); untested on the arm. In sim, 10 vs 20 steps a
  second makes no difference to `puck_light_fric` (81 vs 80 of 100).

## Offline · 2026-12-13 night / 12-14 · three band models

`puck_light_fric` in each sim (`PUCK_BAND`), against its real ~15 % and -17 deg:

| Band model | Through | Release | Verdict |
|---|---|---|---|
| `v`: rigid V cup (old) | 77-80 % | +3 deg | far too easy |
| `wrap`: frictionless string round the puck | 0 % | -15 deg | right angle, but nothing wins |
| `flat`: bar that grips by friction, grip randomised 0.03-0.3 | 15 % | -10 deg at grip 0.05, -1 at 0.2 | closest |

- *`wrap` is too slippery.* A puck 5 mm off centre squirts out during the pull; on the real board 5-10 mm off pulls
  fine. Hand-scripted shots: a lift release is straight (within 1-5 deg) but weak once jaw friction is on (the jaw
  drags the puck up, as on 12-08); a slide release is 17-29 deg off. No reliable winning move found.
- *Training on `wrap` failed twice.* Fine-tunes from `puck_light_fric`: 1 and 0 of 100 (`puck_wrap_g34`, `_g50`).
  Its action noise had shrunk to 0.06, so it never tried a new release. `train.py --explore` (noise back to 0.5, full
  learning rate) did not help on `wrap`: still no wins after 4 M steps.
- *Band stiffness.* The camera cannot give a refit (see above). Against the original hand measurements the `wrap`
  band is ~25 % too stiff (`PUCK_K=16` fits). Dropped as a training variant: small next to the band-grip question.
- *Training on `flat`:* `puck_flat_g50` (50 mm gap, `--explore`, 30 M steps), then `puck_flat_g34` (34 mm, 15 M,
  from the first). At 3.7 M steps the first is winning in training (mean reward +3.5; the failed runs sat at -1.2).
  `puck_flat_g50` checkpoints on the flat sim, 100 shots each (through 50 mm / through 34 mm / signed median angle):
  5 M 64 / 33 / -6.0°; 10 M 62 / 44 / -5.3°; **15 M 74 / 51 / -4.3°**; 20 M 72 / 49 / -4.3°; 25 M 65 / 48 / -4.9°.
  Baseline `puck_light_fric` on the same sim: 15 % through 34 mm. Levelled off after 15 M; differences between
  15 M and 25 M are within 100-shot noise (±10). Final (30 M, `latest.zip`): 72 / 40 / -4.3°, no better. Use `ckpt_15000000_steps.zip`. `puck_flat_g34` was stopped at 5 M on 12-14 (same flaw as its parent; never scored).

## Session 25 · 2026-12-14 · last lab session with follower 1: nothing works reliably; two real failures found

Red 50 mm divider throughout. Runs `real_runs/20261214-*`.

| Run | Policy | Step time | Through | Note |
|---|---|---|---|---|
| 123412 | `puck_flat_g50` 15 M | 0.123 s | 0 of 5 | loop slowed by a training job |
| 125329 | `puck_light_fric` | 0.140 s | 0 of 7 | loop slowed by a training job |
| 131418 | `puck_light_fric` | 0.095 s | 0 of 5 | starts 45-60 mm off centre on 3 |
| 132615-134053 | `puck_light_fric`, grid | 0.10 s | 4 of 14 | by start y: +30: 0/3, +15: 1/4, 0: 0/2, -15: 1/3, -30: 2/2 |
| 143526, 143737 | `puck_fg1` | 0.10 s | 0 of 1 (+2 killed) | no visible change in behaviour |

Shots killed by hand (arm pressing on the divider) have a step log but no line in `results.txt`.

**Found.**
- *A training job slows the robot.* Training on ~6 cores stretched the control step from 0.095 s to 0.12-0.14 s
  (the runner needs CPU for the camera and YOLO). Both policies went 0 of 12 under it. In sim `puck_flat_g50` drops
  from 42/60 to 27/60 at 0.125 s per step; `puck_light_fric` does not care between 10 and 20 Hz. **Never train while shooting.**
- *The detector takes the gripper for the puck.* While the jaw covers the puck, YOLO reports a "puck" on the blue
  gripper body, ~(+20, -100) mm from the jaw tip (board y about -70). The policy sees the puck jump away mid-pull.
  Jumps over 30 mm: 90 in 2138 seen steps on 12-13, 125 in 2097 on 12-14.
- *An off-centre push squirts the puck out.* On a centred start the jaw meets the puck 8-10 mm off centre (by its
  own estimate) and the puck slips sideways past the jaw rather than going back into the band; the arm repeats this
  for the whole shot (133510 shot003). The `v` cup sim forgives this; `flat` does not.
- *The real wins are not the sim's wins.* In sim `puck_light_fric` wins by releasing within 5 mm of the centre line,
  straight. On the board 3 of its 4 wins started on the -y side and were shot from far off centre.
- *The arm presses on the divider* when the puck sits against it: jaw tip seen at x = 152-171 mm, divider at 165.

**Changed.**
- `sim.py`: false sightings. On a hidden step near the jaw, with probability `p_false` (0-0.3 per episode), the
  puck is reported at jaw + (20, -100) mm, 15 mm spread. `fail_starts.json`: +17 missed starts from 12-14 (38 in all).
- `run_real.py`: live puck position before each shot (Enter in the terminal shoots); asks through / missed after
  each shot and marks where the camera disagreed; first-step velocity bug fixed (dt floor 0.05 s; it fed 3 m/s on
  step 0 in every 12-14 shot before 13:26); jaw target held 20 mm short of the divider.

**Retrains (sim, 100 shots, 50 mm gap, with false sightings and the 38 fail starts).**

| Policy | Sim | Before | After |
|---|---|---|---|
| `puck_fg1` (from `puck_light_fric`, 8 M) | `v` | 59 | 69 |
| `puck_flat_fg1` (from `puck_flat_g50` 15 M, 3 M) | `flat` | 35 | 41 |
| `puck_flat_slow` (from `puck_flat_g50` 15 M, 4 M at 0.125 s steps; no false sightings) | `flat` | 27/60 | 57/100 |

Adding the real failures to the sim cut its own predictions: `puck_light_fric` ~78 -> 59, `puck_flat_g50` 74 -> 35.
`puck_flat_fg1` and `puck_flat_slow` were never shot on the board.

**Status.** Dropped from the final report. Follower 1 returned; the task can continue on follower 2.

**If continued.**
1. Detector: retrain YOLO with gripper images as negatives (root cause of the false sightings).
2. Band grip: film releases at 240 fps and fit `flat`'s grip to them; hang known weights for the stiffness.
3. Optional hardware change: a printed cup on the band, so the real band holds the puck as the `v` sim does
   (changes the board to match the model; not a modelling fix).
4. Then retrain on `flat` with false sightings and test on the 5-position grid, 3+ shots each, no training running.
