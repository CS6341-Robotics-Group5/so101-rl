# Camera error at the vial in the replays (2026-11-26, `failure_loop/camera_test.py`)

What a grasp depends on is the arm's error relative to the camera at the vial: the policy drives the tip the arm
believes in onto the vial the camera reports. The vial touch reading (`lift/touch_cam/readings.json` "vial_top",
truth = the camera's vial) measures it: believed tip - camera vial = **+2.3 cm fwd, -3.0 cm left**. The tip-error
model (`tip_error.json`) gives +1.8, -1.9 there, so the replay was missing **-0.5 fwd, +1.1 left** of camera error.
Given to the sim as an error in the policy's vial estimate (sim arm with the tip error, ideal servos, policy-slow), on
the 49 completed real attempts (9 placed, 25 missed grasps, 1 dropped); plus a sweep of constant errors
(fwd -2..2, left -3..3 cm). Raw: `camera_test_20261126.json`.

Balanced = placed and failed scenes counted equally (50 % = no better than a coin flip).

| Estimate error | Balanced (placed vs not) | Real placed, sim placed | Real failed, sim failed | Real grasp failures that fail at the grasp in sim | Other scenes not failing at the grasp |
|---|---|---|---|---|---|
| none (before) | 54 % | 3 / 9 | 30 / 40 | 3 / 26 | 22 / 23 |
| measured (-0.5, +1.1) | 49 % | 1 / 9 | 35 / 40 | 17 / 26 | 8 / 23 |
| best of the 35 sweep points, placed vs not (-2, -3) | 68 % | 6 / 9 | 28 / 40 | 4 / 26 | 22 / 23 |
| best of the sweep, grasp stage (+2, +3) | 50 % | 0 / 9 | 40 / 40 | 23 / 26 | 10 / 23 |

(grasp failure: "missed grasp" or "dropped". In sim a 1-3 cm aim error mostly gives "dropped": the jaws catch the
vial, then lose it, where the real jaws closed on nothing.)

## Reading

- With the measured camera error, the sim's failures move to the grasp, as the real ones are: 17 of the 26 real grasp
  failures now fail at the grasp in sim (3 before).
- But it does it for nearly every scene: 15 of the 23 other scenes fail at the grasp too, and 8 of the 9 real
  successes fail. A constant error turns the grasp failure on or off for everyone; it can't say which attempts fail.
  No point of the sweep does both (the best placed-vs-not score, 68 %, is the best of 36 tries on 9 successes:
  weak evidence, and it reproduces 4 of 26 grasp failures).
- So what decided which real attempts missed is not in the replay. Likely candidates, from what is logged:
  - the error changes over the mat: the two mat-corner touches differ by 2.5 cm sideways (-1.1 left vs -3.6
    right), and there is one reading at the vial, so the replay uses one constant;
  - the replay doesn't know what each real run was told: hand corrections, `--tip-dz`, the wrist camera's vial,
    the gripper check's aim shift. Only the 2026-11-25 rows log their options, and the older ones used other settings;
  - the vial (the marked vial missed at the cap end, 2026-11-25), and sessions with different calibrations.

## What would close it

- An error map, not one number: touch readings on a grid over the mat (both the arm and the camera), so the replay
  uses the error where each vial was. The same readings are the arm calibration.
- Every real attempt logs everything the policy was given (it does since 2026-11-25: `options`, `check_*`), so later
  replays reproduce the run, not a clean version of it.
