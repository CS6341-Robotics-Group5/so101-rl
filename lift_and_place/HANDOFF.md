# Handoff: place on the real arm with the gripper check

> **Kept as history (2026-11-25).** To run the arm now, use [DEMO_MAC.md](DEMO_MAC.md) or
> [DEMO_DAY_WINDOWS.md](DEMO_DAY_WINDOWS.md). Since this was written, the policy to run became `policy-C-r2`, the camera pose,
> jaw tip and pan calibration were redone, the check stops 4.5 cm above each spot, and the rack and vial have tighter
> positions. Results so far are in the [main README](../README.md).

Status as of 2026-11-25. `policy-slow` picks up a lying vial and places it upright in rack slot 0. The wall camera corrects the aim twice per attempt. Latest batch: **2 of 3 placed** (`real_runs/20261125-173604`).

## How it works (30 seconds)

1. The wall camera finds the vial (blob shape, plus cap markers) and the rack (yellow).
2. A sim preview runs the policy on that scene first. If it fails in sim, the attempt is skipped.
3. **Gripper check:** before the grasp and again before the release, the arm stops 2.5 cm above the spot. The wall camera reads the FidEx board on the wrist (9 markers, facing the robot's left), sees where the jaw tip really is, and shifts the target by the difference. This cancels most servo calibration error, which is why it places now and didn't before.
4. The policy runs. You label the result. Everything is logged to `lift_and_place/real_runs/<time>/`.

## Current setup (don't change these)

- **Wall camera** on the clamp stand, robot's left, locked. Its pose is in `lift/camera.json` (corner-drag from 2026-11-25). **If the camera moves, redo the corner-drag** (see below) or the checks get rejected.
- **Lens calibration** for the checks: `lift/wall_720.json` (1280×720).
- **Arm:** follower 1, `lab_follower`, port `/dev/tty.usbmodem5A7A0563651`. Joint calibration: `lift/real_cal.json`.
- **FidEx wrist board** (left-facing, hot glued). It's the only board the camera uses, so keep it flat and firm. The right-facing shell snapped and isn't needed.

## Run it

```
cd lift_and_place
uv run python real_place.py --port /dev/tty.usbmodem5A7A0563651 --camera 0 --gripper-check --intrinsics wall_720.json --episodes 5
```

Close the wizard first if it's open: only one program can use the camera at a time.

## Where to put things

All distances are in cm from the **center of the arm's round turntable**. "Forward" is the direction the arm reaches over the mat; "left" is the robot's own left, which is the camera side.

| Item | Position | What worked |
|---|---|---|
| Rack | Its corner nearest the robot and farthest from the camera at **17–22 fwd, 4–10 left**. Square to the robot (under 5°). | 18.2 fwd 4.3 left; 17.4 fwd 4.2 left |
| Vial | Lying down, **17–22 fwd, 0–10 right**, any direction, 2 cm or more from the rack. | 20.8 fwd 4.9 right; 17.9 fwd 6.2 right |

- Target slot 0 (default) is the hole next to that rack corner.
- Rack corner closer than about 17 cm forward: the grasp missed (episode 2).
- The run prints what the camera found before it moves. Adjust and retry if a number is off.

## Each attempt

1. Place the vial and rack, hands clear, then press Enter. The camera looks.
2. The sim preview says `placed` or `FAILS`. On FAILS, press Enter to skip and move things.
3. Press Enter to start. Then press Enter at each gripper check, keeping your hands out of the camera view.
4. Afterwards, press Enter to park, answer y/n (is the vial standing in the slot?), and optionally type a note.

## Reading the output

| You see | Meaning or fix |
|---|---|
| `wrist 8, ... 1.0 px rms` | Good check (needs 4+ markers and 2 px or less) |
| `vial moved +2.1 fwd -0.6 left` | The correction applied. About +2 cm fwd every time is normal for this arm. |
| `more than 4 cm: not trusted` | The camera moved: redo the corner-drag |
| Fewer than 4 markers, or `too high` | Board blocked by a cable or a hand, or out of view. That attempt runs uncorrected. |
| `rack marker not seen` | Fine: the height comes from `camera.json` instead |
| `no vial found` | Vial hidden, off the mat, or its cap markers not visible |
| `There is no status packet` | Servo bus: check the 12 V supply and the cables, then power-cycle the arm |
| Cap direction wrong in the wall picture | Skip, then rerun with `--cap <deg>` |

## If the camera moves: corner-drag

```
cd lift_and_place && uv run python wizard.py     # opens http://127.0.0.1:8765
```

Open the calibration step, drag the 4 mat corners onto the real ones, save, then **Ctrl-C the wizard** before running.

## Before running a different policy (e.g. SmolVLA)

An image-based policy learned from the camera positions in its own demos. Put the cameras back where they were for those demos. The FidEx wrist board also changes what the wrist looks like; it's hot glue, so it peels off.

## Next steps

1. **More runs** with the rack corner at 17–22 fwd, to get a real success rate. Commit `real_runs/` after each batch.
2. **Table board** (code is done, not used yet): print `lift/table_board.png` at 100%, tape it flat on the table in the camera's view (right of the mat, below the base), measure one of its 4 black squares, then run once:
   ```
   cd lift && uv run python vision.py table --camera 0 --size <cm>
   ```
   After that the camera finds its own pose every frame, so moving it no longer needs a corner-drag. Test it by moving the camera between two runs.
3. **The steady +2 cm forward correction** points to a servo calibration offset. Not urgent, since the check removes it, but a `real.py touch` refresh could shrink it.

## More detail

- Ledger, "Camera and FidEx" tab: https://claude.ai/artifact/Fd5SgNfUbtYyEv7HY3asXu
- Code: `lift_and_place/real_place.py` (search `gripper_check`), `lift/vision.py` (`table_pose`), `lift/fidex_so101.py`.
- Run logs: `lift_and_place/real_runs/` (`trials.csv` plus videos and the check pictures in each folder).
