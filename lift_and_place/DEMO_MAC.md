# Run the vial demo on the real arm from a MacBook

The demo: **policy-C-r2** picks up the lying vial and stands it in rack slot 0. Before the grasp and before the
release, the arm stops and the wall camera checks where the gripper really is (the "gripper check").
This setup placed 6 of 8 on 2026-12-07 and 4 of 12 in the demo session on 12-08 and 12-10 (why: `docs/real-ledger.md`).

Prefer buttons to commands? After "Once per laptop", run `uv run python wizard.py` in `lift_and_place`, open
http://127.0.0.1:8765 and pick **Demo (policy-C-r2)**. It does steps 2 to 4 below.

## Once per laptop

```bash
# 1. Install uv (Python manager), then open a new Terminal window
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Get the code (branch robot-board) and install everything (a few minutes)
git clone -b robot-board https://github.com/CS6341-Robotics-Group5/so101-rl.git
cd so101-rl
uv sync

# 3. Copy the arm's motor calibration to where LeRobot looks for it
mkdir -p ~/.cache/huggingface/lerobot/calibration/robots/so_follower
cp lift/calibration/lab_follower.json ~/.cache/huggingface/lerobot/calibration/robots/so_follower/

# 4. Test the install without the arm: 3 attempts on a simulated arm
cd lift_and_place
uv run python real_place.py --sim --episodes 3 --policy policy-C-r2
```

**Never run `lerobot-calibrate` on this arm**, and don't edit `lift/real_cal.json`. Both would undo the calibration
the demo depends on.

The first time a camera opens, macOS asks to let Terminal use it: allow it, then restart Terminal. If you missed the
prompt: System Settings → Privacy & Security → Camera.

## Each session

Setup on the table, before you start: the arm (follower 1) on its 12 V supply, USB into your Mac. The wall camera
(Logitech C920) in its clamp stand on the robot's left; **don't move it**. The rack and the table board on their tape.
The plain blue-cap vial.

Measurements, if anything was moved:
- **Camera mount:** the smallest end of the camera's base mount sits **98 mm from the edge of the white board**.
- **Rack and vial:** don't measure, use the live guide (step 2). For reference, from the center of the arm's
  turntable: the rack's corner nearest the robot is 19.2 cm forward and 7.0 cm left (camera side), within 0.8 cm, square
  to the robot; the vial lies 19–23 cm forward, 2–9 cm right.

If the camera mount was moved, put it back at 98 mm and run step 3: if the correction reads 2.5 cm or more
sideways, the camera's saved pose (`lift/camera.json`) no longer matches; tell Hammad.

All commands run from `so101-rl/lift_and_place`.

```bash
# 1. Get the latest code and find the arm's port
git pull
ls /dev/tty.usbmodem*            # e.g. /dev/tty.usbmodem5A7A0563651
export PORT=/dev/tty.usbmodem5A7A0563651     # paste yours here
```

```bash
# 2. Place the rack and the vial with the live guide (camera only, the arm doesn't move)
uv run python place_guide.py --camera 0      # open http://127.0.0.1:8770
```
- If the page shows your MacBook's own camera, press Ctrl+C and rerun with `--camera 1`. Use that number in every
  command below.
- Move the rack until its orange outline sits on the green target. Put the vial inside the cyan band (19–23 cm out),
  lying down, cap pointing away from the robot, 2 cm or more from the rack.
- **Press Ctrl+C to stop the guide** before step 3: only one program can use the camera.

```bash
# 3. Check the calibration (the arm moves to two stops above the vial and the rack, then holds; no grasp)
uv run python real_place.py --port $PORT --camera 0 --wrist -1 --gripper-check --intrinsics wall_720.json \
  --vial-id plain --policy policy-C-r2 --check-dz-offset 0.8 --stop-after 1 --episodes 1 --session check
```
`--check-dz-offset 0.8` makes up for the wall camera's angle since 12-10. Drop it here and in step 4 once the camera is
re-aimed.

Look at the two corrections it prints. Good is about +1 to +2 cm forward and under 1 cm sideways at the vial, and
about +2.5 cm forward and about −1 cm sideways at the rack. **If either reads 2.5 cm or more sideways, or says
"gripper check: more than 4 cm: not trusted", stop and tell Hammad.** The arm's base or the camera has moved.

```bash
# 4. The demo: one attempt per command (press the up arrow to run it again)
uv run python real_place.py --port $PORT --camera 0 --wrist -1 --gripper-check --intrinsics wall_720.json \
  --vial-id plain --retry --policy policy-C-r2 --check-dz-offset 0.8 --episodes 1 --session demo
```
What it asks, in order:
1. Vial and rack on the mat, hands clear → **Enter**. The camera finds them and runs the attempt in sim first.
2. If the sim run fails, press **Enter** to skip, move the vial nearer (step 2's band), and run again.
3. It prints where it found the vial and the rack. If they look right, **Enter** starts the real run
   (**s** + Enter skips).
4. **Enter** at each of the two gripper checks. Keep your hands out of the camera's view.
5. Afterwards answer **y/n** (is the vial standing in the slot?) and type a short note if it failed.
6. If the grasp missed, it offers one retry from where the vial lies: only if it lies flat on the mat.

Between attempts: if the `servo peaks:` line shows over 55 °C, wait 3–5 minutes.

## If something goes wrong

| What happens | What to do |
|---|---|
| The arm is about to hit something | **Ctrl+C**: the arm holds still where it is. Pull the 12 V power only if that isn't enough. If you pulled power, redo step 3 before the next attempt: twice, a power cut mid-move has slipped the shoulder joint and lost the calibration. |
| `gripper check: more than 4 cm: not trusted` | Stop and tell Hammad (calibration or camera moved). |
| `There is no status packet` | Check the 12 V supply and the cables, power-cycle the arm, then step 3. |
| `no vial found` | The vial is off the mat, on tape, or a hand is in view. |
| The sim run always fails | The vial is too far out (over 24 cm) or the rack is off its tape: use the guide (step 2). |
| The camera won't open | Another program holds it: stop the guide (Ctrl+C), or quit Zoom / FaceTime. |

## Share your runs

Each attempt is saved in `lift_and_place/real_runs/<date-time>/` (log, check pictures; videos stay on your laptop).

```bash
git pull
git add real_runs
git commit -m "Real runs: <your name>, <date>"
git push
```

Background on every failure and fix: `docs/real-ledger.md`; earlier setup notes: `HANDOFF.md`.
