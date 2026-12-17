# Demo day: Windows laptop (PowerShell)

policy-C-r2 picks up the lying vial and stands it in rack slot 0, with the wall camera checking the gripper before
the grasp and before the release. It placed 6 of 8 on 2026-12-07 and 4 of 12 in the demo session on 12-08 and 12-10
(why: `docs/real-ledger.md`). On a Mac, use [DEMO_MAC.md](DEMO_MAC.md), which also has the one-time install steps.

Run these in a real PowerShell window, not the Claude tool shell: real_place.py stops and waits for Enter.

## 0. Setup (one time per window)

```powershell
cd so101-rl\lift_and_place          # wherever you cloned the repo
[System.IO.Ports.SerialPort]::GetPortNames()
$PORT = "COM10"
```
Put whichever port the list shows in `$PORT`. It was COM10 on 12-07 and COM9 before that. If nothing shows up, the
arm is off or unplugged: check the 12 V supply and USB.

First time on this laptop: copy the arm's motor calibration to where LeRobot looks for it.

```powershell
New-Item -ItemType Directory -Force "$HOME\.cache\huggingface\lerobot\calibration\robots\so_follower"
Copy-Item ..\lift\calibration\lab_follower.json "$HOME\.cache\huggingface\lerobot\calibration\robots\so_follower\"
```

Cameras: 0 = C920 wall, 1 = laptop webcam. Close Zoom/Teams and stop the "wizard" preview first, because only one
program can hold a camera.

## 1. Place the rack and the vial (camera only, the arm doesn't move)

```powershell
uv run python place_guide.py --camera 0
```
Open http://127.0.0.1:8770. Put the rack's orange outline on the green target. Put the vial in the cyan band
(19–23 cm out), lying down, cap away from the robot, at least 2 cm from the rack. **Ctrl+C** when done.

## 2. Calibration check (the ARM MOVES to two stops and holds; no grasp)

```powershell
uv run python real_place.py --port $PORT --camera 0 --wrist -1 --gripper-check --intrinsics wall_720.json --vial-id plain --policy policy-C-r2 --check-dz-offset 0.8 --stop-after 1 --episodes 1 --session check
```
`--check-dz-offset 0.8` makes up for the wall camera's angle since 12-10. Drop it here and in step 3 once the camera is
re-aimed.

Good readings: vial about +1 to +2 cm forward and under 1 cm sideways; rack about +2.5 forward and about −1 sideways.
**2.5 cm or more sideways, or "more than 4 cm: not trusted" means stop:** the base or the camera has moved.

## 3. THE DEMO (the arm moves): one attempt per command, up arrow to repeat

```powershell
uv run python real_place.py --port $PORT --camera 0 --wrist -1 --gripper-check --intrinsics wall_720.json --vial-id plain --retry --policy policy-C-r2 --check-dz-offset 0.8 --episodes 1 --session demo
```
1. Hands clear → **Enter**. It finds the vial and rack, then runs the attempt in sim first.
2. If the sim run fails: **Enter** to skip, move the vial nearer, run again.
3. Check the printed vial and rack positions → **Enter** for the real run (**s** + Enter skips it).
4. **Enter** at each of the two gripper checks, with hands out of the camera's view.
5. Answer **y/n** (is it standing in the slot?).
6. If the grasp missed, it offers one retry, but only if the vial lies flat.

Between attempts: if `servo peaks:` reads over 55 °C, wait 3–5 minutes.

## Backup if the arm won't connect (simulation only)

```powershell
uv run python real_place.py --sim --episodes 3 --policy policy-C-r2
```

## If something goes wrong

| What happens | What to do |
|---|---|
| The arm is about to hit something | **Ctrl+C** (the arm holds still). Pull the 12 V only if Ctrl+C isn't enough, then redo step 2. |
| `There is no status packet` | Check the 12 V and the USB (it drops when tugged), power-cycle, then step 2. |
| `no vial found` | The vial is off the mat or on tape, or a hand is in view. |
| The sim run always fails | The vial is too far out (over 24 cm) or the rack is off its tape: redo step 1. |
| The camera won't open | Another program holds it: the guide, Zoom, or the wizard preview. |

**Never run `lerobot-calibrate`** on this arm.
