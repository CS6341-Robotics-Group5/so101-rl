# place-slow (2026-11-16)

The base policy. On the real arm it has since been replaced by `../policy-C-r2/` (the same recipe plus demos around real
failures). Real-arm results: the [main README](../../README.md).

Pick-and-place, wide scenes (vial anywhere on the mat within reach, rack anywhere). Behaviour cloning of the
hand-written script at its own speed in 14 s (840-step) episodes, with the script's two 2026-11-16 changes
(`so101/place.py`):

- **Wrist-camera holder on top** (`SIDES = (-1,)`): the jaw grips the vial so the holder rides above the grip once
  the vial is upright. Before, it hung past the vial's bottom and pressed on the rack while lowering.
- **Let go 3 cm above the slot floor** (`RELEASE_UP = 0.03`).

Made with `robust_bc.py collect --demos 5000` (3624 kept -> `demos/place_slow.npz`), 3 copies, this is seed 0
(run `runs/robustbc_place_slow_top_s0_20261116-070738`).

| | previous policy-slow | this one |
|---|---|---|
| placed, 400 validation scenes, real-arm view | 77 % | 66 % (seeds 0-2: 66, 66, 63) |
| holder pressing on the rack, 100 validation scenes | 58 % | 6 % |
| any gripper part on the rack | 64 % | 19 % |

The script itself places 79 %; the copies lose ~13 points to it (the previous copy lost almost none). Room to gain:
more seeds or demos, or `failure_loop/`.

**Real arm: needs the wrist roll calibrated with its range centred on the sim's zero.** This grip turns wrist_roll to
about +2.77 rad; `lab_follower`'s servo range currently ends at +1.61 rad, and `RealArm.write` clips there, so the
arm would stop short. Recalibrate (`lerobot-calibrate`, wrist roll at the sim zero pose), then `real.py zero` and
`touch`. Check with `real_place.py ... --dry-run` first: its servo-range line must pass.

Run it with 840 steps per episode and speed 1.0 (real_place.py's defaults): its progress input is t / 840.

`demo.mp4`: validation scene 1, placed (`robust_bc.py video policy-slow --scene 1`; scene 0 fails for this copy).
