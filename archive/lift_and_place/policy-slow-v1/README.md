# place-slow v1 (2026-11-14), archived 2026-11-16

Replaced by `lift_and_place/policy-slow/`: this one presses the wrist-camera holder on the rack in 58 % of scenes
(the new one 6 %). See `archive/README.md`.

Pick-and-place, same scenes as place-wide (vial anywhere on the mat within reach, rack anywhere). Behaviour cloning
of the hand-written script, but recorded at the script's own speed (place-wide used 1.5x) in 14 s episodes:
`robust_bc.py collect` (then `--view plain`; the other views are gone), 3852/5000 demos kept, 5 copies trained, this is seed 1
(run `runs/robustbc_place_slow_s1_20261114-082455`).

Run it with 840 steps per episode and speed 1.0 (real_place.py's defaults): its progress input is t / 840.

| 200 scenes | place-wide | place-slow |
|---|---|---|
| validation, no randomization | 66.5 % | 70.5 % (seeds 0-4: 65.5-70.5) |
| validation, randomized arm | 10.5 % | 13.0 % |
| real_place.py --sim | 63.5 % (speed 0.8) | 76 % (speed 1.0) |

`demo.mp4`: validation scene 0, placed (`robust_bc.py video policy-slow --scene 0`; that command also films the
script on the same scene, for comparison).
