# place-wide (2026-10-19)

Pick-and-place for the vial and rack anywhere: the vial anywhere on the mat within reach, any heading; the rack
anywhere on the mat, turned up to 5 deg, with the target slot 22-31 cm from the base axis (`place.sample_place`).
Same recipe as place-v2/v3 (behaviour cloning of the hand-written script): 2366/5000 demos kept
(`python -m so101.imitate --demos 5000 --out demos/place_wide.npz`), best of three copies on 400 wide validation
scenes (seed 1, run `runs/place_s1_20261019-071156`).

| | Wide validation, true / real-arm view | Wide test (200), true / real-arm view | Old narrow setup, real-arm view (200) |
|---|---|---|---|
| **place-wide** | 76.5 / 62.7 % | 64.0 / **54.0 %** | 71 % |
| place-v3 (`policy/`) | 26.2 / 23.5 % | | **77 %** |

Use `policy/` when the rack is on its usual mark, this one when it can be anywhere:
`real_place.py --port PORT --camera 0 --slot K --policy policy-wide`. The script itself only succeeds in about half
of the wide scenes (and 0-30 % with the slot closer than 18 cm, which is why those are left out), so it caps what
the copy can learn; copies vary a lot by seed (33-63 % real-arm view).
