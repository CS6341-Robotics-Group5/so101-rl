# Print kit: Tower of Hanoi + robot base board

For the SO-101 closed-loop camera work: a 3-ring Tower of Hanoi the arm can grasp, and a flat marker board that fixes
the wall camera's position relative to the robot. Sized for a Bambu A1 mini (180 mm bed); any printer with a 165 mm
bed works.

![assembly preview](assembly_preview.png)

## Parts

| File | Qty | Size | Notes |
|---|---|---|---|
| `hanoi_base_with_pegs.stl` | 1 | 160 × 160 × 58 mm | Base and 3 pegs in one piece. Short pegs (shaft to 50 mm, cone to 58 mm) so the gripper can grasp top-down. The first print had 84 mm pegs. |
| `hanoi_ring_large.stl` | 1 | Ø54 × 20 mm | 22 mm hole, chamfered both sides |
| `hanoi_ring_medium.stl` | 1 | Ø44 × 20 mm | |
| `hanoi_ring_small.stl` | 1 | Ø34 × 20 mm | |
| `robot_board_plate.stl` | 1 | 100 × 100 × 2.4 mm | Backing plate for the paper robot base board |
| `markers_letter.png` | 1 page | US letter | Paper markers: robot base board (ids 2–5, 36 mm) and the Hanoi base marker (id 6, 26 mm). **Print on paper, not the 3D printer.** |

`make_print_kit.py` regenerates the STLs (needs `trimesh` and `manifold3d`).

## Print settings (Bambu Studio)

Material: **PLA, matte** (not silk, metallic or translucent: shiny or see-through plastic confuses the camera).

| Setting | Rings | Base with pegs | Backing plate |
|---|---|---|---|
| Profile | 0.20 mm Standard | 0.20 mm Standard | 0.20 mm Standard |
| Walls | 3 | 3 | 2 |
| Top / bottom layers | 5 / 4 | 5 / 4 | 4 / 3 |
| Infill | 30 % gyroid (some weight helps them sit flat) | 15 % gyroid | 15 % |
| Supports | **Off** | **Off** | Off |
| Brim | Off | Off (8 mm brim only if the first layer lifts) | Off |
| Orientation | Flat, as loaded | Flat on the disc, pegs up, as loaded | Flat, pocket up |
| Rough time / filament | ~40–70 min and ~10–35 g each | ~4 h, ~110 g | ~30 min, ~15 g |

Total: about 200 g of filament. The chamfers and the peg cones are 45° or steeper, so nothing needs supports.

After printing: drop each ring over a peg. It should slide down freely with a few mm of play. If a ring catches, the
first layer was squished: sand the hole edge or reprint with a lower first-layer flow.

## Colors

The arm works on a **black mat**, and the camera finds rings by color, so:

- **Rings: three different, bright, solid colors** that are easy to tell apart, e.g. **red, yellow, blue** or
  **red, green, white**. Any bright hue works (orange, pink, purple, cyan, ...).
- **Avoid for rings:** black, dark grey, navy, dark brown (they vanish on the black mat) and two similar shades
  together (red + pink, blue + cyan).
- **Base with pegs:** any light, solid color that differs from all three rings. Light grey is ideal; white works
  if no ring is white. Not black.
- **Backing plate:** any color (the paper covers it); white is best.

## Assembly

1. Print `markers_letter.png` on paper at **100 % / actual size**. Check the 50 mm bar with a ruler.
2. **Hanoi marker (id 6):** cut on the grey line, glue it flat into the square pocket on the base (glue stick or thin
   double-sided tape, no bubbles). The notch on the rim marks the opposite side.
3. **Robot base board (ids 2–5):** cut on the grey line, glue it flat into the plate's pocket. Measure one black
   square (should be 36 mm). In the lab it gets fixed to the robot's base (not the table), facing up, in the wall
   camera's view, then recorded once with `cd lift; uv run python vision.py table --camera 0 --size 3.6`.
