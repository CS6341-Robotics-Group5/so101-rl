# Workspace measurements

The physical setup in the lab: NVIDIA's *Sim-to-Real SO-101* lightbox ([build guide](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/05-building-workspace.html)), measured on 2026-10-08/09. To rebuild it in MuJoCo, start from [`share/so101_lightbox.py`](https://github.com/CS6341-Robotics-Group5/so101-rl/blob/yusuf-full/share/so101_lightbox.py) (branch `yusuf-full`): it builds this scene with the SO-101 arm (downloaded from MuJoCo Menagerie) and the camera, and every number below is a constant at the top of that file.

## Frame

Origin at the robot base's origin, on the floor the robot stands on. **x** forward (away from the robot, toward the back wall), **y** the robot's left (toward the camera wall), **z** up.

The **base axis** is the vertical axis the arm turns about: the center of the round rotating part of the base. It is 3.88 cm in front of the base origin. Measure positions from the base axis, not from the base's front edge or the mat.

## Measurements (cm)

| Item | Real | Our sim (`scene.py`) | Note |
|---|---|---|---|
| Lightbox floor | 76.2 left-right × 50.8 front-back | same | white 3/16″ (0.48) foam board |
| Walls | back, left, right; 50.8 high | 50.5 | open at the front |
| Robot position | centered left-right; back edge flush with the floor's front edge | centered; 1.9 inside the edge | floor's front edge is 3.1 behind the base origin (sim: 5.0). Only moves the walls |
| Robot base | back end 8.3 wide; 33.95 from the floor's left edge | 11.1 at its widest | |
| Black mat | 45.7 left-right × 30.5 front-back × 0.5 | 0.6 thick | EVA foam |
| Mat position | centered (15.25 from the floor's left edge); near edge 7.9 in front of the base axis | same (7.87) | the mat's true center line is 22.85 from its left edge |
| Mat height | sits on an extra foam board: top ≈ 1.0 above the robot's underside | 1.1 | without the board it was 0.5 |
| Vial rack ([printables 1675961](https://www.printables.com/model/1675961-vial-rack-50ml-centrifuge)) | 12 × 12 × 7.9; 2×2 round holes 4.5 across, 6 apart, centres 3 from the edges; 7.5 deep (0.4 floor) | 12 × 12 × 7.3; 3.8 square holes; 6.7 deep (0.6 floor) | measured 2026-10-15. Only the place task uses it; the sim rack gets the real numbers at the next place retrain |
| C920 camera | through a slot in the left wall, 27 in front of the back wall, 40 up, ~45° down at the mat | (23.5, 33.6, 49.0) | real values from NVIDIA's build guide, confirmed by calibration in session 2: (24.9, 37.0, 40.0). Our sim camera came from NVIDIA's Isaac scene, which disagrees |

## What matters for a policy

- **Mat height** relative to the robot: our lift policy is sensitive to about 1 cm here. That's why the mat sits on a foam board.
- **Mat position** is forgiving (±2 cm) for a state-based policy: it sees joint angles and object poses, not the mat.
- **The walls** only matter for collisions; lift never comes near them.
- **The camera pose** only matters if a policy trains on images. Ours doesn't; for vial detection we calibrate the real camera with an ArUco marker (`lift/vision.py`).
