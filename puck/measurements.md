# Sling-puck measurements (2026-12-03)

Board (inside): 206 mm wide x 330 mm long. Divider 7 mm thick, centred in the length -> each half 161.5 mm.
Divider gaps (centred in the width): stock 34 mm; printed 50, 35, 28 mm.
Bands: 50 mm from each end wall -> 111.5 mm from band to divider.
Pucks: diameter ~24 mm, thickness ~8 mm. Mass: 2.78 g each (10 pucks = 27.8 g; one alone read 2.5 g, below the scale's resolution).

Shots (IMG_9009.mov, overhead, divider out, pencil push-back then lift; one shot per pull). Video is the 30 fps
export of slo-mo; ASSUMED recorded at 120 fps (iPhone 12 default), i.e. 4x slowed. If it was 240 fps, speeds x2,
friction x4. Fit: constant deceleration on the free slide (after the band).

| pull back | travel from release | speed leaving band | friction mu |
|---|---|---|---|
| 0.5 cm | 3.4 cm | (too short to fit) | - |
| 1.0 cm | 6.7 cm | 0.54 m/s | 0.30 |
| 1.5 cm | 8.7 cm | 0.65 m/s | 0.34 |
| 2.0 cm | 16.5 cm | 0.97 m/s | 0.37 |

mu ~0.34 (puck on board), consistent over three shots. Reaching the divider (11.5 cm past the band) needs ~2 cm pull.

Sim (sim.py): band = two pre-tensioned spring tendons (k = 20 N/m each, spring length 80 mm) to a light V-shaped pocket;
fit to the table above: pull 1.0/1.5/2.0 cm -> sim 4.5/9.9/17.7 cm. Scripted shots: >= 2.5 cm pull, then lift, clears
the 34 mm gap; 2.0 cm just reaches the divider (as on the real board).
