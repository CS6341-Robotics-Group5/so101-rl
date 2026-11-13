# Idea: talk to the robot through an LLM

Side experiment, not part of the main project. Type a command ("pick up the vial and hold it up high"); an LLM turns it into robot actions.

## How it works

The LLM is the **planner**, not the controller: it decides *what* to do; our code decides *how*.

1. User types a command.
2. The LLM (through tool calling) picks from a small set of skills:
   - `move_tip(x, y, z)`: gripper tip to a point, in cm, robot frame ([workspace.md](../workspace.md))
   - `gripper(open | close)`
   - `home()`
   - `pick_vial()`: runs the trained lift policy
   - `get_objects()`: object list from vision (below)
   - `look()`: camera image (later)
3. Python runs each call and returns the result; the LLM continues until done.

Don't let the LLM output joint angles directly: LLMs are bad at continuous control, and it would be slow and jerky.

## What already exists (in `lift/real.py`)

- IK and slow safe moves (`Kin`, `move()`)
- Self-collision guard: a bad LLM command can't fold the arm into itself
- Lift policy, usable as the `pick_vial` skill
- `SimArm` and `RealArm` share one interface: same script for sim and the real arm

## Vision: coordinates for acting, image for understanding

- **Coordinates from the camera code.** Multimodal models can say *what* is in an image but are off by several cm on *where*, too much for a grasp. `lift/vision.py` already gives the vial's `x, y, yaw` in robot coordinates. The LLM gets e.g.
  ```
  objects: [{"name": "vial", "x_cm": 18.0, "y_cm": -6.0, "yaw_deg": -90, "lying": true}]
  ```
- **Image as a `look()` tool.** For what the list can't express: telling objects apart ("the blue one"), checking results ("did it lift, or did the vial fall over?"), noticing things the detector doesn't know. Checking after each action and retrying is where an LLM adds most over a fixed script.

## Build order

1. Coordinate list only, in sim (sim gives the true vial pose; the real camera later).
2. Add `look()`: in sim it renders the `c920` camera, so the multimodal part can be tested before hardware.
3. Real arm: switch `SimArm` to `RealArm`.
4. More objects and skills (place, push) as the detector and policies grow; the LLM chains them into tasks never trained for.

Estimate: step 1 is a few hours, one ~150-line `chat.py`.

## Model

Through OpenRouter (OpenAI-compatible API), so the model is just a `--model` string; candidate: GPT-6 Luna. Before choosing, check on its OpenRouter page that it supports **tool calling** (required) and **image input** (for `look()`). Key from the `OPENROUTER_API_KEY` environment variable.

## Bigger alternative (not planned)

End-to-end vision-language-action model (e.g. SmolVLA in LeRobot): weeks, needs teleop demonstrations.
