# Vial Pick-and-Place Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Notebook `04_place.ipynb` + `so101/place.py` + `so101/place_checks.py` + `train.py --task place`: a policy that puts a lying vial upright (cap up) into a target rack slot.

**Architecture:** `PlaceEnv(LiftEnv)` reuses lift's model, actions, grasp detector and smooth-action cost. A hand-written `scripted_place` proves feasibility and its first half (`scripted_hover`) doubles as the `prehover` curriculum start. The success check `is_placed` is written and attacked (one false case per loophole) before any training.

**Tech Stack:** MuJoCo 3.14, Gymnasium, Stable-Baselines3 PPO, Jupyter (`%%writefile` cells are the source of truth).

**Spec:** [docs/specs/2026-10-04-vial-place-design.md](../specs/2026-10-04-vial-place-design.md)

## Global Constraints

- `so101/*.py` files are written by notebook cells only (`%%writefile` first, `%%writefile -a` after); every expected output in the notebook is real.
- Success needs all of: released, cap up (axis z ≥ 0.9), within 1.5 cm (xy) of the target slot, lower end ≥ 3 cm below the rack top, speed < 5 cm/s, target slot moved < 1 cm.
- Episodes are 600 steps; evaluation uses a normal start (`pregrasp = prehover = 0`), seeds 10000–10049.
- The smooth-action cost is in the reward from the first run; reward changes are tested with fresh runs.
- Every training run goes in `docs/1-real2sim2real/place-ledger.md` with its real-test score.

## Review Focus

- **A vial near the spawn edge overlapping the rack** → must be resampled (`check_spawns`, Task 4).
- **The rack shoved or turned under the vial** → not a success; slots follow the rack's rotation (`slot_xy`, false case "rack pushed", Task 7).
- **A vial still held inside the slot** → not a success (false case "still held", Task 7).
- **A prehover start whose scripted motion fails (~10 %)** → the episode still starts, from whatever state it reached; no crash (`check_prehover_start` requires ≥ 4/5, Task 7).
- **The far slot (0.33 m) at the rack's jitter extremes** → reachable upright at every height (reach map, Task 2).

## Prototype findings (2026-10-04, before writing the cells)

- IK with only the vial axis constrained reaches all 4 slots, at the 4 rack-jitter extremes, tip z 0.10–0.23: 0.0 error.
- Scripted place, first version: 10/24. Fixes, in order: rack-rotation-aware `slot_xy` (the rack was being turned, so "in the slot" read 2 cm off) → turn upright before carrying, high → straight-line carry in space (joint-space glides hit the rack) → choose the grip that can also turn cap-up, with several IK starts (the turn IK stalled from the grasp pose) → 32/40, and 19/20 with the sampler's rack-clearance rule.
- Teleporting the arm into an upright grip (for `prehover`) never held the vial (0/10 at any grip depth); running `scripted_hover` at reset does (9/10, 0.29 s per reset).
- Smoke training: ~5,900 steps/s at 8 envs (like lift), so 50M ≈ 2.4 h.

---

### Task 1: `place.py` part 1 — rack, slots, `ik_axis`, success check

**Files:** Create `so101/place.py` (notebook 04 cell 3).
**Produces:** `RACK_TOP, SLOT_FLOOR, SLOTS, RACK_JITTER, UP, GRIP_ALONG, SLOT_TOL, DEPTH_OK, UPRIGHT_OK, RACK_MOVED, PLACED`; `place_rack(model, data, corner)`, `slot_xy(data, k) -> (2,)`, `ik_axis(model, pos, axis, q0, iters=300) -> (q, err)`, `touches_robot(model, data) -> bool`, `is_placed(model, data, k, slot0) -> bool`, `vial_bottom(model, data) -> (3,)`.

- [x] **Step 1:** write the cell:

```python
"""Vial pick-and-place into the rack. Written by notebooks/04_place.ipynb."""
import gymnasium as gym
import mujoco
import numpy as np

from so101 import scene
from so101.env import MAX_DELTA, SUBSTEPS
from so101.lift import (LIFT_STILL, SETTLE, SMOOTH, LiftEnv, ik, is_airborne, is_grasped, lift_obs, sample_lift,
                        vial_contacts, vial_low_end, vial_pose)

RACK_TOP = scene.MAT_TOP + 0.073          # the rack is 7.3 cm tall
SLOT_FLOOR = scene.MAT_TOP + 0.006        # top of its 6 mm base plate
SLOTS = np.array([[0.03, 0.03], [0.09, 0.03], [0.03, 0.09], [0.09, 0.09]])   # slot centers, from the rack's corner
RACK_JITTER = np.array([0.02, 0.01])      # the rack's corner moves up to +-2 cm (x) and +-1 cm (y) between episodes
UP = np.array([0.0, 0.0, 1.0])
GRIP_ALONG = 0.035    # grip the vial 3.5 cm from its center, toward the cap
SLOT_TOL = 0.015      # success: vial center within 1.5 cm of the slot center (xy) ...
DEPTH_OK = 0.03       # ... its lower end at least 3 cm below the rack top ...
UPRIGHT_OK = 0.9      # ... cap up (axis z >= 0.9) ...
RACK_MOVED = 0.01     # ... and the target slot moved less than 1 cm (no shoving the rack under the vial)
PLACED = 8.0          # reward for a step in the success state


def place_rack(model, data, corner):
    """Put the rack on the mat with its corner at (x, y)."""
    scene.place_free_body(model, data, "rack", [*corner, scene.MAT_TOP])


def slot_xy(data, k):
    """Center (x, y) of slot k. Follows the rack if it gets pushed or turned."""
    rack = data.body("rack")
    return (rack.xpos + rack.xmat.reshape(3, 3) @ [*SLOTS[k], 0])[:2]


def ik_axis(model, pos, axis, q0, iters=300):
    """Joint angles putting the tip at pos with the jaws' y-axis (the vial's axis while held) along axis.

    Like lift.ik, but only that one direction is asked for, so the approach direction is free.
    Returns (q, error): error is in m, plus 1 cm per 0.1 of axis mismatch."""
    d = mujoco.MjData(model)
    tip = model.site("gripperframe").id
    q = np.array(q0, dtype=float)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(iters):
        d.qpos[:6] = q
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        err_p = pos - d.site_xpos[tip]
        err_r = np.cross(d.site_xmat[tip].reshape(3, 3)[:, 1], axis)
        mujoco.mj_jacSite(model, d, jp, jr, tip)
        J = np.vstack([jp[:, :5], jr[:, :5]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([err_p, 0.5 * err_r]))
        q[:5] = np.clip(q[:5] + dq, model.jnt_range[:5, 0], model.jnt_range[:5, 1])
    d.qpos[:6] = q
    mujoco.mj_kinematics(model, d)
    y = d.site_xmat[tip].reshape(3, 3)[:, 1]
    return q, float(np.linalg.norm(pos - d.site_xpos[tip]) + 0.1 * np.linalg.norm(y - axis))


def touches_robot(model, data):
    """True when the vial touches any part of the robot (it hasn't been let go)."""
    robot = model.body("base").id
    return any(model.body_rootid[b] == robot for b in vial_contacts(model, data))


def is_placed(model, data, k, slot0):
    """Success: vial released, upright cap up, inside slot k, still, and the slot (start: slot0) not moved."""
    pos, axis = vial_pose(model, data)
    slot = slot_xy(data, k)
    speed = np.linalg.norm(data.joint("vial0_free").qvel[:3])
    return bool(not touches_robot(model, data) and axis[2] >= UPRIGHT_OK
                and np.linalg.norm(pos[:2] - slot) < SLOT_TOL and vial_low_end(model, data) <= RACK_TOP - DEPTH_OK
                and speed < LIFT_STILL and np.linalg.norm(slot - slot0) < RACK_MOVED)


def vial_bottom(model, data):
    """The center of the vial's lower end (3D point): where it touches the slot floor when placed."""
    pos, axis = vial_pose(model, data)
    ends = [pos + axis * (scene.VIAL_L / 2 + 0.0166), pos - axis * scene.VIAL_L / 2]
    return min(ends, key=lambda p: p[2])
```

- [x] **Step 2:** `python -c "import so101.place"` imports cleanly.

### Task 2: rack on the mat + reach map (notebook demo cells)

- [x] **Step 1:** slot positions and camera view:

```python
from so101 import place
m = mujoco.MjModel.from_xml_path(scene.SCENE_XML); d = mujoco.MjData(m)

def reset_scene():
    """Rack at its measured spot, a lying vial at a fixed pose, arm at HOME."""
    mujoco.mj_resetData(m, d)
    d.qpos[:6] = [0, -1.3, 1.2, 0.6, 0, 0]; d.ctrl[:] = d.qpos[:6]
    place.place_rack(m, d, scene.RACK_POS)
    scene.place_free_body(m, d, "vial0", [0.25, -0.06, scene.MAT_TOP + 0.02], lift.lying_quat(0.9))
    mujoco.mj_step(m, d, nstep=240)

reset_scene()
for k in range(4):
    xy = place.slot_xy(d, k)
    print(f"slot {k}: center ({xy[0]:.2f}, {xy[1]:.2f}), {np.linalg.norm(xy - lift.PAN_XY):.3f} m from the shoulder-pan axis")
print(f"rack top z = {place.RACK_TOP:.3f} m, slot floor z = {place.SLOT_FLOOR:.3f} m")
mediapy.show_image(render.render(m, d, "c920"))
```

- [x] **Step 2:** reach map. Expected: 0.0 for every slot × height (verified).

```python
heights = (0.10, 0.14, 0.19, 0.23)
print("worst IK error (mm, + 1 per 0.01 of axis miss) over the 4 extreme rack positions; vial held upright")
print("tip height (m):", "  ".join(f"{z:6.2f}" for z in heights))
for k in range(4):
    row = []
    for z in heights:
        worst = 0
        for corner in np.array(scene.RACK_POS) + np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * place.RACK_JITTER:
            xy = corner + place.SLOTS[k]
            worst = max(worst, min(place.ik_axis(m, np.array([*xy, z]), s * place.UP, q0)[1]
                                   for s in (1, -1) for q0 in (np.zeros(6), [0, -1, 1, 0, 1.5, 0])))
        row.append(f"{1000 * worst:6.1f}")
    print(f"slot {k}:        ", "  ".join(row))
```

### Task 3: scripted pick-and-place (feasibility)

**Produces:** `scripted_hover(model, data, k, record=None) -> (s, q, aim)`, `scripted_place(model, data, k, record=None)`.

- [x] **Step 1:** append the cell:

```python
def _driver(model, data, record):
    """sim(seconds) runs physics; glide(q, seconds) moves the arm targets to q in small steps."""
    def sim(seconds):
        for i in range(int(seconds * 240)):
            mujoco.mj_step(model, data)
            if record and i % 8 == 0:
                record(data)

    def glide(q, seconds):
        q0 = data.ctrl[:5].copy()
        n = max(int(seconds / 0.05), 1)
        for f in np.linspace(0, 1, n + 1)[1:]:
            data.ctrl[:5] = q0 + f * (q[:5] - q0)
            sim(seconds / n)
    return sim, glide


def scripted_hover(model, data, k, record=None):
    """Hand-written (no RL): grip the lying vial toward its cap, lift it high, turn it upright (cap up), and carry
    it until its lower end is 3 cm above slot k. Returns (s, q, aim) for scripted_place to finish with.

    record(data) is called every 8 physics steps (e.g. to grab video frames)."""
    sim, glide = _driver(model, data, record)
    pos, axis = vial_pose(model, data)
    a = np.array([axis[0], axis[1], 0.0])
    a /= np.linalg.norm(a)
    down = np.array([0.0, 0.0, -1.0])
    goal = pos + GRIP_ALONG * a + [0, 0, -0.005]
    z_turn = RACK_TOP + 0.04 + scene.VIAL_L / 2 + GRIP_ALONG      # tip height that keeps the upright vial clear
    options = []
    for s in (1, -1):                   # two wrist orientations, 180 deg apart: keep the one that can also turn cap-up
        R = np.column_stack([down, s * a, np.cross(down, s * a)])
        q, err, d = ik(model, goal, R, [0, -0.5, 0.5, 1.2, 0, 0])
        q_turn, err_turn = min((ik_axis(model, np.array([*pos[:2], z_turn]), s * UP, q0)
                                for q0 in (q, np.zeros(6), [0, -1, 1, 0, 1.5, 0])), key=lambda r: r[1])
        options.append((100 * (err + err_turn) - d.geom("camera_box2").xpos[2], s, R, q, q_turn))
    _, s, R, qg, q_turn = min(options, key=lambda o: o[0])
    move = lambda h: ik(model, goal + [0, 0, h], R, qg)[0]

    data.ctrl[5] = 0.8                  # open, approach from above, close
    sim(0.5)
    glide(move(0.06), 1.0)
    for h in np.linspace(0.05, 0, 6):
        data.ctrl[:5] = move(h)[:5]
        sim(0.15)
    sim(0.3)
    data.ctrl[5] = -0.17
    sim(0.7)
    glide(move(0.17), 1.5)              # straight up, high above everything
    here = vial_pose(model, data)[0][:2]
    glide(q_turn, 1.5)                  # turn upright, cap up, where it was picked
    sim(0.3)
    slot = slot_xy(data, k)
    z_hi = RACK_TOP + 0.03 + scene.VIAL_L / 2 + GRIP_ALONG          # vial bottom 3 cm above the rack
    q = q_turn
    for f in np.linspace(0, 1, 11)[1:]:  # carry along a straight line in space (in joint space it swings into the rack)
        q, _ = ik_axis(model, np.array([*(here + f * (slot - here)), z_hi]), s * UP, q)
        glide(q, 0.15)
    sim(0.5)
    aim = slot.copy()
    for _ in range(3):                  # the vial sits a few mm off the tip: aim by where the vial really is
        aim += slot - vial_pose(model, data)[0][:2]
        q, _ = ik_axis(model, np.array([*aim, z_hi]), s * UP, q)
        glide(q, 0.3)
        sim(0.3)
    return s, q, aim


def scripted_place(model, data, k, record=None):
    """scripted_hover, then lower the vial into slot k, let go, and back away."""
    s, q, aim = scripted_hover(model, data, k, record)
    sim, glide = _driver(model, data, record)
    q, _ = ik_axis(model, np.array([*aim, SLOT_FLOOR + 0.015 + scene.VIAL_L / 2 + GRIP_ALONG]), s * UP, q)
    glide(q, 1.0)                       # lower it in, 1.5 cm above the slot floor
    sim(0.3)
    data.ctrl[5] = 0.8                  # let go
    sim(0.5)
    q, _ = ik_axis(model, np.array([*aim, RACK_TOP + 0.08 + scene.VIAL_L / 2 + GRIP_ALONG]), s * UP, q)
    glide(q, 0.7)                       # back away upward
    sim(1.0)
```

- [x] **Step 2:** run it on all 4 slots from the fixed scene. Expected: 4 × `placed: True` (verified).

```python
reset_scene()
slot0 = place.slot_xy(d, 0).copy()
frames = []
place.scripted_place(m, d, 0, record=lambda dd: frames.append(render.render(m, dd, "c920", 240, 320)))
print("slot 0 placed:", place.is_placed(m, d, 0, slot0))
for k in (1, 2, 3):
    reset_scene()
    slot0 = place.slot_xy(d, k).copy()
    place.scripted_place(m, d, k)
    print(f"slot {k} placed:", place.is_placed(m, d, k, slot0))
mediapy.show_video(frames, fps=30)
```

### Task 4: sampler

**Produces:** `sample_place(rng, q_low, q_high) -> {vial_pos, vial_quat, q_start, rack_pos, slot}`.

- [x] **Step 1:** append the cell:

```python
def sample_place(rng, q_low, q_high):
    """Place scene: lift's lying vial + a jittered rack + a target slot. Vials touching the rack are resampled."""
    corner = np.array(scene.RACK_POS) + rng.uniform(-RACK_JITTER, RACK_JITTER)
    while True:
        cfg = sample_lift(rng, q_low, q_high)
        axis = np.zeros(3)
        mujoco.mju_rotVecQuat(axis, UP, cfg["vial_quat"])
        pts = cfg["vial_pos"][:2] + np.outer(np.linspace(-0.067, 0.067, 5), axis[:2])   # along the lying vial
        gap = np.maximum(np.maximum(corner - pts, pts - (corner + 0.12)), 0)          # outside distance to the rack
        if np.linalg.norm(gap, axis=1).min() >= 0.01:
            break
    return {**cfg, "rack_pos": corner, "slot": int(rng.integers(4))}
```

- [x] **Step 2:** 20 random scenes with the scripted place. Expected: 19/20 (verified).

```python
rng, ok = np.random.default_rng(1), 0
lo, hi = m.actuator_ctrlrange.T
for i in range(20):
    cfg = place.sample_place(rng, lo, hi)
    mujoco.mj_resetData(m, d)
    d.qpos[:6] = d.ctrl[:] = cfg["q_start"]
    place.place_rack(m, d, cfg["rack_pos"])
    scene.place_free_body(m, d, "vial0", cfg["vial_pos"], cfg["vial_quat"])
    mujoco.mj_step(m, d, nstep=240)
    slot0 = place.slot_xy(d, cfg["slot"]).copy()
    place.scripted_place(m, d, cfg["slot"])
    ok += place.is_placed(m, d, cfg["slot"], slot0)
print(f"scripted pick-and-place, 20 random scenes: {ok}/20 placed")
```

### Task 5: reward and observation

**Produces:** `place_reward(tip, vial_pos, vial_axis, rise, grasped, held, slot, depth, vial_speed) -> float`, `place_obs(..., slot_top) -> (36,)`.

- [x] **Step 1:** append the cell:

```python
def place_reward(tip, vial_pos, vial_axis, rise, grasped, held, slot, depth, vial_speed):
    """Staged, each stage 0..1: reach, grasp, lift (held, off the mat), upright (cap up), over the slot,
    inserted; minus a cost for moving the vial fast. Upright and inserted also count once the vial is let go
    in the slot. (The success reward PLACED replaces all of this; the env adds the smooth-action cost.)"""
    dxy = np.linalg.norm(vial_pos[:2] - slot)
    in_slot = dxy < SLOT_TOL and depth > 0
    reach = 1 - np.tanh(10 * np.linalg.norm(tip - vial_pos))
    lift = np.tanh(max(rise, 0.0) / 0.05) * held
    upright = max(vial_axis[2], 0.0) * (held or in_slot)
    over = (1 - np.tanh(10 * dxy)) * upright
    insert = np.clip(depth / 0.05, 0, 1) * in_slot
    return float(reach + grasped + lift + upright + over + insert - np.tanh(vial_speed))


def place_obs(qpos, qvel, tip, vial_pos, vial_axis, prev_action, slot_top):
    """Lift's 30 values + the target slot's top center (3) + slot - vial (3) = 36."""
    return np.concatenate([lift_obs(qpos, qvel, tip, vial_pos, vial_axis, prev_action),
                           slot_top, slot_top - vial_pos]).astype(np.float32)
```

- [x] **Step 2:** stage demo. Expected 0.238 / 2.0 / 2.762 / 3.898 / 4.94 / 5.0 / 3.112, success 8.0 (verified).

```python
slot = np.array([0.26, 0.11]); v = np.array([0.25, -0.06, 0.027])
lying, up = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
hover, inside = np.array([*slot, 0.164]), np.array([*slot, 0.067])
R = place.place_reward      # (tip, vial_pos, vial_axis, rise, grasped, held, slot, depth, vial_speed)
print("far away      :", round(R(v + [0, 0, 0.1], v, lying, 0.0, False, False, slot, 0.057, 0), 3))
print("grasped       :", round(R(v, v, lying, 0.0, True, False, slot, 0.057, 0), 3))
print("lifted 5 cm   :", round(R(v + [0, 0, .05], v + [0, 0, .05], lying, 0.05, True, True, slot, 0.007, 0), 3))
print("turned upright:", round(R(v + [0, 0, .1], v + [0, 0, .1], up, 0.06, True, True, slot, -0.03, 0), 3))
print("over the slot :", round(R(hover, hover, up, 0.087, True, True, slot, -0.03, 0), 3))
print("held inside   :", round(R(inside, inside, up, -0.01, True, False, slot, 0.067, 0), 3))
print("let go inside :", round(R(inside + [0.1, 0, 0.1], inside, up, -0.01, False, False, slot, 0.067, 0), 3),
      " <- until it settles; then success:", place.PLACED)
```

### Task 6: `PlaceEnv`

**Produces:** `PlaceEnv(render_mode=None, episode_steps=600, pregrasp=0.0, prehover=0.0)`, `info` keys `is_success, grasped, slot_dist, in_slot`.

- [x] **Step 1:** append the cell:

```python
class PlaceEnv(LiftEnv):
    """Pick up the lying vial and stand it, cap up, in a target slot of the rack. Builds on LiftEnv."""

    def __init__(self, render_mode=None, episode_steps=600, pregrasp=0.0, prehover=0.0):
        super().__init__(render_mode, episode_steps, pregrasp)
        self.prehover = prehover          # fraction of episodes that start holding the vial upright over the slot
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (36,), np.float32)

    def _obs(self):
        d = self.data
        pos, axis = vial_pose(self.model, d)
        top = np.array([*slot_xy(d, self.slot), RACK_TOP])
        return place_obs(d.qpos[self.qadr], d.qvel[self.vadr], d.site_xpos[self.tip], pos, axis, self.prev_action, top)

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        cfg = sample_place(self.np_random, self.lo, self.hi)
        self.data.qpos[self.qadr] = cfg["q_start"]
        self.data.ctrl[:] = cfg["q_start"]
        place_rack(self.model, self.data, cfg["rack_pos"])
        self.data.qpos[self.vial_adr:self.vial_adr + 7] = [*cfg["vial_pos"], *cfg["vial_quat"]]
        mujoco.mj_step(self.model, self.data, nstep=SETTLE)     # let the vial and the rack land
        self.z0 = vial_low_end(self.model, self.data)
        self.slot = cfg["slot"]
        self.slot0 = slot_xy(self.data, self.slot).copy()
        r = self.np_random.random()
        if r < self.pregrasp:
            self._start_grasped()
        elif r < self.pregrasp + self.prehover:
            scripted_hover(self.model, self.data, self.slot)    # ~0.3 s of compute; works ~80 % of the time
        self.prev_action = np.zeros(6)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.data.ctrl[:] = np.clip(self.data.ctrl + MAX_DELTA * action, self.lo, self.hi)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        jerk = float(np.sum((action - self.prev_action) ** 2))
        self.prev_action = action
        self.t += 1
        m, d = self.model, self.data
        pos, axis = vial_pose(m, d)
        grasped = is_grasped(m, d)
        held = grasped and is_airborne(m, d)
        low = vial_low_end(m, d)
        slot = slot_xy(d, self.slot)
        speed = float(np.linalg.norm(d.joint("vial0_free").qvel[:3]))
        success = is_placed(m, d, self.slot, self.slot0)
        reward = PLACED if success else place_reward(d.site_xpos[self.tip], pos, axis, low - self.z0, grasped, held,
                                                     slot, RACK_TOP - low, speed)
        info = {"is_success": success, "grasped": grasped,
                "slot_dist": float(np.linalg.norm(vial_bottom(m, d) - [*slot, SLOT_FLOOR])),
                "in_slot": bool(np.linalg.norm(pos[:2] - slot) < SLOT_TOL and low < RACK_TOP)}
        return self._obs(), reward - SMOOTH * jerk, False, self.t >= self.episode_steps, info
```

- [x] **Step 2:** `check_env(PlaceEnv())` passes; prehover starts held upright above the rack in 9/10 resets (verified).

### Task 7: checks (`so101/place_checks.py`)

- [x] **Step 1:** write the cell:

```python
"""Place-task checks: `python -m so101.place_checks`. Written by notebooks/04_place.ipynb."""
import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from so101 import lift, place, scene
from so101.place import RACK_TOP, SLOT_FLOOR, PlaceEnv


def _setup(k=0):
    """A PlaceEnv with the rack at its measured spot, a lying vial at a fixed pose, target slot k."""
    e = PlaceEnv()
    e.reset(seed=0)
    m, d = e.model, e.data
    place.place_rack(m, d, scene.RACK_POS)
    scene.place_free_body(m, d, "vial0", [0.25, -0.06, scene.MAT_TOP + 0.02], lift.lying_quat(0.9))
    mujoco.mj_step(m, d, nstep=240)
    e.slot, e.slot0 = k, place.slot_xy(d, k).copy()
    return e


def _stand(e, xy, cap_up=True):
    """Stand the vial on its end at xy (on the slot floor if xy is a slot), robot away, and let it settle."""
    m, d = e.model, e.data
    in_slot = min(np.linalg.norm(place.slot_xy(d, k) - xy) for k in range(4)) < 0.01
    floor = SLOT_FLOOR if in_slot else scene.MAT_TOP
    z = floor + scene.VIAL_L / 2 + (0.002 if cap_up else 0.0186)
    scene.place_free_body(m, d, "vial0", [*xy, z], [1, 0, 0, 0] if cap_up else [0, 1, 0, 0])
    mujoco.mj_step(m, d, nstep=240)


def success_cases():
    """is_placed for the true case and for each loophole (all but the first must be False)."""
    out = {}
    e = _setup(0)
    _stand(e, e.slot0)
    out["upright in the target slot, let go"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    _stand(e, place.slot_xy(e.data, 1))
    out["in a different slot"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    _stand(e, e.slot0, cap_up=False)
    out["cap down in the target slot"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    scene.place_free_body(e.model, e.data, "vial0", [*(e.slot0 + 0.03), RACK_TOP + 0.016], lift.lying_quat(0.3))
    mujoco.mj_step(e.model, e.data, nstep=240)
    out["lying across the rack top"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    _stand(e, np.array(scene.RACK_POS) + [-0.03, 0.06])
    out["upright on the mat next to the rack"] = place.is_placed(e.model, e.data, 0, e.slot0)

    e = _setup(0)
    _stand(e, e.slot0)
    m, d = e.model, e.data
    scene.place_free_body(m, d, "rack", [scene.RACK_POS[0] + 0.02, scene.RACK_POS[1], scene.MAT_TOP])
    scene.place_free_body(m, d, "vial0", d.body("vial0").xpos + [0.02, 0, 0])
    mujoco.mj_step(m, d, nstep=240)
    out["in the slot, but the rack was pushed 2 cm"] = place.is_placed(m, d, 0, e.slot0)

    e = _setup(0)
    m, d = e.model, e.data
    s, q, aim = place.scripted_hover(m, d, 0)
    q, _ = place.ik_axis(m, np.array([*aim, SLOT_FLOOR + 0.015 + scene.VIAL_L / 2 + place.GRIP_ALONG]), s * place.UP, q)
    d.ctrl[:5] = q[:5]
    mujoco.mj_step(m, d, nstep=360)                          # lowered into the slot, jaws still closed
    out["inside the slot, still held"] = place.is_placed(m, d, 0, e.slot0)
    return out


def check_place_api():
    check_env(PlaceEnv(), skip_render_check=True)


def check_rack_rests():
    m = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
    for dx in (-1, 1):
        for dy in (-1, 1):
            d = mujoco.MjData(m)
            place.place_rack(m, d, np.array(scene.RACK_POS) + [dx, dy] * place.RACK_JITTER)
            mujoco.mj_step(m, d, nstep=240)
            rack = d.body("rack")
            assert abs(rack.xpos[2] - scene.MAT_TOP) < 0.001 and rack.xmat[8] > 0.999, "rack not flat on the mat"
            assert np.abs(d.joint("rack_free").qvel).max() < 0.01, "rack still moving after 1 s"


def check_spawns(n=200):
    rng = np.random.default_rng(0)
    for _ in range(n):
        cfg = place.sample_place(rng, -np.ones(6), np.ones(6))
        assert cfg["slot"] in range(4)
        assert np.all(np.abs(cfg["rack_pos"] - scene.RACK_POS) <= place.RACK_JITTER)
        axis = np.zeros(3)
        mujoco.mju_rotVecQuat(axis, place.UP, cfg["vial_quat"])
        for f in np.linspace(-0.067, 0.067, 5):              # every point along the vial at least 1 cm from the rack
            p = cfg["vial_pos"][:2] + f * axis[:2]
            gap = np.maximum(np.maximum(cfg["rack_pos"] - p, p - cfg["rack_pos"] - 0.12), 0)
            assert np.linalg.norm(gap) >= 0.0099, f"vial spawned touching the rack at {p}"


def check_success_detector():
    cases = success_cases()
    names = list(cases)
    assert cases[names[0]], "a vial standing in the target slot is not a success"
    for name in names[1:]:
        assert not cases[name], f"counted as a success: {name}"


def check_prehover_start():
    e = PlaceEnv(prehover=1.0)
    ok = 0
    for seed in range(5):
        e.reset(seed=seed)
        m, d = e.model, e.data
        ok += lift.is_grasped(m, d) and lift.vial_pose(m, d)[1][2] > 0.9 and lift.vial_low_end(m, d) > RACK_TOP
    assert ok >= 4, f"prehover start held the vial upright above the rack in only {ok}/5 resets"


def check_scripted_place():
    e = _setup(0)
    place.scripted_place(e.model, e.data, 0)
    assert place.is_placed(e.model, e.data, 0, e.slot0), "scripted pick-and-place failed"


def run_all():
    for check in [check_place_api, check_rack_rests, check_spawns, check_success_detector, check_prehover_start,
                  check_scripted_place]:
        check()
        print(f"ok  {check.__name__}")


if __name__ == "__main__":
    run_all()
```

- [x] **Step 2:** `success_cases()` prints True only for the real placement (verified); turning off the rack-moved / released / upright rule flips the matching case to True (verified, so each case tests the rule meant for it).
- [x] **Step 3:** `run_all()`: six `ok` (seven after run 2 added `check_reward_descent`).

### Task 8: `train.py --task place`

- [x] `TASKS["place"] = (PlaceEnv, 50)`, `PPO_SETTINGS["place"] = PPO_SETTINGS["lift"]`, `--prehover`, env kwargs per task, `place_checks.run_all()` before training, `summary()` reports success and mean final slot distance. Smoke run (150k steps): trains at ~5,900 steps/s, evaluates, saves.

### Task 9: notebook 04, docs

- [x] Build the notebook (builder script), execute it headless, check every expected output against the real one.
- [x] `docs/1-real2sim2real/place-ledger.md` (empty run table), README training section (`--task place`, six place checks).
- [ ] **User:** train `uv run python train.py --task place --envs 8 --steps 5e7 --seed 0 --pregrasp 0.2 --prehover 0.2`, score it, record it in the ledger.
