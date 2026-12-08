"""NeDO probe: can it run many towels at once, and does a pinned-corner "grasp" fold hold up?

Run on the Linux/CUDA machine, from inside the cloned repo (github.com/zhojyu/nedo):

    conda env create -f environment.yml && conda activate nedo
    python /path/to/nedo_probe.py --weights checkpoints/2026-12-05.pt

Each run puts N towels side by side on one ground mesh and solves them as a single scene.
Two corners of every towel are pinned and carried over to the opposite edge (a fold); the
pins stand in for the gripper. Towels fold at different speeds so the copies are not in sync.
"""
import argparse
import math
import sys
import time

import numpy as np
import torch
import trimesh

sys.path.insert(0, ".")  # the nedo repo is not an installed package; import it from the cwd
from nedo.config import Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint, resolve_device
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

SIDE = 0.3  # towel side, m
SPACING = 0.6  # distance between towel centres, m; far more than any contact radius
Y0 = 0.012  # starting height above the ground, m
SETTLE, HOLD = 0.3, 0.5  # seconds before and after the fold
CONTROL_STEPS = 10  # physics steps per policy step: 300 Hz physics, 30 Hz control


def fold_xy(s, radius):
    """Pinned-corner path, relative to the towel centre: a half circle from one edge over to the other."""
    theta = math.pi * (3 * s**2 - 2 * s**3)  # smoothstep, so the pins start and stop gently
    return -radius * np.cos(theta), Y0 + radius * np.sin(theta) + 0.006 * theta / math.pi


def build(copies, n, device):
    u = np.linspace(-SIDE / 2, SIDE / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    towel = np.stack((x, np.full_like(x, Y0), z), axis=-1).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)

    per_row = math.ceil(math.sqrt(copies))
    ids = np.arange(copies)
    centres = np.stack((ids % per_row, np.zeros(copies), ids // per_row), 1) * SPACING
    centres -= centres.mean(0)
    rest = (towel[None] + centres[:, None]).reshape(-1, 3)
    faces = (tri[None] + ids[:, None, None] * n * n).reshape(-1, 3)
    pinned = np.zeros(len(rest), dtype=bool)
    pinned[(ids[:, None] * n * n + [0, n - 1]).ravel()] = True  # the two corners on the x = -SIDE/2 edge

    # One connected ground mesh: the solver tracks contact per body component, so no per-towel tiles.
    ground_side = per_row * SPACING + SPACING
    ground = trimesh.creation.box(extents=[ground_side, 0.1, ground_side])
    for _ in range(max(2, math.ceil(math.log2(ground_side / 0.45)))):
        ground = ground.subdivide()
    ground.apply_translation([0, -0.05, 0])

    def tensor(v, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(v), dtype=dtype, device=device)

    return (tensor(rest), tensor(faces, torch.long), tensor(pinned, torch.bool), centres,
            tensor(ground.vertices), tensor(ground.faces, torch.long))


def run(copies, n, network, durations, args, device):
    rest, faces, pinned, centres, body, body_faces = build(copies, n, device)
    physics = PhysicsConfig(body_contact_radius=0.008, cloth_contact_stiffness=300.0)
    # Material and solver settings are the ones the authors use for their Franka shirt-folding scene.
    model = ModelBuilder(rest, faces, pinned=pinned).build(
        Material(density=0.4, tri_ke=25.0, tri_ka=40.0, friction=0.8, cloth_friction=0.3),
        physics, filter_rings=1)
    solver = Solver(model, network, body_faces, prescribe_pins=True, config=SolverConfig(
        iterations=args.iters, dat=True, reuse_contacts=True, query_radius=0.007, filter_rings=1))

    pin_rest = rest[pinned].clone()  # two rows per towel, in vertex order
    pin_centre_x = torch.as_tensor(np.repeat(centres[:, 0], 2), dtype=torch.float32, device=device)
    pin_duration = np.repeat(durations[:copies], 2)

    def pins_at(t):
        dx, y = fold_xy(np.clip((t - SETTLE) / pin_duration, 0.0, 1.0), SIDE / 2)
        target = pin_rest.clone()
        target[:, 0] = pin_centre_x + torch.as_tensor(dx, dtype=torch.float32, device=device)
        target[:, 1] = torch.as_tensor(y, dtype=torch.float32, device=device)
        return target

    dt = physics.dt
    steps = round((SETTLE + durations.max() + HOLD) / dt)
    state = State(rest.clone(), torch.zeros_like(rest))
    timed_steps, elapsed = 0, 0.0
    for start in range(0, steps, CONTROL_STEPS):
        controls = [Control(body, body, pins_at((start + k + 1) * dt), None) for k in range(CONTROL_STEPS)]
        torch.cuda.synchronize()
        tic = time.perf_counter()
        solver.step_many(state, controls)
        torch.cuda.synchronize()
        if start >= 5 * CONTROL_STEPS:  # the first chunks include kernel compilation and graph capture
            elapsed += time.perf_counter() - tic
            timed_steps += CONTROL_STEPS

    positions = state.positions
    if not torch.isfinite(positions).all():
        raise RuntimeError("non-finite positions")
    grid = positions.view(copies, n, n, 3)
    return {
        "ms_per_step": 1000 * elapsed / timed_steps,
        "policy_steps_per_s": copies * timed_steps / CONTROL_STEPS / elapsed,
        "stretch": float(model.edge_ratios(positions).max()),
        # After the fold, the carried edge (row 0) should lie on top of the opposite edge (row n-1).
        "fold_gap_mm": float((grid[:, 0] - grid[:, -1]).norm(dim=-1).mean() * 1000),
        "sink_mm": float((-positions[:, 1]).clamp_min(0).max() * 1000),
        "towel0": (grid[0] - torch.as_tensor(centres[0], dtype=torch.float32, device=device)).cpu(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--copies", default="1,16,64,256,1024")
    parser.add_argument("--n", type=int, default=32, help="towel is n x n vertices")
    parser.add_argument("--iters", type=int, default=5, help="solver iterations per physics step")
    args = parser.parse_args()
    counts = [int(c) for c in args.copies.split(",")]

    x_end, y_end = fold_xy(1.0, SIDE / 2)
    assert abs(x_end - SIDE / 2) < 1e-9 and Y0 < y_end < Y0 + 0.01, "fold must end just above the far edge"

    device = resolve_device()
    weights = inference_weights(load_checkpoint(args.weights))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    # Towel 0 folds at the same speed in every run, so its final shape can be compared across runs.
    durations = np.random.default_rng(0).uniform(1.5, 2.5, max(counts))

    print(f"{'towels':>7} {'ms/step':>8} {'policy steps/s':>15} {'speedup':>8} {'stretch':>8} "
          f"{'fold gap mm':>12} {'sink mm':>8} {'towel0 diff mm':>15}")
    baseline = None
    for copies in counts:
        try:
            with torch.no_grad():
                result = run(copies, args.n, network, durations, args, device)
        except Exception as error:  # report the failure and keep going: a failed size is itself a result
            print(f"{copies:>7} FAILED: {type(error).__name__}: {error}")
            torch.cuda.empty_cache()
            continue
        baseline = baseline or result
        diff = float((result["towel0"] - baseline["towel0"]).norm(dim=-1).max() * 1000)
        print(f"{copies:>7} {result['ms_per_step']:>8.2f} {result['policy_steps_per_s']:>15.0f} "
              f"{result['policy_steps_per_s'] / baseline['policy_steps_per_s']:>8.1f} "
              f"{result['stretch']:>8.2f} {result['fold_gap_mm']:>12.1f} {result['sink_mm']:>8.2f} {diff:>15.2f}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
