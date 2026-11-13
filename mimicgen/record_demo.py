"""Record a human pick-and-place demonstration in sim by moving the real (limp) arm by hand. Plain script.

    cd mimicgen
    uv run mjpython record_demo.py --port /dev/tty.usbmodem5A7A0563651 --cap away     # also: toward, left, right

How this fits: step 1 of the MimicGen-style pipeline (../docs/2-mimicgen/mimicgen.md): one human demo -> generate many demos in
randomised sim scenes -> behaviour cloning -> real arm. The real arm is limp; every step its joint angles become the
sim arm's servo targets, so the sim arm follows with physics and its gripper really grips the sim tube (mirror mode
in ../lift/real.py teleports the sim arm instead, which can't hold anything). You aim by watching the viewer: the
tube and rack you work with are the ones on screen.

Saved to demos/: the real joint angles, the sim arm's angles, the tube's pose every step, and the scene, so the
generator can cut the demo into object-centred pieces and re-target them.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "lift_and_place"))    # the sim (so101 package), unchanged
sys.path.append(os.path.join(HERE, "..", "lift"))                  # real.py (after: lift has its own so101)
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

from so101.env import SUBSTEPS                                    # noqa: E402
from so101.lift import is_grasped, lying_quat, vial_pose          # noqa: E402
from so101.place import PlaceEnv, is_placed, slot_xy             # noqa: E402

CAP = {"away": 0.0, "left": np.pi / 2, "toward": np.pi, "right": -np.pi / 2}   # tube heading (cap direction)
DT = SUBSTEPS / 240                                                # 1/60 s, the policy's step


class ReplayArm:
    """Stand-in for the real arm (testing without hardware): plays back logged joint angles."""
    realtime = False

    def __init__(self, path):
        self.q, self.k = np.load(path)["q"], 0

    def read(self):
        self.k = min(self.k + 1, len(self.q) - 1)
        return self.q[self.k]

    def close(self):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port")
    p.add_argument("--id", default="lab_follower")
    p.add_argument("--cap", choices=CAP, default="away", help="which way the tube's cap points")
    p.add_argument("--seed", type=int, default=0, help="scene: tube position, rack position, slot")
    p.add_argument("--replay", help="test without hardware: a logged episode's joint angles (npz with 'q')")
    a = p.parse_args()

    env = PlaceEnv()
    env.reset(seed=a.seed, options={"scene": {"vial_quat": lying_quat(CAP[a.cap]), "slot": 0}})
    m, d = env.model, env.data
    if a.replay:
        arm = ReplayArm(a.replay)
    else:
        import real
        arm = real.RealArm(a.port, a.id, limp=True)
    q = arm.read()
    d.qpos[env.qadr] = q                    # start the sim arm where the real one is
    d.ctrl[:] = q
    mujoco.mj_forward(m, d)
    pos, _ = vial_pose(m, d)
    print(f"Scene {a.seed}: tube cap {a.cap}, rack slot {env.slot} (near-right). Move the arm by hand, watching the "
          "viewer: grip the tube (close the jaw by hand), stand it cap-up in the slot, let go, lift away. "
          + ("Close the viewer to stop." if not a.replay else ""))

    log = {k: [] for k in ("q_real", "q_sim", "ctrl", "vial_pos", "vial_axis", "t")}
    placed_at, t0 = None, time.perf_counter()

    def step():
        nonlocal placed_at
        q = arm.read()
        d.ctrl[:] = np.clip(q, env.lo, env.hi)          # the real angles become the sim servos' targets
        mujoco.mj_step(m, d, nstep=SUBSTEPS)
        vp, va = vial_pose(m, d)
        for k, v in zip(log, (q, d.qpos[env.qadr].copy(), d.ctrl.copy(), vp, va, time.perf_counter() - t0)):
            log[k].append(np.array(v, dtype=float))
        if placed_at is None and is_placed(m, d, env.slot, env.slot0):
            placed_at = len(log["t"])
            print(f"\nPLACED at step {placed_at}. Lift the arm away, then close the viewer.")
        held = "holding" if is_grasped(m, d) else "       "
        dist = 100 * np.linalg.norm(vp[:2] - slot_xy(d, env.slot))
        print(f"\r{held}  tube {dist:5.1f} cm from the slot, tube up {va[2]:+.2f}", end="", flush=True)

    if a.replay:
        for _ in range(len(arm.q)):
            step()
    else:
        with mujoco.viewer.launch_passive(m, d) as v:
            while v.is_running():
                s = time.perf_counter()
                step()
                v.sync()
                time.sleep(max(0, DT - (time.perf_counter() - s)))   # 60 Hz, as the policy runs
        arm.close()

    os.makedirs(os.path.join(HERE, "demos"), exist_ok=True)
    out = os.path.join(HERE, "demos", f"demo_{time.strftime('%Y%m%d-%H%M%S')}_{a.cap}"
                       + ("_replay" if a.replay else "") + ".npz")
    rack = d.body("rack")
    np.savez(out, **{k: np.array(v) for k, v in log.items()}, seed=a.seed, cap=a.cap, slot=env.slot,
             placed_at=-1 if placed_at is None else placed_at, rack_pos=rack.xpos[:2].copy(),
             rack_yaw=float(np.arctan2(rack.xmat[3], rack.xmat[0])), vial_start=pos)
    print(f"\n{'placed' if placed_at else 'not placed'}; {len(log['t'])} steps -> {out}")


if __name__ == "__main__":
    main()
