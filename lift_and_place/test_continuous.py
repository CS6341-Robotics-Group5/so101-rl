"""The continuous gripper check in sim: the wall camera (rendered, 1280x720, C920-like noise) every 2nd policy step,
its pose solved from the arm (cm off), the servos misread (RobustPlaceEnv dr). The vial and slot come from one parked
frame (real_place.seen_scene); the tip is the servos' plus real_place.TipFix's camera offset (fix) or the servos' alone.
Scores a policy both ways on the same scenes.
cd lift_and_place; SO101_OBS=rel uv run python test_continuous.py runs/robustbc_place_rel_s1_20261129-230236
                   uv run python test_continuous.py policy-slow"""
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

import fidex_so101 as fidex
import real_place
from robust_bc import STEPS
from so101.env import SUBSTEPS
from so101.place import OBS
from tracked_place import VAL_SEEDS, RobustPlaceEnv, load_policy

SCENES, EVERY = 48, 2       # validation scenes; a camera frame every EVERY policy steps (60 Hz policy, 30 fps camera)
WALL = {}                   # per process: the render scene, and the camera pose solved from the arm


def wall():
    if not WALL:
        model, data, renderer, truth = fidex.sim_wall((1280, 720))
        rng, off = np.random.default_rng(1), np.radians([2, 3, 3, 2, 0, 0])
        frames = [(fidex.degrade(fidex.sim_frame(model, data, renderer, np.r_[s, 0.4]), rng), np.r_[s, 0.4] + off)
                  for s in fidex.SHOW_POSES]
        WALL.update(model=model, data=data, renderer=renderer, rng=rng,
                    cam=fidex.camera_from_arm(frames, truth, fidex.make_rig())[0])
    return WALL


class CameraLoopEnv(RobustPlaceEnv):
    def __init__(self, fix, **kw):
        self.fix_on, self.fix = fix, None
        super().__init__(**kw)

    def frame(self, q=None):
        """The wall camera's frame of the current sim state (arm at q if given)."""
        w = wall()
        w["data"].qpos[:] = self.data.qpos
        if q is not None:
            w["data"].qpos[:6] = q
        mujoco.mj_forward(w["model"], w["data"])
        w["renderer"].update_scene(w["data"], "fidex_wall")
        return fidex.degrade(fidex.cv2.cvtColor(w["renderer"].render(), fidex.cv2.COLOR_RGB2BGR), w["rng"])

    def reset(self, seed=None, options=None):
        self.fix = None
        super().reset(seed=seed, options=options)
        park = np.r_[fidex.real.PARK[:5], 0.0]
        seen = real_place.seen_scene(self.frame(park), park + self.e, wall()["cam"], self.slot)
        self.seen = seen["vial"] is not None and seen["top"] is not None
        if self.seen:                     # else: keep RobustPlaceEnv's own noisy detection (counted)
            self.tracker.pos[:], self.tracker.axis[:] = seen["vial"], seen["axis"]
            self.slot_seen = seen["top"][:2]
        self.fix = real_place.TipFix()
        return self._obs(), {}

    def _obs(self):
        if self.fix is None:
            return super()._obs()
        data, q = self.data, self._q()
        self.fk.qpos[:] = data.qpos
        self.fk.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.fk)
        tip, rotation = self.fk.site_xpos[self.tip].copy(), self.fk.site_xmat[self.tip].reshape(3, 3)
        if self.fix_on:
            if self.t % EVERY == 0:
                self.fix.see(self.frame(), q, wall()["cam"], tip)
            tip = self.fix(tip)
        pos, axis = self.tracker.update(q, self.q_prev, data.ctrl, tip, rotation)
        vel, self.q_prev = (q - self.q_prev) / (SUBSTEPS / 240), q
        return OBS(q, vel, tip, pos, axis, self.prev_action, np.array([*self.slot_seen, real_place.RACK_TOP]),
                   self.t / self.episode_steps)


def episode(job):
    folder, fix, seed = job
    policy, env = load_policy(folder), CameraLoopEnv(fix, dr=True, episode_steps=STEPS)
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
    return bool(info["is_success"]), env.seen, env.fix.reads / max(env.fix.frames, 1)


if __name__ == "__main__":
    folder = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else SCENES
    for fix in (False, True):
        with Pool(8) as pool:
            r = np.array(pool.map(episode, [(folder, fix, VAL_SEEDS + i) for i in range(n)]))
        print(f"{folder}: tip {'servos + camera offset (continuous check)' if fix else 'servos only':42s} placed "
              f"{100 * r[:, 0].mean():.0f} %  (vial and rack seen in {int(r[:, 1].sum())}/{n}; board read in "
              f"{100 * r[:, 2].mean():.0f} % of frames)", flush=True)
