"""SO-101 reach environment. Written by notebooks/02_reach.ipynb."""
import gymnasium as gym
import mujoco
import numpy as np

from so101 import sampler, scene

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SUBSTEPS = 4        # 4 x 1/240 s = 1/60 s per policy step
MAX_DELTA = 0.05    # max joint-target change per step (rad)
ACTION_COST = 0.001


def reach_reward(tip, target, action):
    return -np.linalg.norm(tip - target) - ACTION_COST * np.sum(action ** 2)


def reach_obs(qpos, qvel, tip, target, prev_action):
    return np.concatenate([qpos, qvel, tip, target, target - tip, prev_action]).astype(np.float32)


class ReachEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None, episode_steps=300):
        self.model = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
        self.data = mujoco.MjData(self.model)
        self.qadr = np.array([self.model.joint(j).qposadr[0] for j in ARM])
        self.vadr = np.array([self.model.joint(j).dofadr[0] for j in ARM])
        self.lo, self.hi = self.model.actuator_ctrlrange.T.copy()
        self.tip = self.model.site("gripperframe").id
        self.render_mode, self.episode_steps = render_mode, episode_steps
        self.action_space = gym.spaces.Box(-1, 1, (6,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (27,), np.float32)
        self._renderer = None

    def _fk(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.tip].copy()

    def _obs(self):
        d = self.data
        return reach_obs(d.qpos[self.qadr], d.qvel[self.vadr], d.site_xpos[self.tip],
                         self.target, self.prev_action)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)   # vials + rack back to their parked spots
        cfg = sampler.sample_reach(self.np_random, self._fk, self.lo, self.hi)
        self.target = cfg["target"]
        self.data.qpos[self.qadr] = cfg["q_start"]
        self.data.ctrl[:] = cfg["q_start"]
        mujoco.mj_forward(self.model, self.data)
        self.prev_action = np.zeros(6)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.data.ctrl[:] = np.clip(self.data.ctrl + MAX_DELTA * action, self.lo, self.hi)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)
        self.prev_action = action
        self.t += 1
        tip = self.data.site_xpos[self.tip]
        reward = reach_reward(tip, self.target, action)
        truncated = self.t >= self.episode_steps
        return self._obs(), reward, False, truncated, {"distance": float(np.linalg.norm(tip - self.target))}

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera="c920")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
