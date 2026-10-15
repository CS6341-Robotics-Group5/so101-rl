"""SO-101 reach environment. Written by notebooks/02_reach.ipynb.

How this fits: step 2 of the pipeline (scene -> env -> training -> policy). It wraps the MuJoCo scene from
scene.py in a Gymnasium environment, the standard interface RL libraries expect. The task here is the warm-up:
move the gripper tip to a random point in space. lift.py builds the real task (LiftEnv) on top of this class.

Key concepts for this file:
- MjModel vs MjData: MjModel is the fixed description (shapes, masses, joint limits); MjData is the changing
  state (qpos = joint positions, qvel = joint velocities, ctrl = actuator commands, plus computed positions).
- Actuators are position servos: ctrl is a target joint angle, and the simulated motor pushes toward it,
  like the real arm's servos. The policy nudges these targets rather than setting torques.
- Gymnasium loop: reset() starts an episode and returns the first observation (what the policy sees).
  step(action) applies the action and returns (observation, reward, terminated, truncated, info).
  terminated = the task itself ended; truncated = we ran out of time. Reach never terminates, only truncates.
- Substeps: one policy step = SUBSTEPS physics steps, so the agent decides at 60 Hz while physics runs at 240 Hz.
"""
import gymnasium as gym
import mujoco
import numpy as np

from so101 import sampler, scene

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SUBSTEPS = 4        # 4 x 1/240 s = 1/60 s per policy step
MAX_DELTA = 0.05    # max joint-target change per step (rad)
ACTION_COST = 0.001


def reach_reward(tip, target, action):
    # Reward is the learning signal RL maximizes. Here: closer is better (negative distance), and a small
    # penalty on big actions discourages wild, energy-wasting moves.
    return -np.linalg.norm(tip - target) - ACTION_COST * np.sum(action ** 2)


def reach_obs(qpos, qvel, tip, target, prev_action):
    # The observation is everything the policy gets to see. target - tip is redundant but handy: it hands the
    # network the direction to move directly. prev_action helps it act smoothly. 6+6+3+3+3+6 = 27 numbers.
    return np.concatenate([qpos, qvel, tip, target, target - tip, prev_action]).astype(np.float32)


class ReachEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None, episode_steps=300):   # 300 steps at 60 Hz = a 5 s episode
        self.model = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
        self.data = mujoco.MjData(self.model)
        # qpos and qvel are flat arrays for the whole scene (vials too). Look up where each arm joint lives.
        # They need separate indexes: a freejoint uses 7 qpos slots (quaternion) but only 6 qvel slots.
        self.qadr = np.array([self.model.joint(j).qposadr[0] for j in ARM])
        self.vadr = np.array([self.model.joint(j).dofadr[0] for j in ARM])
        self.lo, self.hi = self.model.actuator_ctrlrange.T.copy()   # allowed range of each servo target
        self.tip = self.model.site("gripperframe").id   # a site = a named point; this one sits between the jaws
        self.render_mode, self.episode_steps = render_mode, episode_steps
        # Actions are in [-1, 1] per joint: RL algorithms work best with small, symmetric ranges.
        # step() scales them to real joint-target changes.
        self.action_space = gym.spaces.Box(-1, 1, (6,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (27,), np.float32)
        self._renderer = None

    def _fk(self, q):
        # Forward kinematics (joint angles -> tip position) without simulating any time passing.
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.tip].copy()

    def _obs(self):
        d = self.data
        return reach_obs(d.qpos[self.qadr], d.qvel[self.vadr], d.site_xpos[self.tip],
                         self.target, self.prev_action)

    def reset(self, seed=None, options=None):
        # super().reset seeds self.np_random. All randomness comes from it, so the same seed gives the same episode.
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)   # vials + rack back to their parked spots
        cfg = sampler.sample_reach(self.np_random, self._fk, self.lo, self.hi)
        self.target = cfg["target"]
        self.data.qpos[self.qadr] = cfg["q_start"]
        self.data.ctrl[:] = cfg["q_start"]   # servo targets = current pose, so the arm doesn't lurch at the start
        mujoco.mj_forward(self.model, self.data)   # recompute derived values (e.g. site positions) for the new qpos
        self.prev_action = np.zeros(6)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1, 1)
        # Actions are deltas: each step moves the servo targets by at most MAX_DELTA rad. This keeps motion
        # smooth and safe (the same rule carries over to the real arm) and makes exploring easier.
        self.data.ctrl[:] = np.clip(self.data.ctrl + MAX_DELTA * action, self.lo, self.hi)
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)   # advance physics 4 x 1/240 s
        self.prev_action = action
        self.t += 1
        tip = self.data.site_xpos[self.tip]
        reward = reach_reward(tip, self.target, action)
        truncated = self.t >= self.episode_steps   # time limit, not a task ending
        return self._obs(), reward, False, truncated, {"distance": float(np.linalg.norm(tip - self.target))}

    def render(self):
        # Offscreen rendering: draws a camera image into an array, no window needed.
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera="c920")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
