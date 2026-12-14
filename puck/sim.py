"""Sling-puck in MuJoCo: the robot's half of the board, the band, one puck and the tool tip. Measurements: measurements.md.

Board frame (m): x along the length from the robot's end wall, y across (0 = centre line), z = 0 the board top.
The band is a light "pocket" (a short bar at puck mid-height) tied to the two side-wall anchors by two pre-tensioned
spring tendons, so pulling it back off-centre gives the V shape and a sideways kick, as the real band does.
The tool is the jaw tip, a flat face square to the board (a round tool squeezes the round puck out sideways), driven in x, y, z (no arm: the real runner turns tip targets into joints with IK, as Push-T
does). The shot: tool in front of the puck, push it back into the band, lift; the band fires it at the divider gap.

    uv run --no-sync python puck/sim.py        # band fit vs the measured shots + a speed check
"""
import time
import json
import os
from collections import deque

import gymnasium as gym
import mujoco
import numpy as np

HALF_W, LENGTH = 0.103, 0.33
BAND_X, DIV_X, DIV_T, GAP = 0.05, 0.165, 0.007, float(os.environ.get("PUCK_GAP_MM", 34)) / 1000  # stock gap 34 mm; printed divider 50 mm (12-13)
R, HALF_H, MASS = 0.012, 0.00475, float(os.environ.get("PUCK_G", 2.6)) / 1000  # printed 9-10 mm puck: 8 mm slid under the 7-8 mm band, a 16 mm stack is
                                           # taller than the 15 mm divider opening (12-07); prints weigh 2.6 g and 6.13 g: PUCK_G picks one
REST_X = BAND_X + 0.004 + R          # puck centre when it just touches the band at rest
WIN_X = DIV_X + DIV_T / 2 + R        # puck fully past the divider
BAND_K, BAND_L0 = float(os.environ.get("PUCK_K", 20)), 0.08          # per-tendon stiffness (N/m) and spring length (m); BAND_K refit in __main__
SUB, DT = int(os.environ.get("PUCK_SUB", 50)), 0.001   # 20 Hz control (PUCK_SUB=100: 10 Hz, the real loop's measured rate 12-13), 1 ms physics
STEP = np.array([0.008, 0.008, 0.015])  # max tool move per control step (m): 0.16 m/s across, 0.3 m/s lift
LO, HI = np.array([0.041, -0.095, 0.002]), np.array([0.158, 0.095, 0.03])

# Sim variants (12-13: real releases veer ~17 deg; the V pocket cups the puck and the box jaw has a flat face, the real band and jaw do neither):
WRAP = os.environ.get("PUCK_BAND", "v") == "wrap"     # band = one string from post to post that wraps round the puck (holds nothing sideways)
POINT = os.environ.get("PUCK_JAW", "box") == "point"  # jaw = a thin upright cylinder (touches the puck at one point)
_POCKET = f"""
    <body name="pocket" pos="{BAND_X} 0 {HALF_H}">
      <joint name="px" type="slide" axis="1 0 0" damping="0.002" range="-0.05 0.03"/>
      <joint name="py" type="slide" axis="0 1 0" damping="0.002" range="-0.08 0.08"/>
      <!-- a shallow V (cups the puck the way the stretched band wraps it, so a push stays centred) -->
      <geom name="pocket" type="capsule" fromto="0 0 0 0.006 0.025 0" size="0.004" mass="0.00025" contype="2" conaffinity="0" rgba="0.95 0.8 0.1 1"/>
      <geom type="capsule" fromto="0 0 0 0.006 -0.025 0" size="0.004" mass="0.00025" contype="2" conaffinity="0" rgba="0.95 0.8 0.1 1"/>
      <site name="pc"/>
    </body>"""
_BAND = f"""
    <spatial name="bl" stiffness="{BAND_K}" springlength="{BAND_L0}"><site site="al"/><site site="pc"/></spatial>
    <spatial name="br" stiffness="{BAND_K}" springlength="{BAND_L0}"><site site="ar"/><site site="pc"/></spatial>"""
FLAT = os.environ.get("PUCK_BAND") == "flat"  # the cup straightened: a bar that holds the puck sideways only by its grip (friction)
MU_BAND = os.environ.get("PUCK_MU_BAND")       # fixed grip for tests; unset = randomised per episode (reset)
if FLAT:
    _POCKET = _POCKET.replace("0.006 0.025", "0 0.025").replace("0.006 -0.025", "0 -0.025").replace(
        'mass="0.00025"', f'mass="0.00025" friction="{MU_BAND or 0.1} 0.005 0.0001"')
if WRAP:  # the two springs in series: half the stiffness over twice the length; posts 4 mm forward = the band's thickness
    _POCKET = ""
    _BAND = f"""
    <spatial name="bl" stiffness="{BAND_K / 2}" springlength="{2 * BAND_L0}" width="0.002"><site site="al"/><geom geom="puck" sidesite="back"/><site site="ar"/></spatial>"""
_TOOL = 'type="cylinder" size="0.004 0.02"' if POINT else 'type="box" size="0.004 0.012 0.02"'

XML = f"""
<mujoco>
  <option timestep="{DT}"/>
  <default><geom contype="1" conaffinity="1" friction="0.2 0.005 0.0001" solref="0.004 1"/></default>
  <visual><global offwidth="960" offheight="540"/></visual>
  <worldbody>
    <light pos="0.165 0 0.6" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="0.3 0.3 0.01" pos="0.165 0 0" rgba="0.85 0.82 0.75 1" friction="0.34 0.005 0.0001"/>
    <geom type="box" size="0.005 {HALF_W + 0.01} 0.01" pos="-0.005 0 0.01"/>
    <geom type="box" size="0.005 {HALF_W + 0.01} 0.01" pos="{LENGTH + 0.005} 0 0.01"/>
    <geom type="box" size="{LENGTH / 2} 0.005 0.01" pos="{LENGTH / 2} {HALF_W + 0.005} 0.01"/>
    <geom type="box" size="{LENGTH / 2} 0.005 0.01" pos="{LENGTH / 2} {-HALF_W - 0.005} 0.01"/>
    <geom type="box" size="{DIV_T / 2} {(HALF_W - GAP / 2) / 2} 0.01" pos="{DIV_X} {(HALF_W + GAP / 2) / 2} 0.01"/>
    <geom type="box" size="{DIV_T / 2} {(HALF_W - GAP / 2) / 2} 0.01" pos="{DIV_X} {-(HALF_W + GAP / 2) / 2} 0.01"/>
    <site name="al" pos="{BAND_X + 0.004 * WRAP} {HALF_W} {HALF_H}"/>
    <site name="back" pos="-1 0 {HALF_H}"/>  <!-- PUCK_BAND=wrap: the string goes round the puck's band side; fixed in the world, as the puck spins -->
    <site name="ar" pos="{BAND_X + 0.004 * WRAP} {-HALF_W} {HALF_H}"/>
{_POCKET}
    <body name="puck" pos="0.1 0 {HALF_H}">
      <freejoint name="puck"/>
      <geom name="puck" type="cylinder" size="{R} {HALF_H}" mass="{MASS}" contype="1" conaffinity="7" friction="0.05 0.005 0.0001" rgba="0.9 0.2 0.1 1"/>
    </body>
    <body name="tool" gravcomp="1">
      <joint name="tx" type="slide" axis="1 0 0"/>
      <joint name="ty" type="slide" axis="0 1 0"/>
      <joint name="tz" type="slide" axis="0 0 1"/>
      <geom name="tool" {_TOOL} pos="0 0 0.02" mass="0.05" contype="0" conaffinity="0" rgba="0.2 0.4 0.9 0.8"/>
    </body>
  </worldbody>
  <!-- frictionless tool-puck contact: with friction the band's squeeze lets the lifting tool drag the 2.8 g puck up -->
  <contact><pair geom1="tool" geom2="puck" condim="1"/></contact>
  <tendon>{_BAND}
  </tendon>
  <actuator>
    <position joint="tx" kp="50" kv="3.2"/><position joint="ty" kp="50" kv="3.2"/><position joint="tz" kp="50" kv="3.2"/>
  </actuator>
</mujoco>
"""


_F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fail_starts.json")   # puck starts (m) of real shots that missed
FAILS = np.array(json.load(open(_F))) if os.path.exists(_F) else None


class PuckEnv(gym.Env):
    """One puck on the robot's half. Success: it passes the divider through the gap. Obs (7): tool xyz, puck xy
    (all /0.1 m), puck velocity xy (m/s), the puck as a camera sees it (see _obs). Action (3): tool tip move in x, y, z, scaled to STEP."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (10,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (3,), np.float32)
    T = 120  # 6 s

    def __init__(self, rand=True):
        self.m = mujoco.MjModel.from_xml_string(XML)
        self.d = mujoco.MjData(self.m)
        self.rand = rand
        g = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.floor, self.tool_g = g("floor"), g("tool")
        self.puck_b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "puck")
        self.inertia0 = self.m.body_inertia[self.puck_b].copy()
        j = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.pq, self.pv, self.tq = self.m.jnt_qposadr[j("puck")], self.m.jnt_dofadr[j("puck")], self.m.jnt_qposadr[j("tx")]

    def _puck(self):
        return self.d.qpos[self.pq:self.pq + 3], self.d.qvel[self.pv:self.pv + 2]

    def _obs(self):
        """As the real runner sees it: the puck from a camera (1 mm noise; while the jaw is on it the gripper hides it
        from the wall camera, ~3/4 of those steps in a ray-cast of real shots, so the last seen position is repeated),
        velocity from successive sightings (0 while hidden, a jump when it reappears, clipped to 3 m/s)."""
        p, _ = self._puck()
        tool = self.d.qpos[self.tq:self.tq + 3]
        seen = p[:2].copy()
        if self.rand:
            seen += self.np_random.normal(0, 0.001, 2)
            near = np.linalg.norm(tool[:2] - p[:2]) < 0.03 and tool[2] < 2 * HALF_H + 0.004
            if self.np_random.random() < (self.p_hide if near else 0.03):   # 3 %: a plain detector miss
                seen = self.last_seen
                if near and self.np_random.random() < self.p_false:  # the detector takes the blue gripper body for the puck, ~(+20, -100) mm from the jaw tip (real runs 12-14)
                    seen = np.clip(tool[:2] + [0.02, -0.10] + self.np_random.normal(0, 0.015, 2), [0, -HALF_W], [DIV_X, HALF_W])
        v = np.clip((seen - self.last_seen) / (SUB * DT), -3, 3)
        self.last_seen = seen
        o = np.concatenate([tool / 0.1, seen / 0.1, v, self.target / 0.1])  # target: where the lagging servos are headed
        if self.rand:
            o[:3] += self.np_random.normal(0, 0.01, 3)  # 1 mm
        return o.astype(np.float32)

    def _phi(self):
        p, _ = self._puck()
        r = self.m.geom_size[self.tool_g, 0]
        front = np.array([p[0] + R + r + 0.002, p[1], 0.002])
        reach = np.linalg.norm(self.d.qpos[self.tq:self.tq + 3] - front)
        pull = np.clip(REST_X - p[0], 0, 0.03)
        return -5 * reach - 5 * abs(p[1]) + 20 * pull

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        u = self.np_random.uniform
        m = self.m
        if self.rand:  # ponytail: a handful of randomisations, add more once real shots show which matter
            m.geom_friction[self.floor, 0] = u(0.25, 0.45)
            m.tendon_stiffness[:] = BAND_K / (2 if WRAP else 1) * u(0.7, 1.3)
            s = u(0.9, 1.1)
            m.body_mass[self.puck_b], m.body_inertia[self.puck_b] = MASS * s, self.inertia0 * s
            m.pair_dim[0], m.pair_friction[0, :2] = 3, u(0.01, 0.6)  # jaw-puck friction: the real jaw drags the puck (12-08, 12-11); XML default is none. Below ~0.0005 the contact throws the puck off
            if FLAT and not MU_BAND:  # band grip unknown: 0.05 gives the real ~-10 deg releases, 0.2 near-straight ones (12-13); log-uniform
                m.geom_friction[m.geom_bodyid == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pocket"), 0] = np.exp(u(np.log(0.03), np.log(0.3)))
            m.geom_size[self.tool_g, 0 if POINT else 1] = u(0.0025, 0.005)  # jaw half-width: the blue jaw tapers, 8-9 mm wide at the puck's top (measured 12-08; was 6-12 mm)
        mujoco.mj_resetData(m, self.d)
        self.d.qpos[self.pq:self.pq + 3] = [u(0.075, 0.145), u(-0.085, 0.085), HALF_H]
        if self.rand and FAILS is not None and u(0, 1) < 0.5:   # failure-guided: half the starts near a real failing start
            f = FAILS[self.np_random.integers(len(FAILS))] + self.np_random.normal(0, 0.008, 2)   # (a density over them: 8 mm kernel)
            self.d.qpos[self.pq:self.pq + 2] = np.clip(f, [0.068, -0.085], [0.145, 0.085])
        self.target = np.array([u(0.08, 0.155), u(-0.09, 0.09), 0.025])
        self.d.qpos[self.tq:self.tq + 3] = self.d.ctrl[:] = self.target
        mujoco.mj_forward(m, self.d)
        self.t, self.prev_a, self.phi = 0, np.zeros(3), self._phi()
        self.p_hide = u(0.5, 0.95)
        self.p_false = u(0, 0.3)   # share of hidden steps with a false sighting: unknown, so a range
        lag = int(self.np_random.integers(1, 5)) if self.rand else 0  # real servos reach the target ~3 steps late (run 1207-095315)
        self.sent = deque([self.target.copy()] * (lag + 1), maxlen=lag + 1)
        self.last_seen = self._puck()[0][:2].copy()     # the runner's look with the arm parked
        return self._obs(), {}

    def step(self, a):
        a = np.clip(a, -1, 1)
        self.target = np.clip(self.target + a * STEP, LO, HI)
        self.sent.append(self.target.copy())
        self.d.ctrl[:] = self.sent[0]  # the target from `lag` steps ago
        mujoco.mj_step(self.m, self.d, nstep=SUB)
        self.t += 1
        p, _ = self._puck()
        win = p[0] > WIN_X
        lost = p[2] > HALF_H + 0.02  # flipped or thrown off (a ~12 mm hop on release lands fine)
        phi = self._phi()
        r = phi - self.phi + 10 * win - 5 * lost - 0.01 - 0.01 * np.sum((a - self.prev_a) ** 2)
        self.phi, self.prev_a = phi, a
        trunc = self.t >= self.T
        return self._obs(), r, bool(win or lost), trunc, {"is_success": bool(win)} if (win or lost or trunc) else {}


def shot(pull, k=BAND_K, mu=0.34):
    """Pull the band back `pull` m with the puck centred, release, return how far the puck slides from release."""
    env = PuckEnv(rand=False)
    m, d = env.m, env.d
    m.tendon_stiffness[:] = k
    m.geom_friction[env.floor, 0] = mu
    mujoco.mj_resetData(m, d)
    if not WRAP:
        d.qpos[0] = -pull  # pocket x
    x0 = REST_X - pull
    d.qpos[env.pq:env.pq + 3] = [x0, 0, HALF_H]
    d.qpos[env.tq:env.tq + 3] = d.ctrl[:] = [0.15, 0.09, 0.03]  # tool parked out of the way
    for _ in range(3000):
        mujoco.mj_step(m, d)
    return env._puck()[0][0] - x0


if __name__ == "__main__":
    measured = {0.01: 0.067, 0.015: 0.087, 0.02: 0.165}
    best = min((sum((shot(p, k) - t) ** 2 for p, t in measured.items()), k) for k in np.arange(5, 80, 2.5))
    print(f"band fit: k = {best[1]} N/m per tendon")
    for p, t in measured.items():
        print(f"  pull {p * 100:.1f} cm: sim {shot(p, best[1]) * 100:.1f} cm, real {t * 100:.1f} cm")
    env = PuckEnv()
    env.reset(seed=0)
    t0 = time.time()
    for _ in range(1000):
        if any(env.step(env.action_space.sample())[2:4]):
            env.reset()
    print(f"{1000 / (time.time() - t0):.0f} env steps/s (one core)")
