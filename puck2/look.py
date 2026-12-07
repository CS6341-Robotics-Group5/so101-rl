

import time
import mujoco
import mujoco.viewer

from puck import XML

# compile the XML into a model: everything that never changes
model = mujoco.MjModel.from_xml_string(XML)

# the state: positions, velocities, time
data = mujoco.MjData(model)

# a puck sliding at speed v, with friction mu, stops after v^2 / (2 mu g)
for v in (0.54, 0.65, 0.97): # speeds measured leaving the band (m/s)
    mujoco.mj_resetData(model, data)
    # qvel holds velocities. for a free joint, it holds 3 linear speeds and then three turning rates
    data.joint("puck").qvel[0] = v # x
    # qpos holds the position: x, y, z, and then a quaternion for the rotation
    x0 = data.joint("puck").qpos[0] # x

    mujoco.mj_step(model, data, nstep=2000) # advance forward 2000 ms (2 sec)
    slide = data.joint("puck").qpos[0] - x0


with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
    viewer.cam.lookat[:] = [0.15, 0, 0] # the point the camera looks at: the moddle of our half
    viewer.cam.distance = 0.45 # meters
    viewer.cam.azimuth = 0 # degrees
    viewer.cam.elevation = -50 # degrees

    start = time.time()
    while viewer.is_running() and time.time() - start < 30:
        mujoco.mj_resetData(model, data)
        data.joint("puck").qvel[0] = 0.97
        viewer.sync()
        time.sleep(1)
        while viewer.is_running() and data.time < 1:
            mujoco.mj_step(model, data, nstep=10) # 10ms of physics
            viewer.sync() # drawn on screen
            time.sleep(0.04) # over 40 ms of real time