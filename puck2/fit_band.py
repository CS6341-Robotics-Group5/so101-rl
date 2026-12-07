"""
Fit the band stiffness to the measured shots, then watch a shot
"""

import time
import mujoco
import mujoco.viewer
import numpy as np

from puck import PUCK_HEIGHT, REST_X, XML

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjModel(model)

# array with one stiffness per tendon. 
# fill the existing array in place, so the model sees the change

