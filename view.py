"""Interactive 3D viewer for the scene: python view.py"""
import mujoco
import mujoco.viewer

from so101 import scene

model = mujoco.MjModel.from_xml_path(scene.SCENE_XML)
mujoco.viewer.launch(model, mujoco.MjData(model))
