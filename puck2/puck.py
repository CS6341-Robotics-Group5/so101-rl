"""
Sling puck in MuJoCo
"""

import mujoco
import numpy as np


# board frame, in meters
# x runs along the board, starting at the robot's end wall
# y runs across it (0 = center line)
# z up from the board's surface

WIDTH = 0.206
LENGTH = 0.33
BAND_X = 0.05 # band is 5cm from end wall
DIVIDER_X = 0.165 # divider sits in the center of the length
DIVIDER_THICKNESS = 0.007
DIVIDER_GAP = 0.034


PUCK_RADIUS = 0.012
PUCK_HEIGHT = 0.008
PUCK_MASS = 0.00278

# where the puck's center sits when it just touches the band
REST_X = BAND_X + 0.004 + PUCK_RADIUS

# win condition: puck center once the whole puck is past the divider
WIN_X = DIVIDER_X + DIVIDER_THICKNESS / 2 + PUCK_RADIUS

# physics timestep: 1ms
DELTA_T = 0.001

BAND_K = 20.0 # stiffness of each half (N/m)
BAND_L0 = 0.08 # spring length (m)


# <default> sets values every <geom> gets unless it says otherwise
# <option> allows us to set the timestep
# <geom> is a shape that collides
# contype and conaffinity decide which geoms can touch each other
# friction is 3 numbers: sliding, twisting, and rolling
# when two geoms touch, MuJoCo uses the larger of their two values
# solref makes contact slightly soft (0.004 is a 4ms spring, 1 means critically damped, so nothing bounces)
# <worldbody> holds everything in the world
# geoms placed directly in the world body are fixed. anything that moves must be places inside a body
# a body is a frame that can move, and the joint says how

XML = f"""
<mujoco>
  <option timestep="{DELTA_T}"/>
  <default><geom contype="1" conaffinity="1" friction="0.2 0.005 0.0001" solref="0.004 1"/></default>
  <visual><global offwidth="960" offheight="540"/></visual>
  <worldbody>
    <light pos="0.165 0 0.6" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="0.3 0.3 0.01" pos="0.165 0 0" rgba="0.85 0.82 0.75 1" friction="0.34 0.005 0.0001"/>
    <geom type="box" size="0.005 {WIDTH / 2 + 0.01} 0.01" pos="-0.005 0 0.01"/>
    <geom type="box" size="0.005 {WIDTH / 2 + 0.01} 0.01" pos="{LENGTH + 0.005} 0 0.01"/>
    <geom type="box" size="{LENGTH / 2} 0.005 0.01" pos="{LENGTH / 2} {WIDTH / 2 + 0.005} 0.01"/>
    <geom type="box" size="{LENGTH / 2} 0.005 0.01" pos="{LENGTH / 2} {-WIDTH / 2 - 0.005} 0.01"/>
    <geom type="box" size="{DIVIDER_THICKNESS / 2} {(WIDTH / 2 - DIVIDER_GAP / 2) / 2} 0.01" pos="{DIVIDER_X} {(WIDTH / 2 + DIVIDER_GAP / 2) / 2} 0.01"/>
    <geom type="box" size="{DIVIDER_THICKNESS / 2} {(WIDTH / 2 - DIVIDER_GAP / 2) / 2} 0.01" pos="{DIVIDER_X} {-(WIDTH / 2 + DIVIDER_GAP / 2) / 2} 0.01"/>

    <!-- the band: two springs from the side walls to a light pocket that cups the puck -->
    <!-- a site is a named point. these sites are the sidewalls -->
    <site name="al" pos="{BAND_X} {WIDTH / 2} {PUCK_HEIGHT / 2}"/>
    <site name="ar" pos="{BAND_X} {-WIDTH / 2} {PUCK_HEIGHT / 2}"/>


    <body name="pocket" pos="{BAND_X} 0 {PUCK_HEIGHT / 2}">
      <!-- the pocket can move along x and across y, but not turn or lift -->
      <!-- add daming and ranges so that it can't fly off -->
      <joint name="px" type="slide" axis="1 0 0" damping="0.002" range="-0.05 0.03"/>
      <joint name="py" type="slide" axis="0 1 0" damping="0.002" range="-0.08 0.08"/>

      <!-- shape: a shallow V (cups the puck the way the stretched band wraps it, so a push stays centred) -->
      <!-- two geoms can touch if either geom's contype shares a set bit (1) with the other's conaffinity -->
      <!-- pocket has contype 2 (10) and conaffinity 0, the walls and board have conaffinity 1 (01), no shared bit, so the pocket passes through them -->
      <!-- the puck has conaffinity 7 (1111), so the pocket touches the puck, and nothing else -->
      <geom name="pocket" type="capsule" fromto="0 0 0 0.006 0.025 0" size="0.004" mass="0.00025" contype="2" conaffinity="0" rgba="0.95 0.8 0.1 1"/>
      <geom type="capsule" fromto="0 0 0 0.006 -0.025 0" size="0.004" mass="0.00025" contype="2" conaffinity="0" rgba="0.95 0.8 0.1 1"/>
      <site name="pc"/>
    </body>

    <body name="puck" pos="0.1 0 {PUCK_HEIGHT / 2}">
      <freejoint name="puck"/>
      <geom name="puck" type="cylinder" size="{PUCK_RADIUS} {PUCK_HEIGHT / 2}" mass="{PUCK_MASS}" contype="1" conaffinity="7" friction="0.05 0.005 0.0001" rgba="0.9 0.2 0.1 1"/>
    </body>

    <body name="tool" gravcomp="1">
      <joint name="tx" type="slide" axis="1 0 0"/>
      <joint name="ty" type="slide" axis="0 1 0"/>
      <joint name="tz" type="slide" axis="0 0 1"/>
      <geom name="tool" type="box" size="0.004 0.012 0.02" pos="0 0 0.02" mass="0.05" contype="0" conaffinity="0" rgba="0.2 0.4 0.9 0.8"/>
    </body>
  </worldbody>
    <!-- frictionless tool-puck contact: with friction the band's squeeze lets the lifting tool drag the 2.8 g puck up -->
  <contact><pair geom1="tool" geom2="puck" condim="1"/></contact>
  <tendon>
    <!-- a spatial tendon is a line through a list of sites, in this case from a sidewall anchor to the pocket -->
    <!-- it pulls with (stiffness) x (how far its length is past the spring length) -->
    <!-- at rest each half is 10.3 cm long, but its spring length is 8, so the band is already stretched and tight -->
    <!-- if you pull the pocket back, both halves stretch more -->
    <spatial name="bl" stiffness="{BAND_K}" springlength="{BAND_L0}"><site site="al"/><site site="pc"/></spatial>
    <spatial name="br" stiffness="{BAND_K}" springlength="{BAND_L0}"><site site="ar"/><site site="pc"/></spatial>
  </tendon>
  <actuator>
    <position joint="tx" kp="50" kv="3.2"/><position joint="ty" kp="50" kv="3.2"/><position joint="tz" kp="50" kv="3.2"/>
  </actuator>
</mujoco>
"""



