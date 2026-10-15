"""Offscreen rendering helpers. Written by notebooks/01_scene.ipynb.

How this fits: a side tool for every stage (scene -> env -> training -> policy). It turns simulation state into
images and runs whole episodes, so you can watch a scene, a random agent, or a trained policy as a video.

Key concepts for this file:
- Offscreen rendering: MuJoCo draws into an array instead of a window, which works on headless machines.
- Episode rollout: reset once, then call step() until terminated (task ended) or truncated (time limit).
"""
import imageio_ffmpeg
import mediapy
import mujoco

mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())  # bundled ffmpeg: no system install needed


def render(model, data, camera=-1, height=480, width=640):
    """One RGB image. camera=-1 is the free camera; or pass a name like "c920"."""
    with mujoco.Renderer(model, height, width) as r:
        r.update_scene(data, camera=camera)   # copy the current state (data) into the renderer's scene
        return r.render()


def rollout(env, policy=None, seed=0):
    """Run one episode; returns (frames, last info). policy(obs) -> action; None = random."""
    obs, _ = env.reset(seed=seed)   # the seed fixes the episode's random setup, so runs are repeatable
    frames, done = [env.render()], False
    while not done:
        # A policy maps an observation to an action. Random actions are a baseline: what does "no skill" look like?
        action = env.action_space.sample() if policy is None else policy(obs)
        obs, _, term, trunc, info = env.step(action)
        frames.append(env.render())
        done = term or trunc
    return frames, info
