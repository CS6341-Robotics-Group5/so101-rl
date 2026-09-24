"""Offscreen rendering helpers. Written by notebooks/01_scene.ipynb."""
import imageio_ffmpeg
import mediapy
import mujoco

mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())  # bundled ffmpeg: no system install needed


def render(model, data, camera=-1, height=480, width=640):
    """One RGB image. camera=-1 is the free camera; or pass a name like "c920"."""
    with mujoco.Renderer(model, height, width) as r:
        r.update_scene(data, camera=camera)
        return r.render()


def rollout(env, policy=None, seed=0):
    """Run one episode; returns (frames, last info). policy(obs) -> action; None = random."""
    obs, _ = env.reset(seed=seed)
    frames, done = [env.render()], False
    while not done:
        action = env.action_space.sample() if policy is None else policy(obs)
        obs, _, term, trunc, info = env.step(action)
        frames.append(env.render())
        done = term or trunc
    return frames, info
