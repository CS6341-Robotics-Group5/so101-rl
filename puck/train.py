"""PPO on the sling-puck env (sim.py), SB3, one process per core. Checkpoints + success rate in puck/runs/<run>/.

    cd puck
    uv run --no-sync python train.py --run puck_v1 --steps 150e6       # overnight on the Mac
    uv run --no-sync python train.py --run puck_v2 --steps 30e6 --init runs/puck_v1/latest.zip   # occluded-puck fine-tune
    uv run --no-sync python train.py --eval runs/puck_v1/latest.zip     # success rate over 200 episodes
    uv run --no-sync python train.py --eval runs/puck_v1/latest.zip --episodes 6 --video puck_v1.mp4
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

import sim

HERE = os.path.dirname(os.path.abspath(__file__))


def evaluate(path, n=200, video=None):
    """Success rate; with video, the first n episodes as an mp4 (top view, 20 fps = real time)."""
    model, env = PPO.load(path, device="cpu"), sim.PuckEnv()
    if video:
        import cv2
        import mujoco
        ren, cam = mujoco.Renderer(env.m, 540, 960), mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0.165, 0, 0), 0.45, 180, -60
        out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 20, (960, 540))
    wins = 0
    for i in range(n):
        o, _ = env.reset(seed=10_000 + i)
        while True:
            o, r, term, trunc, info = env.step(model.predict(o, deterministic=True)[0])
            if video:
                ren.update_scene(env.d, cam)
                out.write(ren.render()[:, :, ::-1])
            if term or trunc:
                wins += info["is_success"]
                break
    if video:
        out.release()
    print(f"{path}: {wins}/{n} = {100 * wins / n:.1f}% through the gap")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="puck_v1")
    p.add_argument("--steps", type=float, default=150e6)
    p.add_argument("--envs", type=int, default=os.cpu_count())
    p.add_argument("--init", help="start from this model.zip (fine-tune)")
    p.add_argument("--explore", action="store_true", help="with --init: action noise back to 0.5 and the full learning rate, to find a new behaviour")
    p.add_argument("--eval")
    p.add_argument("--video", help="with --eval: save the first --episodes episodes here (mp4)")
    p.add_argument("--episodes", type=int, default=200)
    args = p.parse_args()
    if args.eval:
        evaluate(args.eval, args.episodes, args.video)
        raise SystemExit
    out = os.path.join(HERE, "runs", args.run)
    venv = VecMonitor(SubprocVecEnv([lambda: sim.PuckEnv()] * args.envs))
    if args.init:  # fine-tune (e.g. puck_v1 -> the camera-occlusion obs), lower learning rate
        model = PPO.load(args.init, env=venv, device="cpu", learning_rate=3e-4 if args.explore else 1e-4, tensorboard_log=out)
        if args.explore:  # a trained policy's noise is ~0.06: too little to find e.g. a lift release in place of a slide (12-13)
            model.policy.log_std.data.fill_(-0.7)
    else:
        model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=4096, n_epochs=5, learning_rate=3e-4, gamma=0.99,
                    policy_kwargs=dict(net_arch=[256, 256]), device="cpu", verbose=1, tensorboard_log=out)
    save = CheckpointCallback(max(1, int(5e6) // args.envs), out, name_prefix="ckpt")
    model.learn(int(args.steps), callback=save, progress_bar=False)
    model.save(os.path.join(out, "latest"))
