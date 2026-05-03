from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
from stable_baselines3 import SAC

from eureka_loop import (
    ENV_ID,
    make_humanoid_hurdle_xml,
    register_env,
    choose_device,
)


def find_models(run_dir: Path) -> list[Path]:
    iter_models = sorted((run_dir / "models").glob("model_iter_*.zip"))
    if iter_models:
        return iter_models

    final_model = run_dir / "sac_humanoid_hurdle.zip"
    if final_model.exists():
        return [final_model]

    return []


def render_gif(
    model_path: Path,
    output_path: Path,
    seed: int,
    device: str,
    max_steps: int,
    fps: int,
) -> float:
    model = SAC.load(str(model_path), device=device)
    env = gym.make(ENV_ID, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)

    frames = []
    episode_reward = 0.0
    try:
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)
            frames.append(env.render())
            if terminated or truncated:
                break
    finally:
        env.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_path, frames, fps=fps)
    return episode_reward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render GIFs from saved Eureka SAC policies.")
    parser.add_argument("--run-dir", default="runs/eureka_auto")
    parser.add_argument("--reward-path", default="reward_functions/current_reward.py")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--obstacle-x", type=float, default=4.0)
    parser.add_argument("--obstacle-height", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "videos"
    device = choose_device(args.device)

    xml_path = make_humanoid_hurdle_xml(
        args.obstacle_x,
        args.obstacle_height,
        output_root=run_dir / "xml_render",
    )
    register_env(xml_path, args.obstacle_x, args.obstacle_height, args.reward_path)

    model_paths = find_models(run_dir)
    if not model_paths:
        raise FileNotFoundError(
            f"No policies found. Expected {run_dir / 'models' / 'model_iter_*.zip'} "
            f"or {run_dir / 'sac_humanoid_hurdle.zip'}"
        )

    print(f"Rendering {len(model_paths)} policy file(s) with device={device}")
    for index, model_path in enumerate(model_paths, start=1):
        if model_path.name.startswith("model_iter_"):
            gif_name = model_path.with_suffix(".gif").name.replace("model_", "")
        else:
            gif_name = "final_policy.gif"

        output_path = output_dir / gif_name
        reward = render_gif(
            model_path=model_path,
            output_path=output_path,
            seed=args.seed + index,
            device=device,
            max_steps=args.max_steps,
            fps=args.fps,
        )
        print(f"Wrote {output_path}  reward={reward:.2f}")


if __name__ == "__main__":
    main()
