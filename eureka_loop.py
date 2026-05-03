from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.envs.mujoco.humanoid_v4 import DEFAULT_CAMERA_CONFIG, HumanoidEnv
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
from gymnasium.envs.registration import register
from gymnasium.spaces import Box
from gymnasium.utils.ezpickle import EzPickle

from eureka_reward import load_reward_function
from ollama_eureka import call_ollama, extract_python, PROMPT_TEMPLATE


ENV_ID = "HumanoidHurdle-v0"


@dataclass
class EvalMetrics:
    episode_reward: float
    episode_length: int
    passed_obstacle: bool
    total_hurdle_contacts: int
    mean_x_velocity: float
    min_distance_to_obstacle: float
    max_torso_height: float
    max_min_foot_z: float
    mean_reward_terms: dict[str, float]


def make_humanoid_hurdle_xml(
    obstacle_x: float = 4.0,
    obstacle_height: float = 0.5,
    obstacle_half_width_y: float = 1.0,
    obstacle_half_thickness_x: float = 0.05,
    output_root: str | Path = "runs/eureka_auto/xml",
) -> str:
    with resources.as_file(resources.files("gymnasium.envs.mujoco.assets") / "humanoid.xml") as base_xml_path:
        tree = ET.parse(base_xml_path)
        root = tree.getroot()

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("Could not find <worldbody> in Gymnasium humanoid.xml")

    obstacle_body = ET.SubElement(
        worldbody,
        "body",
        attrib={
            "name": "hurdle_body",
            "pos": f"{obstacle_x} 0 {obstacle_height / 2.0}",
        },
    )
    ET.SubElement(
        obstacle_body,
        "geom",
        attrib={
            "name": "hurdle",
            "type": "box",
            "size": f"{obstacle_half_thickness_x} {obstacle_half_width_y} {obstacle_height / 2.0}",
            "rgba": "0.85 0.2 0.2 1",
            "contype": "1",
            "conaffinity": "1",
            "friction": "1.0 0.1 0.1",
            "mass": "1000",
        },
    )

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    out_path = output_root / f"humanoid_hurdle_{int(time.time() * 1000)}.xml"
    tree.write(str(out_path), encoding="utf-8", xml_declaration=True)
    return str(out_path.resolve())


class HumanoidHurdleEnv(HumanoidEnv, EzPickle):
    def __init__(
        self,
        xml_path: str,
        obstacle_x: float = 4.0,
        obstacle_height: float = 0.5,
        forward_reward_weight: float = 1.25,
        ctrl_cost_weight: float = 0.1,
        healthy_reward: float = 5.0,
        terminate_when_unhealthy: bool = True,
        healthy_z_range: tuple[float, float] = (1.0, 2.0),
        reset_noise_scale: float = 1e-2,
        exclude_current_positions_from_observation: bool = True,
        reward_path: str = "reward_functions/current_reward.py",
        **kwargs,
    ):
        EzPickle.__init__(
            self,
            xml_path,
            obstacle_x,
            obstacle_height,
            forward_reward_weight,
            ctrl_cost_weight,
            healthy_reward,
            terminate_when_unhealthy,
            healthy_z_range,
            reset_noise_scale,
            exclude_current_positions_from_observation,
            reward_path,
            **kwargs,
        )

        self.obstacle_x = float(obstacle_x)
        self.obstacle_height = float(obstacle_height)
        self._passed_obstacle_once = False
        self._forward_reward_weight = forward_reward_weight
        self._ctrl_cost_weight = ctrl_cost_weight
        self._healthy_reward = healthy_reward
        self._terminate_when_unhealthy = terminate_when_unhealthy
        self._healthy_z_range = healthy_z_range
        self._reset_noise_scale = reset_noise_scale
        self._exclude_current_positions_from_observation = exclude_current_positions_from_observation

        observation_space = Box(low=-np.inf, high=np.inf, shape=(500,), dtype=np.float32)
        MujocoEnv.__init__(
            self,
            str(xml_path),
            5,
            observation_space=observation_space,
            default_camera_config=DEFAULT_CAMERA_CONFIG,
            **kwargs,
        )

        self.hurdle_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "hurdle")
        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.left_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
        self.right_foot_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_foot")

        base_obs = super()._get_obs()
        obs_dim = int(base_obs.shape[0] + 2)
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.render_mode = kwargs.get("render_mode", None)
        self.reward_fn = load_reward_function(reward_path)

    def _count_hurdle_contacts(self) -> int:
        count = 0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if contact.geom1 == self.hurdle_geom_id or contact.geom2 == self.hurdle_geom_id:
                count += 1
        return count

    def _get_obs(self):
        base_obs = super()._get_obs()
        torso_x = float(self.data.xpos[self.torso_body_id][0])
        distance_to_obstacle = self.obstacle_x - torso_x
        extra = np.array([distance_to_obstacle, self.obstacle_height], dtype=np.float32)
        return np.concatenate([base_obs.astype(np.float32, copy=False), extra], axis=0)

    def reset_model(self):
        self._passed_obstacle_once = False
        return super().reset_model()

    def step(self, action):
        xy_before = np.array(self.data.qpos[:2], copy=True)
        self.do_simulation(action, self.frame_skip)
        xy_after = np.array(self.data.qpos[:2], copy=True)

        x_velocity = float((xy_after[0] - xy_before[0]) / self.dt)
        torso_pos = self.data.xpos[self.torso_body_id]
        torso_x = float(torso_pos[0])
        torso_z = float(torso_pos[2])
        distance_to_obstacle = self.obstacle_x - torso_x

        left_foot_z = float(self.data.xpos[self.left_foot_body_id][2]) if self.left_foot_body_id >= 0 else torso_z - 1.0
        right_foot_z = float(self.data.xpos[self.right_foot_body_id][2]) if self.right_foot_body_id >= 0 else torso_z - 1.0
        min_foot_z = min(left_foot_z, right_foot_z)

        torso_rot = self.data.xmat[self.torso_body_id].reshape(3, 3)
        upright = float(np.clip(torso_rot[2, 2], -1.0, 1.0))
        hurdle_contact_count = self._count_hurdle_contacts()

        reward_context = {
            "x_velocity": x_velocity,
            "distance_to_obstacle": distance_to_obstacle,
            "torso_x": torso_x,
            "torso_z": torso_z,
            "min_foot_z": min_foot_z,
            "obstacle_x": self.obstacle_x,
            "obstacle_height": self.obstacle_height,
            "upright": upright,
            "is_healthy": self.is_healthy,
            "hurdle_contact_count": hurdle_contact_count,
            "action": action,
            "passed_obstacle_once": self._passed_obstacle_once,
        }
        reward, reward_terms = self.reward_fn(reward_context)
        reward = float(reward)
        reward_terms = {k: float(v) for k, v in reward_terms.items()}
        if reward_terms.get("pass_bonus", 0.0) > 0.0:
            self._passed_obstacle_once = True

        obs = self._get_obs()
        terminated = bool(self.terminated)
        truncated = False
        info = {
            "x_velocity": x_velocity,
            "distance_to_obstacle": distance_to_obstacle,
            "torso_height": torso_z,
            "min_foot_z": min_foot_z,
            "hurdle_contact_count": hurdle_contact_count,
            "reward_terms": reward_terms,
        }
        return obs, reward, terminated, truncated, info


def register_env(xml_path: str, obstacle_x: float, obstacle_height: float, reward_path: str) -> None:
    try:
        register(
            id=ENV_ID,
            entry_point=HumanoidHurdleEnv,
            max_episode_steps=1000,
            kwargs={
                "xml_path": xml_path,
                "obstacle_x": obstacle_x,
                "obstacle_height": obstacle_height,
                "reward_path": reward_path,
            },
        )
    except Exception:
        pass


def write_reward_with_llm(
    model: str,
    host: str,
    reward_path: Path,
    feedback: str,
    archive_root: Path,
    iteration: int,
    attempts: int,
    timeout: int,
    think: bool,
) -> Path:
    current_reward = reward_path.read_text(encoding="utf-8")
    archive_root.mkdir(parents=True, exist_ok=True)
    reward_path.parent.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        prompt_feedback = feedback
        if attempt > 1 and last_error is not None:
            prompt_feedback = (
                f"{feedback}\n\nThe previous generated reward was rejected with this error:\n"
                f"{type(last_error).__name__}: {last_error}\n"
                "Return a valid, executable replacement."
            )

        prompt = PROMPT_TEMPLATE.format(current_reward=current_reward, feedback=prompt_feedback)
        try:
            raw = call_ollama(model, prompt, host, timeout=timeout, think=think)
            code = extract_python(raw)
        except Exception as exc:
            last_error = exc
            print(f"LLM generation attempt {attempt}/{attempts} failed: {type(exc).__name__}: {exc}")
            continue

        archived_path = archive_root / f"reward_iter_{iteration:03d}_attempt_{attempt:02d}_{int(time.time())}.py"
        archived_path.write_text(code, encoding="utf-8")
        try:
            validate_reward(archived_path)
        except Exception as exc:
            last_error = exc
            print(f"Rejected generated reward attempt {attempt}/{attempts}: {type(exc).__name__}: {exc}")
            continue

        reward_path.write_text(code, encoding="utf-8")
        validate_reward(reward_path)
        return archived_path

    raise RuntimeError(f"LLM failed to produce a valid reward after {attempts} attempt(s)") from last_error


def validate_reward(reward_path: Path) -> None:
    reward_fn = load_reward_function(reward_path)
    dummy_ctx = {
        "x_velocity": 1.0,
        "distance_to_obstacle": 1.5,
        "torso_x": 2.5,
        "torso_z": 1.35,
        "min_foot_z": 0.2,
        "obstacle_x": 4.0,
        "obstacle_height": 0.5,
        "upright": 0.9,
        "is_healthy": True,
        "hurdle_contact_count": 0,
        "action": np.zeros(17, dtype=np.float64),
        "passed_obstacle_once": False,
    }
    reward, terms = reward_fn(dummy_ctx)
    float(reward)
    if not isinstance(terms, dict):
        raise TypeError("compute_reward(ctx) must return a reward_terms dict")
    for key, value in terms.items():
        if not isinstance(key, str):
            raise TypeError("reward_terms keys must be strings")
        float(value)


def make_train_env(n_envs: int, seed: int):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.monitor import Monitor

    def make_env_fn():
        env = gym.make(ENV_ID)
        return Monitor(env)

    return make_vec_env(make_env_fn, n_envs=n_envs, seed=seed)


def make_reward_terms_callback():
    from stable_baselines3.common.callbacks import BaseCallback

    class RewardTermsCallback(BaseCallback):
        def _on_step(self) -> bool:
            infos = self.locals.get("infos", [])
            if not infos:
                return True

            keys = sorted({k for info in infos if "reward_terms" in info for k in info["reward_terms"]})
            for key in keys:
                vals = [
                    info["reward_terms"][key]
                    for info in infos
                    if "reward_terms" in info and key in info["reward_terms"]
                ]
                if vals:
                    self.logger.record(f"reward_terms/{key}", float(np.mean(vals)))
            return True

    return RewardTermsCallback()


def build_model(train_env, log_dir: Path, device: str, buffer_size: int, batch_size: int):
    from stable_baselines3 import SAC

    return SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        buffer_size=buffer_size,
        learning_starts=10_000,
        batch_size=batch_size,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto_0.1",
        policy_kwargs=dict(net_arch=[512, 512, 256]),
        tensorboard_log=str(log_dir),
        verbose=0,
        device=device,
    )


def train_once(
    total_timesteps: int,
    n_envs: int,
    seed: int,
    log_dir: Path,
    model_path: Path,
    device: str,
    resume: bool,
    tb_log_name: str,
    buffer_size: int,
    batch_size: int,
) -> Path:
    from stable_baselines3 import SAC

    train_env = make_train_env(n_envs=n_envs, seed=seed)
    try:
        if resume and model_path.exists():
            model = SAC.load(str(model_path), env=train_env, device=device)
        else:
            model = build_model(
                train_env=train_env,
                log_dir=log_dir,
                device=device,
                buffer_size=buffer_size,
                batch_size=batch_size,
            )

        model.learn(
            total_timesteps=total_timesteps,
            progress_bar=True,
            callback=make_reward_terms_callback(),
            tb_log_name=tb_log_name,
            reset_num_timesteps=not resume,
        )
        model.save(str(model_path))
    finally:
        train_env.close()
    return model_path


def evaluate(model_path: Path, seed: int, device: str, max_steps: int = 1200) -> EvalMetrics:
    from stable_baselines3 import SAC

    model = SAC.load(str(model_path), device=device)
    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=seed)

    episode_reward = 0.0
    x_velocities: list[float] = []
    distances: list[float] = []
    torso_heights: list[float] = []
    min_foot_zs: list[float] = []
    total_contacts = 0
    reward_terms_acc: dict[str, list[float]] = {}
    passed_obstacle = False
    episode_length = 0

    try:
        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += float(reward)
            episode_length = step + 1

            x_velocities.append(float(info.get("x_velocity", 0.0)))
            distance = float(info.get("distance_to_obstacle", 0.0))
            distances.append(distance)
            torso_heights.append(float(info.get("torso_height", 0.0)))
            min_foot_zs.append(float(info.get("min_foot_z", 0.0)))
            contacts = int(info.get("hurdle_contact_count", 0))
            total_contacts += contacts
            if distance < -0.4:
                passed_obstacle = True

            for key, value in info.get("reward_terms", {}).items():
                reward_terms_acc.setdefault(key, []).append(float(value))

            if terminated or truncated:
                break
    finally:
        env.close()

    mean_terms = {
        key: float(np.mean(values))
        for key, values in reward_terms_acc.items()
        if values
    }
    return EvalMetrics(
        episode_reward=float(episode_reward),
        episode_length=episode_length,
        passed_obstacle=passed_obstacle,
        total_hurdle_contacts=total_contacts,
        mean_x_velocity=float(np.mean(x_velocities)) if x_velocities else 0.0,
        min_distance_to_obstacle=float(np.min(distances)) if distances else 0.0,
        max_torso_height=float(np.max(torso_heights)) if torso_heights else 0.0,
        max_min_foot_z=float(np.max(min_foot_zs)) if min_foot_zs else 0.0,
        mean_reward_terms=mean_terms,
    )


def feedback_from_metrics(metrics: EvalMetrics, previous_feedback: str) -> str:
    status = "passed the hurdle" if metrics.passed_obstacle else "did not pass the hurdle"
    term_items = sorted(
        metrics.mean_reward_terms.items(),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:8]
    term_summary = ", ".join(f"{key}={value:.3g}" for key, value in term_items) if term_items else "none"
    return f"""
Latest eval only:
reward={metrics.episode_reward:.2f}, steps={metrics.episode_length}, result={status},
contacts={metrics.total_hurdle_contacts}, mean_vx={metrics.mean_x_velocity:.3f},
min_dist={metrics.min_distance_to_obstacle:.3f}, max_torso_z={metrics.max_torso_height:.3f},
max_min_foot_z={metrics.max_min_foot_z:.3f}
top_mean_terms: {term_summary}

Improve next reward. If not passing, add denser approach/takeoff/clearance/post-hurdle progress.
If contacts are high, increase contact penalty. Keep upright/health/action-cost shaping.
""".strip()


def save_metrics(path: Path, iteration: int, reward_file: Path, metrics: EvalMetrics, feedback: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "iteration": iteration,
        "reward_file": str(reward_file),
        "metrics": asdict(metrics),
        "feedback_for_next_iteration": feedback,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an automatic Eureka-style LLM reward/RL training loop.")
    parser.add_argument("--model", default="gemma4:26b", help="Ollama model used to generate rewards.")
    parser.add_argument("--host", default="http://localhost:11434", help="Ollama host URL.")
    parser.add_argument("--ollama-timeout", type=int, default=900, help="Seconds to wait for each Ollama response.")
    parser.add_argument("--think", action="store_true", help="Enable Ollama thinking mode for models that support it.")
    parser.add_argument("--iterations", type=int, default=3, help="Number of Eureka iterations.")
    parser.add_argument("--timesteps", type=int, default=500_000, help="SAC timesteps per iteration.")
    parser.add_argument("--n-envs", type=int, default=4, help="Parallel env count for SAC.")
    parser.add_argument("--buffer-size", type=int, default=200_000, help="SAC replay buffer size.")
    parser.add_argument("--batch-size", type=int, default=512, help="SAC batch size.")
    parser.add_argument("--seed", type=int, default=123, help="Base random seed.")
    parser.add_argument("--eval-seed", type=int, default=7, help="Base evaluation seed.")
    parser.add_argument("--obstacle-x", type=float, default=4.0)
    parser.add_argument("--obstacle-height", type=float, default=0.5)
    parser.add_argument("--reward-path", default="reward_functions/current_reward.py")
    parser.add_argument("--run-dir", default="runs/eureka_auto")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0.")
    parser.add_argument("--resume-policy", action="store_true", help="Continue training the same SAC policy across iterations.")
    parser.add_argument("--skip-initial-llm", action="store_true", help="Train iteration 1 using the existing reward file.")
    parser.add_argument("--llm-attempts", type=int, default=3, help="Reward generation retries per iteration.")
    parser.add_argument(
        "--initial-feedback",
        default="No feedback yet. Improve obstacle crossing while preserving stable locomotion.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reward_path = Path(args.reward_path)
    run_dir = Path(args.run_dir)
    archive_dir = run_dir / "reward_archive"
    log_dir = run_dir / "tb"
    metrics_path = run_dir / "metrics.jsonl"
    model_path = run_dir / "sac_humanoid_hurdle.zip"
    models_dir = run_dir / "models"
    device = choose_device(args.device)

    os.makedirs(run_dir, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    xml_path = make_humanoid_hurdle_xml(args.obstacle_x, args.obstacle_height, output_root=run_dir / "xml")
    register_env(xml_path, args.obstacle_x, args.obstacle_height, str(reward_path))

    feedback = args.initial_feedback
    print(f"Using Ollama model: {args.model}")
    print(f"Using RL device: {device}")
    print(f"Run directory: {run_dir}")

    for iteration in range(1, args.iterations + 1):
        print(f"\n=== Eureka iteration {iteration}/{args.iterations} ===")
        if iteration == 1 and args.skip_initial_llm:
            validate_reward(reward_path)
            reward_file = reward_path
            print(f"Using existing reward: {reward_path}")
        else:
            print("Generating reward with LLM...")
            reward_file = write_reward_with_llm(
                model=args.model,
                host=args.host,
                reward_path=reward_path,
                feedback=feedback,
                archive_root=archive_dir,
                iteration=iteration,
                attempts=args.llm_attempts,
                timeout=args.ollama_timeout,
                think=args.think,
            )
            print(f"Reward written to {reward_path}")
            print(f"Archived reward: {reward_file}")

        print("Training SAC policy...")
        train_once(
            total_timesteps=args.timesteps,
            n_envs=args.n_envs,
            seed=args.seed + iteration,
            log_dir=log_dir,
            model_path=model_path,
            device=device,
            resume=args.resume_policy,
            tb_log_name=f"sac_humanoid_hurdle_iter_{iteration:03d}",
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
        )
        iter_model_path = models_dir / f"model_iter_{iteration:03d}.zip"
        shutil.copy2(model_path, iter_model_path)
        print(f"Saved iteration policy: {iter_model_path}")

        print("Evaluating policy...")
        metrics = evaluate(model_path=model_path, seed=args.eval_seed + iteration, device=device)
        feedback = feedback_from_metrics(metrics, feedback)
        save_metrics(metrics_path, iteration, reward_file, metrics, feedback)

        print(
            "Eval:",
            f"reward={metrics.episode_reward:.2f}",
            f"passed={metrics.passed_obstacle}",
            f"contacts={metrics.total_hurdle_contacts}",
            f"mean_vx={metrics.mean_x_velocity:.3f}",
        )
        print(f"Saved metrics: {metrics_path}")

    print("\nDone.")
    print(f"Final policy: {model_path}")
    print(f"TensorBoard logs: {log_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise
