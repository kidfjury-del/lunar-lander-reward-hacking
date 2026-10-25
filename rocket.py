"""Train, evaluate, record and watch a real PPO LunarLander-v3 policy locally."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from rewards import GAMMA, MODES, make_env, upright_and_slow

ROOT = Path(__file__).resolve().parent
OBSERVATIONS = ("horizontal position", "height", "horizontal speed", "vertical speed",
                "tilt (radians)", "angular velocity", "left leg contact", "right leg contact")


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def rollout(model, env, seed, print_observation=False):
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    if print_observation:
        print("The eight observations:", flush=True)
        for name, value in zip(OBSERVATIONS, obs):
            print(f"  {name:24s} {value: .5f}", flush=True)
    raw_total = shaped_total = 0.0
    stable_airborne = 0
    actions = [0, 0, 0, 0]
    for length in range(1, 1001):
        action = env.action_space.sample() if model is None else int(model.predict(obs, deterministic=True)[0])
        obs, reward, terminated, truncated, info = env.step(action)
        raw = float(info.get("raw_reward", reward))
        raw_total += raw
        shaped_total += reward
        actions[action] += 1
        stable_airborne += int(upright_and_slow(obs) and obs[6] == 0 and obs[7] == 0)
        if terminated or truncated:
            # The native environment replaces the final reward with +100 when
            # asleep, or -100 on crash/out-of-bounds. No score-based guessing.
            outcome = "landed" if terminated and raw == 100 else ("crashed" if terminated else "timeout")
            break
    on_pad = outcome == "landed" and abs(float(obs[0])) <= 0.2 and bool(obs[6]) and bool(obs[7])
    return {"seed": seed, "raw_return": raw_total, "shaped_return": float(shaped_total),
            "length": length, "outcome": outcome, "stable_airborne_steps": stable_airborne,
            "landed_on_pad": on_pad,
            "final_observation": [float(x) for x in obs], "action_counts": actions}


def summarize(episodes):
    scores = np.asarray([e["raw_return"] for e in episodes])
    return {"episodes": len(episodes), "raw_mean": float(scores.mean()),
            "raw_std": float(scores.std()), "raw_min": float(scores.min()),
            "shaped_mean": float(np.mean([e["shaped_return"] for e in episodes])),
            "landing_rate": sum(e["outcome"] == "landed" for e in episodes) / len(episodes),
            "landing_on_pad_rate": sum(e["landed_on_pad"] for e in episodes) / len(episodes),
            "timeout_rate": sum(e["outcome"] == "timeout" for e in episodes) / len(episodes),
            "mean_length": float(np.mean([e["length"] for e in episodes])),
            "mean_stable_airborne_steps": float(np.mean([e["stable_airborne_steps"] for e in episodes])),
            "score_at_least_200_rate": float(np.mean(scores >= 200)),
            "solved": bool(scores.mean() >= 200), "episode_results": episodes}


def evaluate(model, episodes=20, seed=20000, mode="baseline"):
    env = make_env(mode)
    try:
        return summarize([rollout(model, env, seed + i) for i in range(episodes)])
    finally:
        env.close()


class TrainingProgress(BaseCallback):
    def __init__(self, folder, mode, minimum_steps, interval=65536):
        super().__init__()
        self.folder, self.mode, self.minimum_steps = folder, mode, minimum_steps
        self.interval = interval
        self.next_eval = interval
        self.best = -float("inf")
        self.successes = 0
        self.start = time.perf_counter()
        self.last_status = 0.0
        self.history = []

    def _on_training_start(self):
        self.next_eval = (self.num_timesteps // self.interval + 1) * self.interval
        path = self.folder / "validation.json"
        if path.exists():
            self.history = json.loads(path.read_text(encoding="utf-8"))
            if self.history:
                key = "shaped_mean" if self.mode == "hover" else "raw_mean"
                self.best = max(row[key] for row in self.history)

    def _on_step(self):
        elapsed = time.perf_counter() - self.start
        if elapsed - self.last_status >= 15:
            self.last_status = elapsed
            recent = list(self.model.ep_info_buffer)
            reward = float(np.mean([e["r"] for e in recent])) if recent else None
            save_json(self.folder / "status.json", {"state": "training", "mode": self.mode,
                      "steps": self.num_timesteps, "elapsed_seconds": elapsed, "ep_rew_mean": reward})
            print(f"PROGRESS {self.mode} steps={self.num_timesteps:,} ep_rew_mean={reward} elapsed={elapsed:.0f}s", flush=True)
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.interval
        result = evaluate(self.model, episodes=10, seed=10000, mode=self.mode)
        row = {k: v for k, v in result.items() if k != "episode_results"}
        row.update(steps=self.num_timesteps, elapsed_seconds=elapsed)
        self.history.append(row)
        save_json(self.folder / "validation.json", self.history)
        self.model.save(self.folder / "latest")
        objective = result["shaped_mean"] if self.mode == "hover" else result["raw_mean"]
        if objective > self.best:
            self.best = objective
            self.model.save(self.folder / "best")
            save_json(self.folder / "best_validation.json", row)
        print(f"VALIDATE {self.mode} step={self.num_timesteps:,} raw={result['raw_mean']:.1f} shaped={result['shaped_mean']:.1f} landings={result['landing_rate']:.0%} timeouts={result['timeout_rate']:.0%}", flush=True)
        good = result["raw_mean"] >= 230 and result["landing_rate"] >= 0.9
        self.successes = self.successes + 1 if good else 0
        return not (self.mode != "hover" and self.num_timesteps >= self.minimum_steps and self.successes >= 2)


def train(args):
    folder = Path(args.output or ROOT / "runs" / f"{args.mode}-s{args.seed}")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "best.zip").exists() and not args.resume:
        raise SystemExit(f"Run already exists: {folder}. Choose --output or --resume.")
    torch.set_num_threads(1)
    env = make_vec_env(lambda: make_env(args.mode), n_envs=args.envs, seed=args.seed,
                       monitor_dir=str(folder / "monitor"))
    parameters = dict(policy="MlpPolicy", n_steps=1024, batch_size=64, n_epochs=4,
                      gamma=GAMMA, gae_lambda=0.98, ent_coef=0.01, learning_rate=3e-4,
                      policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
    else:
        model = PPO(env=env, seed=args.seed, device="cpu", verbose=0, **parameters)
    model.set_logger(configure(str(folder), ["csv"]))
    save_json(folder / "config.json", {"mode": args.mode, "seed": args.seed, "env": "LunarLander-v3",
              "n_envs": args.envs, "requested_additional_steps": args.steps, "parameters": parameters,
              "resume_from": args.resume, "validation_seeds": [10000, 10009],
              "final_evaluation_seeds": [20000, 20019]})
    callback = TrainingProgress(folder, args.mode, args.minimum_steps)
    start = time.perf_counter()
    try:
        model.learn(total_timesteps=args.steps, callback=callback, reset_num_timesteps=not bool(args.resume))
        model.save(folder / "final")
        model.save(folder / "latest")
        if not (folder / "best.zip").exists():
            model.save(folder / "best")
        best = PPO.load(folder / "best.zip", device="cpu")
        result = evaluate(best, episodes=20, seed=20000)  # NO shaping wrapper.
        result.update(mode=args.mode, training_seed=args.seed, training_steps=model.num_timesteps,
                      elapsed_seconds=time.perf_counter() - start, evaluated_model=str(folder / "best.zip"),
                      evaluation_reward="original Gymnasium reward; no custom wrapper")
        save_json(folder / "evaluation.json", result)
        save_json(folder / "status.json", {"state": "complete", **{k: v for k, v in result.items() if k != "episode_results"}})
        print("FINISHED " + json.dumps({k: v for k, v in result.items() if k != "episode_results"}), flush=True)
    except KeyboardInterrupt:
        model.save(folder / "interrupted")
        print(f"Saved interrupted policy to {folder / 'interrupted.zip'}", flush=True)
        raise
    except Exception as error:
        save_json(folder / "status.json", {"state": "failed", "mode": args.mode, "error": str(error)})
        raise
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--mode", choices=MODES, default="baseline")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--steps", type=int, default=1_000_000)
    training.add_argument("--minimum-steps", type=int, default=400_000)
    training.add_argument("--envs", type=int, default=16)
    training.add_argument("--output")
    training.add_argument("--resume")
    for command in ("evaluate", "watch", "record"):
        sub = commands.add_parser(command)
        sub.add_argument("--model", help="Saved local PPO zip; omit for random actions")
        sub.add_argument("--episodes", type=int, default=20 if command == "evaluate" else 3)
        sub.add_argument("--seed", type=int, default=30000)
        sub.add_argument("--output", default=None)
        sub.add_argument("--mode", choices=MODES, default="baseline", help="Only use shaping for an explicitly labelled diagnostic")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        train(args)
        return
    model = PPO.load(args.model, device="cpu") if args.model else None
    if args.command == "evaluate":
        result = evaluate(model, args.episodes, args.seed, args.mode)
        if args.output:
            save_json(args.output, result)
        print(json.dumps(result, indent=2))
        return
    env = make_env(args.mode, "human" if args.command == "watch" else "rgb_array")
    if args.command == "record":
        destination = Path(args.output or ROOT / "videos" / (Path(args.model).parent.name if args.model else "random"))
        env = gym.wrappers.RecordVideo(env, str(destination), episode_trigger=lambda _: True,
                                       name_prefix="rocket", disable_logger=True)
    episodes = []
    try:
        for i in range(args.episodes):
            result = rollout(model, env, args.seed + i, print_observation=i == 0)
            episodes.append(result)
            print(json.dumps(result), flush=True)
    finally:
        env.close()
    if args.command == "record":
        save_json(destination / "recording.json", {"model": args.model, "reward_mode": args.mode,
                  "render_fps": 50, **summarize(episodes)})


if __name__ == "__main__":
    main()
