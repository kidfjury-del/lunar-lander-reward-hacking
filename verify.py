"""Physics and reward accounting checks, independent of learning success."""
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from rewards import GAMMA, MODES, TIME_COST, RewardExperiment, make_env, potential


def main():
    torch.set_num_threads(1)
    for mode in MODES:
        reference = gym.make("LunarLander-v3")
        wrapped = make_env(mode)
        before, _ = wrapped.reset(seed=125)
        original, _ = reference.reset(seed=125)
        np.testing.assert_array_equal(before, original)
        initial_potential = potential(before)
        discounted_shaping = 0.0
        for index in range(1000):
            action = 2 if index % 4 == 0 else 0
            obs, reward, terminated, truncated, info = wrapped.step(action)
            plain, raw, term, trunc, _ = reference.step(action)
            np.testing.assert_array_equal(obs, plain)
            assert (terminated, truncated) == (term, trunc)
            assert np.isfinite(reward)
            assert info.get("raw_reward", reward) == raw
            if mode == "time":
                assert abs(reward - raw + TIME_COST) < 1e-9
            if mode == "fixed":
                discounted_shaping += GAMMA ** index * (reward - raw + TIME_COST)
                final_potential = 0.0 if terminated else potential(obs)
                expected = -initial_potential + GAMMA ** (index + 1) * final_potential
                assert abs(discounted_shaping - expected) < 1e-7
            if terminated or truncated:
                break
        wrapped.close()
        reference.close()
        print(f"PASS {mode}: identical physics, correct rewards and episode boundary")
    # A time-limit boundary is not a terminal state for potential shaping.
    truncated_env = RewardExperiment(gym.make("LunarLander-v3", max_episode_steps=1), "fixed")
    before, _ = truncated_env.reset(seed=42)
    obs, reward, terminated, truncated, info = truncated_env.step(0)
    assert truncated and not terminated
    assert abs(info["shaping_reward"] - (GAMMA * potential(obs) - potential(before) - TIME_COST)) < 1e-7
    truncated_env.close()
    print("PASS truncation: preserves potential for value bootstrapping")
    env = make_env()
    model = PPO("MlpPolicy", env, n_steps=32, batch_size=32, n_epochs=1, seed=42, device="cpu")
    model.learn(64)
    observation, _ = env.reset(seed=101)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "smoke"
        model.save(path)
        loaded = PPO.load(path, device="cpu")
        assert int(model.predict(observation, deterministic=True)[0]) == int(loaded.predict(observation, deterministic=True)[0])
    env.close()
    print("PASS PPO: learning, checkpoint save/load, deterministic inference")


if __name__ == "__main__":
    main()
