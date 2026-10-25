"""Reward-shaping experiments for LunarLander, with all constants made explicit."""
import math

import gymnasium as gym

MODES = ("baseline", "time", "hover", "fixed")
GAMMA = 0.999
TIME_COST = 0.05


def upright_and_slow(obs):
    # Thresholds for "upright and slow". These use the game's
    # normalized velocities (not metres/second), and tilt in radians.
    return abs(float(obs[4])) < 0.2 and math.hypot(obs[2], obs[3]) < 0.4


def potential(obs):
    return (-10.0 * math.hypot(obs[0], obs[1])
            - 20.0 * math.hypot(obs[2], obs[3])
            - 20.0 * abs(float(obs[4])))


class RewardExperiment(gym.Wrapper):
    """Add shaping while retaining the untouched reward in info for auditing."""

    def __init__(self, env, mode="baseline"):
        super().__init__(env)
        if mode not in MODES:
            raise ValueError(f"Unknown reward mode: {mode}")
        self.mode = mode
        self.previous_potential = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_potential = potential(obs)
        return obs, info

    def step(self, action):
        obs, raw, terminated, truncated, info = self.env.step(action)
        extra = 0.0
        if self.mode == "time":
            extra = -TIME_COST
        elif self.mode == "hover":
            # Deliberately flawed: collecting this repeatedly can beat landing.
            extra = float(upright_and_slow(obs))
        elif self.mode == "fixed":
            # Discount-correct potential difference: no perpetual hover bonus.
            # True terminal states have zero potential. Time-limit truncations
            # retain their potential, matching PPO's value bootstrapping.
            next_potential = 0.0 if terminated else potential(obs)
            extra = GAMMA * next_potential - self.previous_potential - TIME_COST
        self.previous_potential = potential(obs)
        info = dict(info, raw_reward=float(raw), shaping_reward=float(extra))
        return obs, float(raw + extra), terminated, truncated, info


def make_env(mode="baseline", render_mode=None):
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    return env if mode == "baseline" else RewardExperiment(env, mode)
