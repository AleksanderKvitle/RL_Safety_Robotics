"""Builds the environment and PPO model of each compared agent."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RescaleAction
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from safe_nav.config import Config
from safe_nav.envs.field import Field
from safe_nav.envs.nav_env import NavEnv
from safe_nav.safety.filter_wrapper import CBFFilterWrapper


def make_env(cfg: Config, agent_name: str, field: Field | None = None) -> gym.Env:
    """Environment with actions in [-1, 1]. Agents differ only in filter and collision penalty."""
    agent = cfg.agents[agent_name]
    env = NavEnv(cfg.override("reward", collision_penalty=agent.collision_penalty), field=field)
    if agent.use_cbf:
        env = CBFFilterWrapper(env, cfg.cbf)
    # Outermost, so the filter sees the action in physical units.
    return RescaleAction(env, min_action=np.float32(-1), max_action=np.float32(1))


def make_ppo(cfg: Config, vec_env: VecEnv, seed: int) -> PPO:
    p = cfg.ppo
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=p.n_steps,
        batch_size=p.batch_size,
        n_epochs=p.n_epochs,
        learning_rate=p.learning_rate,
        gamma=p.gamma,
        gae_lambda=p.gae_lambda,
        clip_range=p.clip_range,
        ent_coef=p.ent_coef,
        seed=seed,
        device="cpu",
    )
    # SB3 seeds the environments with seed, seed+1, ..., so runs with neighbouring seeds would share
    # training fields. Spacing by the number of environments makes the runs independent.
    vec_env.seed(seed * vec_env.num_envs)
    return model
