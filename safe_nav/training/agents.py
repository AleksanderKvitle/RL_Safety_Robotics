"""Builds the environment and PPO model of each compared agent."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RescaleAction
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from safe_nav.config import Config
from safe_nav.envs.field import Field
from safe_nav.envs.nav_env import NavEnv
from safe_nav.safety.filter_wrapper import CBFFilterWrapper
from safe_nav.safety.guide import GuideNetwork, GuideWrapper


def make_guide(cfg: Config, agent_name: str, seed: int = 0) -> GuideNetwork | None:
    """The untrained u_bar network of a guided agent, None for the others."""
    if not cfg.agents[agent_name].guided:
        return None
    return GuideNetwork(cfg.robot, cfg.guide, obs_dim=NavEnv(cfg).observation_space.shape[0], seed=seed)


def make_env(
    cfg: Config,
    agent_name: str,
    field: Field | None = None,
    guide: GuideNetwork | None = None,
    remove_filter: bool = False,
) -> gym.Env:
    """Environment where the actions [-1, 1] span the input limits. Agents differ only in filter, guide and collision penalty.

    A guided agent needs its `guide`. remove_filter=True shows what the agent has learned by itself.
    """
    agent = cfg.agents[agent_name]
    env = NavEnv(cfg.override("reward", collision_penalty=agent.collision_penalty), field=field)
    if agent.guided != (guide is not None):
        raise ValueError(f"agent {agent_name!r}: guided={agent.guided}, but guide={guide}")
    if agent.use_cbf and not remove_filter:
        env = CBFFilterWrapper(env, cfg.cbf)
    if guide is not None:
        env = GuideWrapper(env, guide)
    # Outermost, so the guide and the filter see the action in physical units.
    # The guide widens the range of u_RL, but one unit of action is the same input for every agent.
    limit = np.float32(1 if guide is None else cfg.guide.action_range)
    return RescaleAction(env, min_action=-limit, max_action=limit)


def load_run(cfg: Config, agent_name: str, run_dir: str | Path) -> tuple[PPO, GuideNetwork | None]:
    """The trained model and guide that train_agent wrote to run_dir."""
    guide = make_guide(cfg, agent_name)
    if guide is not None:
        guide.load(Path(run_dir) / "guide.pt")
    return PPO.load(Path(run_dir) / "model.zip", device="cpu"), guide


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
