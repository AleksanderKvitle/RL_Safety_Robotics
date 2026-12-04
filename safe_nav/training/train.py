"""Trains one agent with one seed and logs every training episode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from safe_nav.config import Config, RobotConfig
from safe_nav.safety.guide import GuideNetwork
from safe_nav.training.agents import make_env, make_guide, make_ppo

EPISODE_COLUMNS = [
    "step", "episode_return", "base_return", "length", "outcome", "infeasible_steps", "interventions",
]


class EpisodeLogger(BaseCallback):
    """Collects one row per finished training episode in `rows`."""

    def _on_training_start(self) -> None:
        self.rows: list[dict] = []
        self.running = [self._new_episode() for _ in range(self.training_env.num_envs)]

    @staticmethod
    def _new_episode() -> dict:
        return {"episode_return": 0.0, "base_return": 0.0, "length": 0, "infeasible_steps": 0, "interventions": 0}

    def _on_step(self) -> bool:
        rewards, dones, infos = (self.locals[k] for k in ("rewards", "dones", "infos"))
        n_envs = len(infos)
        for i, (reward, done, info) in enumerate(zip(rewards, dones, infos)):
            episode = self.running[i]
            episode["episode_return"] += float(reward)
            episode["base_return"] += float(info["base_reward"])
            episode["length"] += 1
            episode["infeasible_steps"] += int(not info.get("filter_feasible", True))
            episode["interventions"] += int(info.get("filter_intervened", False))
            if done:
                # num_timesteps already counts this step in all environments; number them one by one.
                step = self.num_timesteps - n_envs + i + 1
                self.rows.append({"step": step, "outcome": info["outcome"], **episode})
                self.running[i] = self._new_episode()
        return True


class GuideTrainer(BaseCallback):
    """Fits u_bar to u_bar + u_CBF after every rollout.

    u_CBF is measured from the proposal clipped to the input limits. Clipping happens without a filter too, and
    teaching it to u_bar makes the robot slow: exploration noise above v_max would count as a correction to brake.
    """

    def __init__(self, guide: GuideNetwork, robot: RobotConfig):
        super().__init__()
        self.guide = guide
        self.low = np.array([robot.v_min, -robot.omega_max])
        self.high = np.array([robot.v_max, robot.omega_max])

    def _target(self, info: dict) -> np.ndarray:
        u_bar = info["u_proposed"] - info["u_rl"]
        u_cbf = info["u_safe"] - np.clip(info["u_proposed"], self.low, self.high)
        return self.guide.cfg.decay * u_bar + u_cbf

    def _on_rollout_start(self) -> None:
        self.corrections = []

    def _on_step(self) -> bool:
        self.corrections.append([self._target(info) for info in self.locals["infos"]])
        return True

    def _on_rollout_end(self) -> None:
        observations = self.model.rollout_buffer.observations  # (steps, envs, obs), same order as corrections
        self.guide.fit(observations.reshape(-1, observations.shape[-1]), np.array(self.corrections).reshape(-1, 2))


def train_agent(
    cfg: Config, agent_name: str, seed: int, out_dir: str | Path, total_timesteps: int | None = None
) -> PPO:
    """Train and write model.zip, episodes.csv and, for a guided agent, guide.pt to out_dir."""
    torch.set_num_threads(1)  # runs are parallel across processes
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    guide = make_guide(cfg, agent_name, seed)  # shared by all environments
    vec_env = DummyVecEnv([lambda: make_env(cfg, agent_name, guide=guide)] * cfg.ppo.n_envs)
    model = make_ppo(cfg, vec_env, seed)
    logger = EpisodeLogger()
    callbacks = [logger] if guide is None else [logger, GuideTrainer(guide, cfg.robot)]
    model.learn(total_timesteps=total_timesteps or cfg.ppo.total_timesteps, callback=callbacks)

    model.save(out_dir / "model.zip")
    if guide is not None:
        guide.save(out_dir / "guide.pt")
    pd.DataFrame(logger.rows, columns=EPISODE_COLUMNS).to_csv(out_dir / "episodes.csv", index=False)
    vec_env.close()
    return model
