"""Trains one agent with one seed and logs every training episode."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from safe_nav.config import Config
from safe_nav.training.agents import make_env, make_ppo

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


def train_agent(
    cfg: Config, agent_name: str, seed: int, out_dir: str | Path, total_timesteps: int | None = None
) -> PPO:
    """Train and write model.zip and episodes.csv to out_dir."""
    torch.set_num_threads(1)  # runs are parallel across processes
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vec_env = DummyVecEnv([lambda: make_env(cfg, agent_name)] * cfg.ppo.n_envs)
    model = make_ppo(cfg, vec_env, seed)
    logger = EpisodeLogger()
    model.learn(total_timesteps=total_timesteps or cfg.ppo.total_timesteps, callback=logger)

    model.save(out_dir / "model.zip")
    pd.DataFrame(logger.rows, columns=EPISODE_COLUMNS).to_csv(out_dir / "episodes.csv", index=False)
    vec_env.close()
    return model
