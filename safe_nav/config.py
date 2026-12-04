"""Typed access to the parameters in configs/*.yaml."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@dataclass(frozen=True)
class RobotConfig:
    radius: float
    lookahead: float
    v_min: float
    v_max: float
    omega_max: float


@dataclass(frozen=True)
class FieldConfig:
    size: float
    start: tuple[float, float]
    goal: tuple[float, float]
    start_heading: float
    heading_jitter: float
    n_obstacles: tuple[int, int]
    obstacle_radius: tuple[float, float]
    start_goal_clearance: float
    obstacle_gap: float


@dataclass(frozen=True)
class SensorConfig:
    n_nearest: int
    max_range: float
    noise_std: float


@dataclass(frozen=True)
class EnvConfig:
    dt: float
    max_steps: int
    goal_tolerance: float
    position_noise_std: float


@dataclass(frozen=True)
class RewardConfig:
    progress: float
    goal_bonus: float
    time_penalty: float
    collision_penalty: float


@dataclass(frozen=True)
class CBFConfig:
    alpha: float
    margin: float
    cost: str


@dataclass(frozen=True)
class GuideConfig:
    decay: float
    action_range: float
    hidden: int
    learning_rate: float
    n_epochs: int
    batch_size: int


@dataclass(frozen=True)
class PPOConfig:
    total_timesteps: int
    n_envs: int
    n_steps: int
    batch_size: int
    n_epochs: int
    learning_rate: float
    gamma: float
    gae_lambda: float
    clip_range: float
    ent_coef: float


@dataclass(frozen=True)
class AgentConfig:
    use_cbf: bool
    guided: bool
    collision_penalty: float


@dataclass(frozen=True)
class ExperimentConfig:
    seeds: tuple[int, ...]
    eval_episodes: int
    eval_seed: int
    alphas: tuple[float, ...]


@dataclass(frozen=True)
class Config:
    robot: RobotConfig
    field: FieldConfig
    sensor: SensorConfig
    env: EnvConfig
    reward: RewardConfig
    cbf: CBFConfig
    guide: GuideConfig
    ppo: PPOConfig
    agents: dict[str, AgentConfig]
    experiment: ExperimentConfig

    def override(self, section: str, **changes) -> Config:
        """Copy with fields of one section replaced: cfg.override("cbf", alpha=5.0)."""
        return replace(self, **{section: replace(getattr(self, section), **changes)})


def _build(cls, values: dict):
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sections = {
        "robot": RobotConfig,
        "field": FieldConfig,
        "sensor": SensorConfig,
        "env": EnvConfig,
        "reward": RewardConfig,
        "cbf": CBFConfig,
        "guide": GuideConfig,
        "ppo": PPOConfig,
        "experiment": ExperimentConfig,
    }
    built = {name: _build(cls, raw[name]) for name, cls in sections.items()}
    built["agents"] = {k: _build(AgentConfig, v) for k, v in raw["agents"].items()}
    return Config(**built)
