"""Runs policies in the environment and computes the metrics of Table II.

A policy is a callable (env, obs) -> action in the action space of that env.
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from safe_nav.controllers.p_controller import PController
from safe_nav.safety.barrier import barrier_values

Policy = Callable[[gym.Env, np.ndarray], np.ndarray]
COLLISIONS = ("obstacle", "wall")


def ppo_policy(model: PPO) -> Policy:
    return lambda env, obs: model.predict(obs, deterministic=True)[0]


def p_controller_policy(controller: PController) -> Policy:
    """For an env with physical actions (no RescaleAction)."""
    return lambda env, obs: controller.act(env.unwrapped.measured_pose, env.unwrapped.field.goal)


def run_episode(env: gym.Env, policy: Policy, seed: int, record: bool = False) -> dict:
    """Run one episode. Safety metrics use the true pose, also for agents without a filter."""
    obs, _ = env.reset(seed=seed)
    nav = env.unwrapped
    cfg, field = nav.cfg, nav.field

    poses, h, clearances = [], [], []

    def record_state() -> None:
        poses.append(nav.pose.copy())
        h.append(barrier_values(nav.pose, field, cfg.robot, cfg.cbf.margin))
        clearances.append(field.clearance(nav.pose[:2], cfg.robot.radius))

    u_rl, u_proposed, u_applied, filter_times = [], [], [], []
    base_return, infeasible_steps, interventions, done = 0.0, 0, 0, False
    record_state()
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(env, obs))
        done = terminated or truncated
        record_state()
        base_return += info["base_reward"]
        infeasible_steps += int(not info.get("filter_feasible", True))
        interventions += int(info.get("filter_intervened", False))
        u_applied.append(info["u_applied"])
        u_proposed.append(info.get("u_proposed", info["u_applied"]))
        u_rl.append(info.get("u_rl", info["u_applied"]))
        if "filter_time" in info:
            filter_times.append(info["filter_time"])

    result = {
        "outcome": info["outcome"],
        "length": len(u_applied),
        "time": len(u_applied) * cfg.env.dt,
        "base_return": float(base_return),
        "min_h": float(np.min(h)),
        "min_clearance": float(np.min(clearances)),
        "mean_filter_time": float(np.mean(filter_times)) if filter_times else np.nan,
        "infeasible_steps": infeasible_steps,
        "interventions": interventions,
    }
    if record:
        result.update(
            poses=np.array(poses), h=np.array(h), field=field,
            u_rl=np.array(u_rl), u_proposed=np.array(u_proposed), u_applied=np.array(u_applied),
        )
    return result


def evaluate_policy(env: gym.Env, policy: Policy, n_episodes: int, seed: int) -> pd.DataFrame:
    """One row per episode. Episode i uses seed + i, so every agent meets the same fields."""
    return pd.DataFrame([{"episode": i, **run_episode(env, policy, seed + i)} for i in range(n_episodes)])


def summarise(df: pd.DataFrame) -> dict:
    """Aggregate the episodes of evaluate_policy."""
    success = df["outcome"] == "success"
    return {
        "episodes": len(df),
        "success_rate": success.mean(),
        "collision_rate": df["outcome"].isin(COLLISIONS).mean(),
        "obstacle_collisions": int((df["outcome"] == "obstacle").sum()),
        "wall_collisions": int((df["outcome"] == "wall").sum()),
        "timeouts": int((df["outcome"] == "timeout").sum()),
        "mean_time_to_goal": df.loc[success, "time"].mean(),
        "min_h": df["min_h"].min(),
        "min_clearance": df["min_clearance"].min(),
        # Weighted by episode length: the average over steps.
        "mean_filter_time": np.average(df["mean_filter_time"], weights=df["length"]),
        "infeasible_steps": int(df["infeasible_steps"].sum()),
        # Share of all steps in which the filter changed the proposed input.
        "intervention_rate": df["interventions"].sum() / df["length"].sum(),
    }
