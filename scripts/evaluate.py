"""Evaluate every trained model in the same random fields.

Writes to <results>/eval/:
  episodes.csv          one row per episode
  episodes_no_filter.csv  the agents trained with a filter, tested without it: what they learned themselves
  summary.csv           Table II: all episodes of an agent, with the standard deviation over training seeds
  episode_<agent>.npz   one recorded episode per agent in the same field, for Figs. 4-5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from safe_nav.config import Config, load_config
from safe_nav.evaluation.evaluate import COLLISIONS, evaluate_policy, ppo_policy, run_episode, summarise
from safe_nav.training.agents import load_run, make_env


def summary_table(episodes: pd.DataFrame, no_filter: pd.DataFrame, train_dir: Path) -> pd.DataFrame:
    """One row per agent."""
    rows = []
    for agent, df in episodes.groupby("agent", sort=False):
        per_seed = pd.DataFrame([summarise(run) for _, run in df.groupby("train_seed")])
        stds = per_seed[["success_rate", "collision_rate", "mean_time_to_goal"]].std().add_suffix("_std")
        train_collisions = pd.Series([
            pd.read_csv(train_dir / agent / f"seed_{seed}" / "episodes.csv")["outcome"].isin(COLLISIONS).sum()
            for seed in df["train_seed"].unique()
        ])
        alone = no_filter[no_filter["agent"] == agent]
        alone = summarise(alone) if len(alone) else {}
        rows.append({
            "agent": agent,
            **summarise(df),
            **stds,
            "train_collisions_mean": train_collisions.mean(),
            "train_collisions_std": train_collisions.std(),
            "no_filter_success_rate": alone.get("success_rate", np.nan),
            "no_filter_collision_rate": alone.get("collision_rate", np.nan),
        })
    return pd.DataFrame(rows)


def save_recording(result: dict, cfg: Config, path: Path) -> None:
    field = result["field"]
    arrays = {key: result[key] for key in ("poses", "h", "u_rl", "u_proposed", "u_applied", "outcome")}
    np.savez(
        path, **arrays, dt=cfg.env.dt, u_min=[cfg.robot.v_min, -cfg.robot.omega_max],
        u_max=[cfg.robot.v_max, cfg.robot.omega_max], size=field.size, start=field.start, goal=field.goal,
        centers=field.centers, radii=field.radii,
    )


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=cfg.experiment.eval_episodes)
    parser.add_argument("--record-seed", type=int, default=cfg.experiment.seeds[0], help="training seed to record")
    parser.add_argument("--record-episode", type=int, default=0, help="evaluation episode to record")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    torch.set_num_threads(1)  # faster for such small networks
    train_dir, out_dir = args.results_dir / "train", args.results_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables, no_filter_tables = [], []
    for agent in cfg.agents:
        for model_path in sorted((train_dir / agent).glob("seed_*/model.zip")):
            seed = int(model_path.parent.name.removeprefix("seed_"))
            model, guide = load_run(cfg, agent, model_path.parent)
            policy = ppo_policy(model)
            env = make_env(cfg, agent, guide=guide)
            runs = [("", env, tables)]
            if cfg.agents[agent].use_cbf:
                runs.append((" without filter", make_env(cfg, agent, guide=guide, remove_filter=True), no_filter_tables))
            for label, test_env, target in runs:
                df = evaluate_policy(test_env, policy, args.episodes, cfg.experiment.eval_seed)
                df.insert(0, "agent", agent)
                df.insert(1, "train_seed", seed)
                target.append(df)
                print(f"{agent} seed {seed}{label}: {df['outcome'].value_counts().to_dict()}", flush=True)
            if seed == args.record_seed:
                recording = run_episode(env, policy, cfg.experiment.eval_seed + args.record_episode, record=True)
                save_recording(recording, cfg, out_dir / f"episode_{agent}.npz")
    if not tables:
        sys.exit(f"No trained models in {train_dir}. Run scripts/train.py first.")

    episodes = pd.concat(tables, ignore_index=True)
    episodes.to_csv(out_dir / "episodes.csv", index=False)
    no_filter = pd.concat(no_filter_tables, ignore_index=True) if no_filter_tables else pd.DataFrame(columns=["agent"])
    no_filter.to_csv(out_dir / "episodes_no_filter.csv", index=False)
    summary = summary_table(episodes, no_filter, train_dir)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.set_index("agent").T.to_string(float_format="{:.4g}".format))


if __name__ == "__main__":
    main()
