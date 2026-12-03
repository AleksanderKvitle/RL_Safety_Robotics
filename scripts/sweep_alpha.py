"""Evaluate the trained CBF agents with different alpha, without retraining -> <results>/sweep/alpha.csv."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from stable_baselines3 import PPO

from safe_nav.config import load_config
from safe_nav.evaluation.evaluate import evaluate_policy, ppo_policy, summarise
from safe_nav.training.agents import make_env


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=cfg.experiment.eval_episodes)
    parser.add_argument("--alphas", nargs="+", type=float, default=list(cfg.experiment.alphas))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    torch.set_num_threads(1)  # faster for such small networks
    model_paths = sorted((args.results_dir / "train" / "cbf").glob("seed_*/model.zip"))
    if not model_paths:
        sys.exit("No trained cbf models. Run scripts/train.py first.")

    rows = []
    for model_path in model_paths:
        seed = int(model_path.parent.name.removeprefix("seed_"))
        policy = ppo_policy(PPO.load(model_path, device="cpu"))
        for alpha in args.alphas:
            env = make_env(cfg.override("cbf", alpha=alpha), "cbf")
            summary = summarise(evaluate_policy(env, policy, args.episodes, cfg.experiment.eval_seed))
            rows.append({"alpha": alpha, "train_seed": seed, **summary})
            print(f"seed {seed}, alpha {alpha:g}: success {summary['success_rate']:.2f}, "
                  f"collisions {summary['collision_rate']:.2f}", flush=True)

    out_dir = args.results_dir / "sweep"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "alpha.csv", index=False)


if __name__ == "__main__":
    main()
