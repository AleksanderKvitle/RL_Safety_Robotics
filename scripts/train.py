"""Train the agents, one process per run -> <results>/train/<agent>/seed_<s>/."""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safe_nav.config import load_config
from safe_nav.training.train import train_agent


def train_run(agent: str, seed: int, out_dir: Path, timesteps: int) -> str:
    """Runs in a worker process."""
    start = time.perf_counter()
    steps = train_agent(load_config(), agent, seed, out_dir, timesteps).num_timesteps
    elapsed = time.perf_counter() - start
    return f"{agent} seed {seed}: {steps} steps in {elapsed:.0f} s ({steps / elapsed:.0f} steps/s)"


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", choices=list(cfg.agents), default=list(cfg.agents))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(cfg.experiment.seeds))
    parser.add_argument("--timesteps", type=int, default=cfg.ppo.total_timesteps)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() // 2), help="parallel processes")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = [
            pool.submit(train_run, agent, seed, args.results_dir / "train" / agent / f"seed_{seed}", args.timesteps)
            for seed in args.seeds
            for agent in args.agents
        ]
        for run in as_completed(runs):
            print(run.result(), flush=True)


if __name__ == "__main__":
    main()
