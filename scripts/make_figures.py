"""Make Figs. 3-7 from saved results -> paper/figures/."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from safe_nav.evaluation import plots


def load_training(train_dir: Path) -> pd.DataFrame:
    """All training episodes, with columns agent and seed added."""
    return pd.concat(
        [
            pd.read_csv(path).assign(agent=path.parts[-3], seed=int(path.parts[-2].removeprefix("seed_")))
            for path in sorted(train_dir.glob("*/seed_*/episodes.csv"))
        ],
        ignore_index=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()

    recordings = {
        path.stem.removeprefix("episode_"): dict(np.load(path))
        for path in sorted((args.results_dir / "eval").glob("episode_*.npz"))
    }
    training = load_training(args.results_dir / "train")
    plots.learning_curves(training, args.output_dir / "fig3_learning_curves")
    plots.trajectories(recordings, args.output_dir / "fig4_trajectories")
    plots.time_series(recordings, args.output_dir / "fig5_time_series")
    plots.intervention_rate(training, args.output_dir / "fig7_intervention_rate")
    plots.alpha_sweep(pd.read_csv(args.results_dir / "sweep" / "alpha.csv"), args.output_dir / "fig6_alpha_sweep")
    print(f"Figures written to {args.output_dir}")


if __name__ == "__main__":
    main()
