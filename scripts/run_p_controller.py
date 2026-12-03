"""Check the CBF filter with a proportional controller, before any learning."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safe_nav.config import load_config
from safe_nav.controllers.p_controller import PController
from safe_nav.envs.nav_env import NavEnv
from safe_nav.evaluation.evaluate import evaluate_policy, p_controller_policy, summarise
from safe_nav.safety.filter_wrapper import CBFFilterWrapper


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=cfg.experiment.eval_episodes)
    args = parser.parse_args()

    policy = p_controller_policy(PController(cfg.robot))
    envs = {"without filter": NavEnv(cfg), "with CBF filter": CBFFilterWrapper(NavEnv(cfg), cfg.cbf)}
    for name, env in envs.items():
        print(f"\nP-controller {name}")
        summary = summarise(evaluate_policy(env, policy, args.episodes, cfg.experiment.eval_seed))
        for metric, value in summary.items():
            print(f"  {metric:20s} {value:.4g}")


if __name__ == "__main__":
    main()
