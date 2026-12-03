# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Open-topic robotics course project by a cybernetics student, written in Norwegian. The deliverable is a 6-page, two-column IEEE-format paper backed by simulations. Keep the focus on control, learning and autonomy, not hardware or product manufacturing.

The workflow in `README.MD` is: research topics, agree on one, then write an outline (disposition) covering text, figures and simulations. The outline exists in `disposition.tex`: **safe RL with control barrier functions (CBF) for a mobile robot**.

Research question: can a CBF-based QP filter guarantee collision-free navigation for a unicycle robot during RL training, and what does it cost in performance and learning speed compared with unfiltered RL and RL with a penalty term?

`disposition.tex` is the source of truth for the paper's scope, page budgets, figures, tables and experiments. Despite the extension it is plain text and does not compile; the paper needs a separate IEEE-format `.tex` file in `paper/` (MiKTeX is installed). The code is done, the paper is not started.

## Commands

Run from the project root. The machine is Windows ARM64, so PyTorch comes from its own index (see `requirements.txt`).

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt

.venv/Scripts/python.exe -m pytest                                # all tests, about 70 s
.venv/Scripts/python.exe -m pytest tests/test_cbf_filter.py -k brute_force

.venv/Scripts/python.exe scripts/run_p_controller.py              # filter check without RL
.venv/Scripts/python.exe scripts/train.py --jobs 6                # 3 agents x 5 seeds, about 3 min
.venv/Scripts/python.exe scripts/evaluate.py --record-seed 0 --record-episode 1   # Table II, data for Figs 4-5
.venv/Scripts/python.exe scripts/sweep_alpha.py                   # data for Fig 6
.venv/Scripts/python.exe scripts/make_figures.py                  # results/ -> paper/figures/
```

Use `--results-dir` for trial runs so they do not overwrite `results/`. Episode 1 is recorded because it is the first one where the seed 0 baseline hits an obstacle; the paper should say that it was selected.

## Architecture

`PPO → RescaleAction → CBFFilterWrapper → NavEnv`, assembled in `safe_nav/training/agents.py`.

- The filter is a Gymnasium wrapper, so all agents share the same PPO code and environment. `baseline` has no wrapper, `penalty` only changes the collision penalty, `cbf` adds the wrapper. Keep it that way: it is what makes the comparison fair.
- PPO learns from its own action `u_RL`; the robot executes `u*`. Both are in the step `info`.
- All parameters live in `configs/default.yaml`, loaded as frozen dataclasses by `safe_nav/config.py`. Use `cfg.override("cbf", alpha=5.0)` for variants.
- Agents are compared on `base_reward`, which excludes the collision penalty.
- Evaluation episode `i` uses seed `eval_seed + i`, so every agent meets the same fields.
- Safety metrics are computed from the true pose, also for agents without a filter. The filter itself uses `measured_pose` and the full obstacle map, not the range sensor.

## Differences from the outline

The paper must use these, not the outline's formulas:

- **Safety radius** is `r_i + r_rob + d + margin`. `h` constrains the look-ahead point `p`, and the robot center can be up to `d` closer to the obstacle. `margin` (5 cm) covers the discretization error, which `tests/test_closed_loop.py` estimates at up to about 4 cm. This is an estimate, not a formal proof.
- **QP cost** is `Δv² + (d·Δω)²` (`cbf.cost: lookahead`). The outline's `‖u − u_RL‖²` (`cbf.cost: input`) is equally safe but brakes instead of turning, so the robot often gets stuck.
- **Walls** count as collisions and have their own linear barriers.
- **Feasibility:** the unicycle is driftless and `v_min = 0`, so `u = 0` is always feasible while `h ≥ 0`. Infeasibility needs `h < 0` (noise or discretization); the filter then stops the robot and reports `feasible=False`.

## Known limitations

- An obstacle exactly head-on can still deadlock the filtered robot. This is safe, but ends in a timeout.
- α = 0.1 never reaches the goal within `max_steps`, because the wall barriers limit the approach speed to `α·h`.
- Position noise (`env.position_noise_std`) is implemented, but the robustness experiment has not been run.
- The collision penalty of 50 has not been tuned, so the penalty agent's results depend on that choice.
