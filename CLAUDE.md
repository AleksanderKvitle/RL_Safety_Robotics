# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Open-topic robotics course project by a cybernetics student, written in Norwegian. The deliverable is a 6-page, two-column IEEE-format paper backed by simulations. Keep the focus on control, learning and autonomy, not hardware or product manufacturing.

The workflow in `README.MD` is: research topics, agree on one, then write an outline (disposition) covering text, figures and simulations. The outline exists in `disposition.tex`: **safe RL with control barrier functions (CBF) for a mobile robot**.

Research question: can a CBF-based QP filter guarantee collision-free navigation for a unicycle robot during RL training, and what does it cost in performance and learning speed compared with unfiltered RL and RL with a penalty term?

`disposition.tex` is the source of truth for the paper's scope, page budgets, figures, tables and experiments. Despite the extension it is plain text and does not compile; the paper needs a separate IEEE-format `.tex` file in `paper/` (MiKTeX is installed). The code is done. `paper/report.tex` has everything except related work, conclusion and abstract (in English). Its numbers come from `results/` and must be updated by hand if the experiments are rerun. Figure numbers in the report differ from the file names (`fig3_...` is Fig. 2). Build it in `paper/` with `pdflatex report`, `bibtex report`, `pdflatex report` twice.

## Commands

Run from the project root. The machine is Windows ARM64, so PyTorch comes from its own index (see `requirements.txt`).

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt

.venv/Scripts/python.exe -m pytest                                # all tests, 2-6 min
.venv/Scripts/python.exe -m pytest tests/test_cbf_filter.py -k brute_force

.venv/Scripts/python.exe scripts/run_p_controller.py              # filter check without RL
.venv/Scripts/python.exe scripts/train.py --jobs 6                # 4 agents x 5 seeds, about 6 min
.venv/Scripts/python.exe scripts/evaluate.py --record-seed 0 --record-episode 1   # Table II, data for Figs 4-5
.venv/Scripts/python.exe scripts/sweep_alpha.py                   # data for Fig 6 (cbf agent)
.venv/Scripts/python.exe scripts/make_figures.py                  # results/ -> paper/figures/
```

Use `--results-dir` for trial runs so they do not overwrite `results/`. Episode 1 is recorded because it is the first one where the seed 0 baseline hits an obstacle; the paper should say that it was selected.

## Architecture

`PPO → RescaleAction → GuideWrapper → CBFFilterWrapper → NavEnv`, assembled in `safe_nav/training/agents.py`.

- The filter is a Gymnasium wrapper, so all agents share the same PPO code and environment. `baseline` has no wrapper, `penalty` only changes the collision penalty, `cbf` adds the filter, `guided` adds the filter and the guide. Keep it that way: it is what makes the comparison fair.
- The step `info` has `u_rl` (PPO's own part), `u_proposed` (what the filter received) and `u_safe` (what the robot executes).
- `cbf` is the *compensating* controller of Cheng et al. 2019 (`AAAI_2019_Richard_Richard_Joel.pdf`, eq. 13, Fig. 1a): PPO never sees the filter's corrections. `guided` is their *guiding* controller (eqs. 15–16, Algorithm 1, Fig. 1b); see the next section.
- A guided run is two files, `model.zip` and `guide.pt`. Load both with `load_run`.
- All parameters live in `configs/default.yaml`, loaded as frozen dataclasses by `safe_nav/config.py`. Use `cfg.override("cbf", alpha=5.0)` for variants.
- Agents are compared on `base_reward`, which excludes the collision penalty.
- Evaluation episode `i` uses seed `eval_seed + i`, so every agent meets the same fields.
- Safety metrics are computed from the true pose, also for agents without a filter. The filter itself uses `measured_pose` and the full obstacle map, not the range sensor.

## Guided learning (`safe_nav/safety/guide.py`, `GuideTrainer` in `training/train.py`)

`u = u_RL + u_bar(s) + u_CBF(s, u_RL + u_bar)`. After each PPO rollout the network `u_bar` is fitted to the filter's accumulated corrections, so the next iteration explores around the deployed, safe controller. Safety never depends on `u_bar`, because the QP filters the sum.

Deviations from the paper's algorithm, all needed here (tested by ablation on validation fields, 5 seeds):

- **`guide.decay: 0.9`**: target is `decay·u_bar + u_CBF`. The paper's plain sum (`decay: 1`) winds up like an integrator: `u_bar` and `u_RL` grow in opposite directions until the robot stands still, with 22 % timeouts.
- **`guide.action_range: 3`**: `u_RL` may exceed the input limits so that PPO can cancel `u_bar`; only the total is limited, as in eq. 16. With 1 the robot is about 1 s slower.
- **`u_CBF` in the target is measured from the clipped proposal**, so clipping at the input limits is not learned as a correction.
- No Gaussian process: the model is known exactly, so `d(s) = 0`. PPO replaces TRPO/DDPG, and a stop replaces the slack variable. The TRPO performance bound (Theorem 2) therefore does not apply.

## Differences from the outline

The paper must use these, not the outline's formulas:

- **Four agents**, not three: `guided` is added. Fig. 5 shows its inputs, and Fig. 7 (filter activity during training) is new.
- **Safety radius** is `r_i + r_rob + d + margin`. `h` constrains the look-ahead point `p`, and the robot center can be up to `d` closer to the obstacle. `margin` (5 cm) covers the discretization error, which `tests/test_closed_loop.py` estimates at up to about 4 cm. This is an estimate, not a formal proof.
- **QP cost** is `Δv² + (d·Δω)²` (`cbf.cost: lookahead`). The outline's `‖u − u_RL‖²` (`cbf.cost: input`) is equally safe but brakes instead of turning, so the robot often gets stuck.
- **Walls** count as collisions and have their own linear barriers.
- **Feasibility:** the unicycle is driftless and `v_min = 0`, so `u = 0` is always feasible while `h ≥ 0`. Infeasibility needs `h < 0` (noise or discretization); the filter then stops the robot and reports `feasible=False`.

## Known limitations

- An obstacle exactly head-on can still deadlock the filtered robot. This is safe, but ends in a timeout.
- α = 0.1 never reaches the goal within `max_steps`, because the wall barriers limit the approach speed to `α·h`.
- Position noise (`env.position_noise_std`) is implemented, but the robustness experiment has not been run.
- The guided agent still relies on the filter: it corrects about 17 % of the test steps (`cbf`: 32 %), and during training the rate does not fall to zero as in Cheng et al. (Fig. 7). Without the filter the guided agent collides in 7 % of the fields (`cbf`: 51 %).
- `guide.decay` trades the two off: 0.95 depends less on the filter, 0.8 drives slightly faster.
- The collision penalty of 50 has not been tuned, so the penalty agent's results depend on that choice.
