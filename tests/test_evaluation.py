import numpy as np
import pandas as pd
import pytest

from safe_nav.controllers.p_controller import PController
from safe_nav.envs.nav_env import NavEnv
from safe_nav.evaluation import plots
from safe_nav.evaluation.evaluate import evaluate_policy, p_controller_policy, run_episode, summarise
from safe_nav.safety.barrier import barrier_values
from safe_nav.training.agents import make_env, make_guide


def full_speed(env, obs):
    return np.array([1.0, 0.0], np.float32)


def test_same_seed_gives_same_evaluation(cfg):
    frames = [evaluate_policy(make_env(cfg, "cbf"), full_speed, 2, seed=5) for _ in range(2)]
    # The solve time is wall-clock time and cannot be reproducible.
    pd.testing.assert_frame_equal(*(f.drop(columns="mean_filter_time") for f in frames))


def test_all_agents_see_the_same_fields(cfg):
    cfg = cfg.override("env", max_steps=100)
    for seed in (10, 11, 12):
        results = []
        for agent in cfg.agents:
            env = make_env(cfg, agent, guide=make_guide(cfg, agent))
            # An earlier episode, whose length depends on the agent, must not affect the next field.
            run_episode(env, full_speed, seed=0)
            results.append(run_episode(env, full_speed, seed=seed, record=True))
        for other in results[1:]:
            np.testing.assert_array_equal(other["field"].centers, results[0]["field"].centers)
            np.testing.assert_array_equal(other["field"].radii, results[0]["field"].radii)
            np.testing.assert_array_equal(other["poses"][0], results[0]["poses"][0])


def test_evaluate_policy_seeds_episodes_consecutively(cfg):
    env = make_env(cfg, "baseline")
    df = evaluate_policy(env, full_speed, 3, seed=20)
    assert df["min_h"].nunique() == 3
    for i, row in df.iterrows():
        single = run_episode(env, full_speed, seed=20 + i)
        assert (row["outcome"], row["length"], row["min_h"]) == (single["outcome"], single["length"], single["min_h"])


def test_recorded_episode_is_consistent(cfg, make_field):
    field = make_field([(4.0, 4.0, 1.0)])
    result = run_episode(make_env(cfg, "baseline", field=field), full_speed, seed=0, record=True)
    n = result["length"]
    assert result["poses"].shape == (n + 1, 3)
    assert result["h"].shape == (n + 1, 1 + 4)
    assert result["u_rl"].shape == result["u_applied"].shape == (n, 2)
    assert result["time"] == pytest.approx(n * cfg.env.dt)
    assert np.isnan(result["mean_filter_time"])
    for pose, h in zip(result["poses"], result["h"]):
        np.testing.assert_allclose(h, barrier_values(pose, field, cfg.robot, cfg.cbf.margin))
    assert result["min_h"] == result["h"].min()


def test_collision_gives_negative_h_and_clearance_without_filter(cfg, make_field):
    """The P-controller drives straight into an obstacle on the diagonal."""
    policy = p_controller_policy(PController(cfg.robot))
    result = run_episode(NavEnv(cfg, field=make_field([(5.0, 5.0, 1.0)])), policy, seed=0)
    assert result["outcome"] == "obstacle"
    assert result["min_h"] < 0 and result["min_clearance"] < 0


def test_p_controller_reaches_goal_in_empty_field(cfg, make_field):
    policy = p_controller_policy(PController(cfg.robot))
    result = run_episode(NavEnv(cfg, field=make_field()), policy, seed=0)
    assert result["outcome"] == "success"
    distance = np.hypot(*np.subtract(cfg.field.goal, cfg.field.start)) - cfg.env.goal_tolerance
    assert result["time"] >= distance / cfg.robot.v_max


def test_summarise():
    df = pd.DataFrame({
        "outcome": ["success", "success", "obstacle", "wall", "timeout"],
        "length": [100, 200, 10, 10, 80],
        "time": [5.0, 10.0, 0.5, 0.5, 4.0],
        "min_h": [0.5, 0.2, -0.3, -0.1, 0.0],
        "min_clearance": [0.4, 0.3, -0.02, -0.01, 0.1],
        "mean_filter_time": [1e-3, 2e-3, 1e-3, 1e-3, 1e-3],
        "infeasible_steps": [0, 1, 2, 0, 0],
        "interventions": [10, 30, 0, 0, 60],
    })
    assert summarise(df) == pytest.approx({
        "episodes": 5,
        "success_rate": 0.4,
        "collision_rate": 0.4,
        "obstacle_collisions": 1,
        "wall_collisions": 1,
        "timeouts": 1,
        "mean_time_to_goal": 7.5,
        "min_h": -0.3,
        "min_clearance": -0.02,
        "mean_filter_time": 1.5e-3,  # 200 of the 400 steps took 2 ms
        "infeasible_steps": 3,
        "intervention_rate": 0.25,  # 100 of the 400 steps
    })


def test_summarise_without_filter_or_success():
    df = pd.DataFrame({
        "outcome": ["wall"], "length": [5], "time": [0.25], "min_h": [-0.1], "min_clearance": [-0.1],
        "mean_filter_time": [np.nan], "infeasible_steps": [0], "interventions": [0],
    })
    s = summarise(df)
    assert np.isnan(s["mean_time_to_goal"]) and np.isnan(s["mean_filter_time"])


@pytest.fixture
def recordings():
    t = np.linspace(0, 1, 50)
    episode = {
        "poses": np.column_stack([1 + 8 * t, 1 + 8 * t, np.full(50, np.pi / 4)]),
        "h": np.column_stack([1 - t, 2 - t]),
        "u_rl": np.ones((49, 2)),
        "u_proposed": np.ones((49, 2)),
        "u_min": np.array([0.0, -2.0]),
        "u_max": np.array([1.0, 2.0]),
        "u_applied": np.zeros((49, 2)),
        "outcome": "success",
        "dt": 0.05,
        "size": 10.0,
        "start": np.array([1.0, 1.0]),
        "goal": np.array([9.0, 9.0]),
        "centers": np.array([[4.0, 6.0]]),
        "radii": np.array([1.0]),
    }
    return {"baseline": {**episode, "outcome": "obstacle"}, "penalty": episode, "cbf": episode, "guided": episode}


def assert_figure(path):
    for suffix in (".pdf", ".png"):
        assert path.with_suffix(suffix).stat().st_size > 1000


@pytest.mark.parametrize("plot", [plots.learning_curves, plots.intervention_rate])
def test_training_figures(tmp_path, plot):
    episodes = pd.DataFrame([
        {"agent": agent, "seed": seed, "step": 50 * i + seed + 1, "base_return": float(i), "outcome": outcome,
         "interventions": i, "length": 50}
        for agent in plots.LABELS
        for seed in (0, 1)
        for i, outcome in enumerate(["wall", "obstacle", "timeout", "success"] * 5)
    ])
    plot(episodes, tmp_path / "fig")
    assert_figure(tmp_path / "fig")


@pytest.mark.parametrize("plot", [plots.trajectories, plots.time_series])
def test_recorded_episode_figures(tmp_path, recordings, plot):
    plot(recordings, tmp_path / "fig")
    assert_figure(tmp_path / "fig")


def test_trajectories_rejects_recordings_from_different_fields(tmp_path, recordings):
    recordings["cbf"] = {**recordings["cbf"], "centers": np.array([[6.0, 4.0]])}
    with pytest.raises(ValueError, match="different fields"):
        plots.trajectories(recordings, tmp_path / "fig")


def test_alpha_sweep(tmp_path):
    sweep = pd.DataFrame([
        {"alpha": a, "train_seed": s, "success_rate": 0.8, "collision_rate": 0.0, "mean_time_to_goal": 15 - a + s}
        for a in (0.1, 1.0, 5.0)
        for s in (0, 1)
    ])
    plots.alpha_sweep(sweep, tmp_path / "fig")
    assert_figure(tmp_path / "fig")
