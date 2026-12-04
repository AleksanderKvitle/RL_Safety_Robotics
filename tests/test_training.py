import numpy as np
import pandas as pd
import pytest

from safe_nav.safety.filter_wrapper import CBFFilterWrapper
from safe_nav.training.agents import load_run, make_env, make_guide
from safe_nav.training.train import EPISODE_COLUMNS, train_agent


def has_filter(env):
    while env is not env.unwrapped:
        if isinstance(env, CBFFilterWrapper):
            return True
        env = env.env
    return False


def test_agents_differ_only_in_filter_guide_and_penalty(cfg):
    envs = {name: make_env(cfg, name, guide=make_guide(cfg, name)) for name in cfg.agents}
    assert {n: has_filter(e) for n, e in envs.items()} == {
        "baseline": False, "penalty": False, "cbf": True, "guided": True,
    }
    for name, env in envs.items():
        nav = env.unwrapped
        assert nav.cfg.reward.collision_penalty == cfg.agents[name].collision_penalty
        # With the penalty put back, the whole configuration equals the shared one.
        assert nav.cfg.override("reward", collision_penalty=cfg.reward.collision_penalty) == cfg
        assert env.observation_space == envs["baseline"].observation_space
        limit = cfg.guide.action_range if name == "guided" else 1
        np.testing.assert_array_equal(env.action_space.low, [-limit, -limit])
        np.testing.assert_array_equal(env.action_space.high, [limit, limit])


@pytest.mark.parametrize("name", ["baseline", "penalty", "cbf", "guided"])
def test_normalised_actions_map_to_physical_limits(cfg, make_field, name):
    r = cfg.robot
    cases = [
        ([-1, -1], [r.v_min, -r.omega_max]),
        ([1, 1], [r.v_max, r.omega_max]),
        ([0, 0], [(r.v_min + r.v_max) / 2, 0]),
    ]
    # Start in the middle of an empty field, so the filter has nothing to correct.
    env = make_env(cfg, name, field=make_field(start=(5.0, 5.0)), guide=make_guide(cfg, name))
    for action, expected in cases:
        env.reset(seed=0)
        info = env.step(np.array(action, np.float32))[-1]
        np.testing.assert_allclose(info["u_applied"], expected, atol=1e-6)


def test_filtered_env_applies_safe_action_and_reports_the_rl_action(cfg, make_field):
    """The policy drives at full speed towards an obstacle straight ahead."""
    env = make_env(cfg, "cbf", field=make_field([(3.0, 3.0, 0.8)]))
    env.reset(seed=0, options={"heading": np.pi / 4})
    intervened = False
    for _ in range(100):
        _, _, terminated, _, info = env.step(np.array([1.0, 0.0], np.float32))
        assert not terminated
        np.testing.assert_allclose(info["u_rl"], [cfg.robot.v_max, 0.0], atol=1e-6)
        np.testing.assert_allclose(info["u_applied"], info["u_safe"], atol=1e-6)
        if info["filter_intervened"]:
            intervened = True
            assert not np.array_equal(info["u_applied"], info["u_rl"])
    assert intervened


@pytest.mark.parametrize("name", ["penalty", "cbf", "guided"])
def test_short_training_writes_model_and_episode_log(cfg, tmp_path, name):
    cfg = cfg.override("ppo", n_steps=128, batch_size=64, n_epochs=2).override("env", max_steps=100)
    model = train_agent(cfg, name, seed=0, out_dir=tmp_path / "run", total_timesteps=2000)

    loaded, guide = load_run(cfg, name, tmp_path / "run")
    obs, _ = make_env(cfg, name, guide=guide).reset(seed=0)
    np.testing.assert_array_equal(loaded.predict(obs, deterministic=True)[0], model.predict(obs, deterministic=True)[0])

    log = pd.read_csv(tmp_path / "run" / "episodes.csv")
    assert list(log.columns) == EPISODE_COLUMNS
    assert log["step"].is_monotonic_increasing and log["step"].is_unique
    assert log["step"].iloc[-1] <= model.num_timesteps
    assert log["outcome"].isin(["success", "obstacle", "wall", "timeout"]).all()
    assert log["length"].between(1, 100).all()
    assert (log.loc[log["outcome"] == "timeout", "length"] == 100).all()
    # All steps are logged, except those of the episodes still running at the end.
    assert 0 <= model.num_timesteps - log["length"].sum() < 100 * cfg.ppo.n_envs
    # The two returns differ by exactly the penalty, and only in collisions.
    collided = log["outcome"].isin(["obstacle", "wall"])
    penalty = cfg.agents[name].collision_penalty * collided
    np.testing.assert_allclose(log["base_return"] - log["episode_return"], penalty, atol=1e-3)
    if name == "penalty":
        assert collided.any()
        assert (log[["infeasible_steps", "interventions"]] == 0).all(axis=None)


@pytest.mark.parametrize("name", ["baseline", "guided"])
def test_training_is_reproducible(cfg, tmp_path, name):
    cfg = cfg.override("ppo", n_steps=64, batch_size=64, n_epochs=1).override("env", max_steps=100)
    logs = []
    for run in ("a", "b"):
        train_agent(cfg, name, seed=3, out_dir=tmp_path / run, total_timesteps=1000)
        logs.append(pd.read_csv(tmp_path / run / "episodes.csv"))
    assert len(logs[0]) > 0
    pd.testing.assert_frame_equal(*logs)
