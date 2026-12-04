"""CBF-guided learning: u = u_RL + u_bar(s) + u_CBF, with u_bar fitted to the filter's earlier corrections."""

import numpy as np
import pytest
import torch

from safe_nav.safety.guide import GuideNetwork
from safe_nav.training.agents import load_run, make_env, make_guide
from safe_nav.training.train import GuideTrainer, train_agent

HEADING = {"heading": np.pi / 4}


class ConstantGuide:
    """Stands in for GuideNetwork with a known u_bar."""

    def __init__(self, cfg, u_bar):
        self.cfg = cfg.guide
        self.u_bar = np.array(u_bar, float)
        self.seen = []

    def __call__(self, obs):
        self.seen.append(obs.copy())
        return self.u_bar


def test_untrained_guide_changes_nothing(cfg):
    """In iteration 0 the guided agent is the compensating agent (eq. 13)."""
    envs = [make_env(cfg, "cbf"), make_env(cfg, "guided", guide=make_guide(cfg, "guided"))]
    for env in envs:
        env.reset(seed=3)
    for _ in range(100):
        steps = [env.step(np.array([0.8, 0.1], np.float32)) for env in envs]
        np.testing.assert_allclose(steps[0][0], steps[1][0], atol=1e-6)
        if steps[0][2]:
            break


def test_total_input_is_the_sum_of_the_three_parts(cfg, make_field):
    guide = ConstantGuide(cfg, [-0.3, 0.5])
    env = make_env(cfg, "guided", field=make_field(start=(5.0, 5.0)), guide=guide)
    obs, _ = env.reset(seed=0, options=HEADING)
    *_, info = env.step(np.array([0.6, 0.0], np.float32))  # v = 0.8
    np.testing.assert_array_equal(guide.seen[0], obs)  # u_bar sees the observation the agent acted on
    np.testing.assert_allclose(info["u_rl"], [0.8, 0.0], atol=1e-6)
    np.testing.assert_allclose(info["u_proposed"], [0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(info["u_applied"], [0.5, 0.5], atol=1e-6)  # nothing near, so u_CBF = 0


def test_agent_can_cancel_any_guide_within_the_input_range(cfg, make_field):
    """Otherwise a negative u_bar would lower the robot's top speed for good."""
    guide = ConstantGuide(cfg, [-cfg.robot.v_max, -2 * cfg.robot.omega_max])
    env = make_env(cfg, "guided", field=make_field(start=(5.0, 5.0)), guide=guide)
    env.reset(seed=0)
    action = np.array([3.0, 3.0], np.float32)
    assert env.action_space.contains(action)
    np.testing.assert_allclose(env.step(action)[-1]["u_applied"], [cfg.robot.v_max, cfg.robot.omega_max], atol=1e-6)


@pytest.mark.parametrize("u_bar", [[3.0, 0.0], [5.0, 8.0], [-2.0, -8.0]])
def test_filter_stays_safe_with_an_arbitrarily_bad_guide(cfg, u_bar):
    """The safety guarantee must not depend on what u_bar has learned."""
    env = make_env(cfg, "guided", guide=ConstantGuide(cfg, u_bar))
    rng = np.random.default_rng(0)
    for seed in range(5):
        env.reset(seed=seed)
        done = False
        while not done:
            *_, terminated, truncated, info = env.step(rng.uniform(-3, 3, 2).astype(np.float32))
            done = terminated or truncated
        assert info["outcome"] in ("success", "timeout")


def test_network_fits_and_leaves_global_random_state_alone(cfg):
    torch.manual_seed(1)
    expected = torch.rand(3)
    torch.manual_seed(1)
    guide = GuideNetwork(cfg.robot, cfg.guide, obs_dim=2, seed=0)
    obs = np.random.default_rng(0).uniform(-1, 1, (2048, 2)).astype(np.float32)
    target = np.column_stack([-0.4 * (obs[:, 0] > 0), obs[:, 1]])
    np.testing.assert_array_equal(guide(obs), np.zeros((2048, 2)))
    for _ in range(20):
        guide.fit(obs, target)
    assert torch.equal(torch.rand(3), expected)
    assert np.sqrt(((guide(obs) - target) ** 2).mean()) < 0.08


def test_fit_target(cfg):
    """decay * u_bar + u_CBF. Clipping to the input limits is not a correction by the barrier."""
    trainer = GuideTrainer(make_guide(cfg, "guided"), cfg.robot)
    info = {"u_rl": np.array([1.4, 0.0]), "u_proposed": np.array([1.2, 0.5]), "u_safe": np.array([1.0, 0.5])}
    np.testing.assert_allclose(trainer._target(info), cfg.guide.decay * np.array([-0.2, 0.5]))
    info["u_safe"] = np.array([0.3, 1.5])
    np.testing.assert_allclose(trainer._target(info), cfg.guide.decay * np.array([-0.2, 0.5]) + [-0.7, 1.0])


def test_trainer_pairs_observations_with_their_corrections(cfg, tmp_path, monkeypatch):
    """Recompute u_CBF-independent quantities from the stored observations: the pairs must match row by row."""
    cfg = cfg.override("ppo", n_steps=32, batch_size=64, n_epochs=1)
    fits, seen = [], []
    original_call = GuideNetwork.__call__
    monkeypatch.setattr(GuideNetwork, "__call__", lambda self, obs: (seen.append(obs.copy()), original_call(self, obs))[1])
    monkeypatch.setattr(GuideNetwork, "fit", lambda self, obs, target: fits.append((obs.copy(), target.copy())))
    train_agent(cfg, "guided", seed=0, out_dir=tmp_path, total_timesteps=256)
    assert len(fits) == 2  # once per PPO iteration
    obs = np.concatenate([o for o, _ in fits])
    np.testing.assert_array_equal(obs, np.array(seen))
    assert all(target.shape == (128, 2) for _, target in fits)


def test_training_moves_the_proposal_towards_the_safe_input(cfg, tmp_path):
    """After a few iterations u_bar must be non-zero, and the saved run must reproduce it."""
    cfg = cfg.override("ppo", n_steps=256, n_epochs=2)
    train_agent(cfg, "guided", seed=0, out_dir=tmp_path, total_timesteps=8192)
    _, guide = load_run(cfg, "guided", tmp_path)
    field_env = make_env(cfg, "guided", guide=guide)
    obs, _ = field_env.reset(seed=0)
    corrections = []
    for _ in range(200):
        obs, _, terminated, truncated, info = field_env.step(np.array([1.0, 0.0], np.float32))
        corrections.append(info["u_proposed"] - info["u_rl"])
        if terminated or truncated:
            break
    assert np.abs(corrections).max() > 0.05
    assert np.mean(corrections, axis=0)[0] < 0  # the filter mostly brakes, so u_bar brakes too


def test_guide_and_agent_must_match(cfg):
    with pytest.raises(ValueError, match="guided"):
        make_env(cfg, "guided")
    with pytest.raises(ValueError, match="guided"):
        make_env(cfg, "cbf", guide=make_guide(cfg, "guided"))


def test_remove_filter_applies_the_proposal(cfg, make_field):
    env = make_env(cfg, "guided", field=make_field([(3.0, 3.0, 0.8)]), guide=make_guide(cfg, "guided"), remove_filter=True)
    env.reset(seed=0, options=HEADING)
    terminated = False
    while not terminated:
        *_, terminated, _, info = env.step(np.array([1.0, 0.0], np.float32))
    assert info["outcome"] == "obstacle"
