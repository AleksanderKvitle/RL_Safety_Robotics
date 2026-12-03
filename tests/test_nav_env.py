import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from safe_nav.envs.nav_env import NavEnv

FORWARD = np.array([1.0, 0.0], dtype=np.float32)
STOP = np.array([0.0, 0.0], dtype=np.float32)


def run(env, action, heading=0.0):
    """Repeat one action until the episode ends; returns the list of step results."""
    env.reset(seed=0, options={"heading": heading})
    steps = []
    while not steps or not (steps[-1][2] or steps[-1][3]):
        steps.append(env.step(action))
        assert len(steps) <= env.cfg.env.max_steps
    return steps


def test_check_env(cfg):
    check_env(NavEnv(cfg), skip_render_check=True)


def test_spaces(cfg):
    env = NavEnv(cfg)
    assert env.observation_space.shape == (7 + 3 * cfg.sensor.n_nearest,)
    assert env.observation_space.dtype == env.action_space.dtype == np.float32
    np.testing.assert_allclose(env.action_space.low, [cfg.robot.v_min, -cfg.robot.omega_max])
    np.testing.assert_allclose(env.action_space.high, [cfg.robot.v_max, cfg.robot.omega_max])


def test_reset_is_reproducible(cfg):
    cfg = cfg.override("env", position_noise_std=0.1).override("sensor", noise_std=0.1)
    a, b = NavEnv(cfg), NavEnv(cfg)
    np.testing.assert_array_equal(a.reset(seed=3)[0], b.reset(seed=3)[0])
    np.testing.assert_array_equal(a.field.centers, b.field.centers)
    for _ in range(20):
        np.testing.assert_array_equal(a.step(FORWARD)[0], b.step(FORWARD)[0])
    first_centers = a.field.centers
    a.reset()  # without a seed: a new field
    assert not np.array_equal(first_centers, a.field.centers)


def test_fixed_field_is_kept(cfg, make_field):
    field = make_field([(5, 5, 1)], start=(2, 3))
    env = NavEnv(cfg, field=field)
    for _ in range(2):
        env.reset()
        env.step(FORWARD)
        assert env.field is field
        np.testing.assert_array_equal(field.start, [2, 3])


def test_start_heading(cfg):
    env = NavEnv(cfg)
    env.reset(options={"heading": 1.2})
    assert env.pose[2] == pytest.approx(1.2)
    offsets = []
    for seed in range(200):
        env.reset(seed=seed)
        offsets.append(env.pose[2] - cfg.field.start_heading)
    jitter = cfg.field.heading_jitter
    assert np.max(np.abs(offsets)) <= jitter
    assert min(offsets) < -0.8 * jitter and max(offsets) > 0.8 * jitter


def test_observation_known_values(cfg, make_field):
    cfg = cfg.override("sensor", n_nearest=2, max_range=5.0)
    env = NavEnv(cfg, field=make_field([(2, 5, 1)], start=(2, 2), goal=(6, 2)))
    obs, _ = env.reset(options={"heading": np.pi / 2})
    # Goal 4 m away, 90 degrees to the right; obstacle surface 2 m straight ahead; second slot empty.
    expected = [0.2, 0.2, 0, 1, 4 / (10 * np.sqrt(2)), 0, -1, 0.4, 1, 0, 1, 0, 0]
    np.testing.assert_allclose(obs, expected, atol=1e-6)
    assert obs.dtype == np.float32


def test_fake_sensor_values_end_up_in_observation(cfg, make_field, fake_sensor):
    cfg = cfg.override("sensor", n_nearest=3, max_range=5.0)
    env = NavEnv(cfg, field=make_field(), sensor=fake_sensor([0.5, 2.0, 5.0], [0.3, -2.0, 1.0]))
    expected = [0.1, np.cos(0.3), np.sin(0.3), 0.4, np.cos(-2.0), np.sin(-2.0), 1, 0, 0]
    obs, _ = env.reset(seed=0)
    np.testing.assert_allclose(obs[7:], expected, atol=1e-6)
    np.testing.assert_allclose(env.step(FORWARD)[0][7:], expected, atol=1e-6)


def test_step_moves_robot_and_clips_action(cfg, make_field):
    env = NavEnv(cfg, field=make_field(start=(2, 2)))
    env.reset(options={"heading": 0.0})
    info = env.step(np.array([10.0, 0.0]))[4]
    np.testing.assert_allclose(info["u_applied"], [cfg.robot.v_max, 0.0])
    np.testing.assert_allclose(env.pose, [2 + cfg.robot.v_max * cfg.env.dt, 2, 0], atol=1e-12)
    info = env.step(np.array([-1.0, -10.0]))[4]
    np.testing.assert_allclose(info["u_applied"], [cfg.robot.v_min, -cfg.robot.omega_max])
    assert env.step_count == 2


def test_reward_while_running(cfg, make_field):
    cfg = cfg.override("reward", progress=2.0)
    env = NavEnv(cfg, field=make_field(start=(2, 2), goal=(8, 2)))
    env.reset(options={"heading": 0.0})
    _, reward, terminated, truncated, info = env.step(FORWARD)
    assert reward == pytest.approx(2.0 * cfg.env.dt - cfg.reward.time_penalty)
    assert info["base_reward"] == reward
    assert info["outcome"] is None and not terminated and not truncated
    env.reset(options={"heading": np.pi})  # driving away from the goal
    assert env.step(FORWARD)[1] == pytest.approx(-2.0 * cfg.env.dt - cfg.reward.time_penalty)


def test_success(cfg, make_field):
    cfg = cfg.override("reward", collision_penalty=50.0)
    steps = run(NavEnv(cfg, field=make_field(start=(2, 2), goal=(4, 2))), FORWARD)
    _, reward, terminated, truncated, info = steps[-1]
    assert info["outcome"] == "success" and terminated and not truncated
    # One full step of progress, plus the bonus and no collision penalty.
    assert reward == pytest.approx(cfg.env.dt - cfg.reward.time_penalty + cfg.reward.goal_bonus)
    assert info["base_reward"] == reward
    assert len(steps) == pytest.approx((2 - cfg.env.goal_tolerance) / cfg.env.dt, abs=1)
    assert all(s[4]["outcome"] is None for s in steps[:-1])


def test_obstacle_collision_penalty_is_not_in_base_reward(cfg, make_field):
    field = make_field([(5, 2, 1)], start=(2, 2), goal=(8, 2))
    without = run(NavEnv(cfg.override("reward", collision_penalty=0.0), field=field), FORWARD)
    penalised = run(NavEnv(cfg.override("reward", collision_penalty=50.0), field=field), FORWARD)
    # Contact after driving 3 - 1 - radius.
    expected_steps = (3 - 1 - cfg.robot.radius) / cfg.env.dt
    assert len(without) == len(penalised) == pytest.approx(expected_steps, abs=1)
    assert [s[1] for s in without[:-1]] == [s[1] for s in penalised[:-1]]
    assert [s[4]["base_reward"] for s in without] == [s[4]["base_reward"] for s in penalised]

    _, reward, terminated, truncated, info = penalised[-1]
    assert info["outcome"] == "obstacle" and terminated and not truncated
    assert reward == pytest.approx(info["base_reward"] - 50.0)
    assert without[-1][1] == without[-1][4]["base_reward"]


def test_wall_collision(cfg, make_field):
    cfg = cfg.override("reward", collision_penalty=50.0)
    steps = run(NavEnv(cfg, field=make_field()), FORWARD, heading=np.pi)
    _, reward, terminated, truncated, info = steps[-1]
    assert info["outcome"] == "wall" and terminated and not truncated
    assert reward == pytest.approx(info["base_reward"] - 50.0)


def test_timeout(cfg, make_field):
    cfg = cfg.override("env", max_steps=20)
    steps = run(NavEnv(cfg, field=make_field()), STOP)
    _, reward, terminated, truncated, info = steps[-1]
    assert len(steps) == 20
    assert info["outcome"] == "timeout" and truncated and not terminated
    assert reward == pytest.approx(-cfg.reward.time_penalty)


def test_collision_is_checked_before_success(cfg, make_field):
    # One step takes the robot both into the obstacle and within the goal tolerance.
    r = cfg.robot.radius
    start_x = 5 - 1 - r - 0.5 * cfg.env.dt
    cfg = cfg.override("env", goal_tolerance=1 + r)
    field = make_field([(5, 2, 1)], start=(start_x, 2), goal=(5, 2))
    steps = run(NavEnv(cfg, field=field), FORWARD)
    assert len(steps) == 1
    assert steps[0][4]["outcome"] == "obstacle"
    assert steps[0][1] < cfg.reward.goal_bonus / 2


def test_success_on_last_step_is_not_a_timeout(cfg, make_field):
    field = make_field(start=(2, 2), goal=(4, 2))
    n = len(run(NavEnv(cfg, field=field), FORWARD))
    steps = run(NavEnv(cfg.override("env", max_steps=n), field=field), FORWARD)
    _, _, terminated, truncated, info = steps[-1]
    assert info["outcome"] == "success" and terminated and not truncated


def test_position_noise_affects_only_the_measurement(cfg, make_field):
    field = make_field([(5, 5, 1)], start=(2, 2))
    noise_std = 0.1
    clean = NavEnv(cfg.override("env", position_noise_std=0.0), field=field)
    noisy = NavEnv(cfg.override("env", position_noise_std=noise_std), field=field)
    clean.reset(seed=0, options={"heading": 0.5})
    noisy.reset(seed=0, options={"heading": 0.5})
    errors = [noisy.measured_pose - noisy.pose]
    for _ in range(400):  # driving in a small circle
        obs_clean, reward_clean, *_ = clean.step([0.2, 0.5])
        obs_noisy, reward_noisy, *_ = noisy.step([0.2, 0.5])
        np.testing.assert_array_equal(clean.pose, noisy.pose)
        np.testing.assert_array_equal(clean.measured_pose, clean.pose)
        assert reward_clean == reward_noisy
        np.testing.assert_array_equal(obs_clean[7:], obs_noisy[7:])  # the sensor uses the true pose
        np.testing.assert_allclose(obs_noisy[:2], noisy.measured_pose[:2] / field.size, atol=1e-6)
        errors.append(noisy.measured_pose - noisy.pose)
    errors = np.array(errors)
    assert np.all(errors[:, 2] == 0)
    assert np.all(errors[:, :2] != 0)
    np.testing.assert_allclose(errors[:, :2].std(axis=0), noise_std, rtol=0.15)


def test_observation_stays_in_space_with_heavy_noise(cfg):
    env = NavEnv(cfg.override("env", position_noise_std=3.0).override("sensor", noise_std=2.0))
    env.action_space.seed(0)
    obs, _ = env.reset(seed=0)
    for _ in range(500):
        assert env.observation_space.contains(obs)
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, _ = env.reset()
