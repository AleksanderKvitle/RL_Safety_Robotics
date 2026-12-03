from dataclasses import replace

import numpy as np
import pytest

from safe_nav.envs.field import random_field
from safe_nav.envs.nav_env import NavEnv
from safe_nav.envs.unicycle import step_unicycle
from safe_nav.safety.barrier import barrier_gradients, barrier_values
from safe_nav.safety.cbf_filter import CBFFilter
from safe_nav.safety.filter_wrapper import CBFFilterWrapper


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def random_pose(cfg, rng):
    return np.append(rng.uniform(0, cfg.field.size, 2), rng.uniform(-np.pi, np.pi))


def random_input(robot, rng):
    return rng.uniform([robot.v_min, -robot.omega_max], [robot.v_max, robot.omega_max])


def random_safe_cases(cfg, rng, n, max_h=np.inf):
    """Yield n random (pose, field) with 0 <= min h <= max_h."""
    while n > 0:
        field = random_field(cfg.field, rng)
        for _ in range(50):
            pose = random_pose(cfg, rng)
            if n > 0 and 0 <= barrier_values(pose, field, cfg.robot, cfg.cbf.margin).min() <= max_h:
                n -= 1
                yield pose, field


# --- barrier functions ---


def test_barrier_values_by_hand(cfg, make_field):
    r = cfg.robot
    buffer = r.radius + r.lookahead + cfg.cbf.margin
    h = barrier_values(np.array([3.0, 4.0, np.pi / 2]), make_field([(3.0, 7.0, 0.5)]), r, cfg.cbf.margin)
    p_y = 4.0 + r.lookahead
    expected = [
        (7 - p_y) ** 2 - (0.5 + buffer) ** 2,
        3 - buffer,
        cfg.field.size - 3 - buffer,
        p_y - buffer,
        cfg.field.size - p_y - buffer,
    ]
    assert h == pytest.approx(expected)


def test_field_without_obstacles_has_only_wall_barriers(cfg, make_field):
    pose = np.array([5.0, 5.0, 0.0])
    assert barrier_values(pose, make_field(), cfg.robot, cfg.cbf.margin).shape == (4,)
    assert barrier_gradients(pose, make_field(), cfg.robot).shape == (4, 2)


def test_gradients_match_finite_differences_along_the_motion(cfg, rng):
    eps = 1e-5
    for _ in range(200):
        field, pose, u = random_field(cfg.field, rng), random_pose(cfg, rng), random_input(cfg.robot, rng)
        after, before = (
            barrier_values(step_unicycle(pose, u, t), field, cfg.robot, cfg.cbf.margin) for t in (eps, -eps)
        )
        h_dot = barrier_gradients(pose, field, cfg.robot) @ u
        np.testing.assert_allclose(h_dot, (after - before) / (2 * eps), atol=1e-6)


def test_nonnegative_h_keeps_the_robot_centre_at_a_distance(cfg, rng):
    for pose, field in random_safe_cases(cfg, rng, 2000, max_h=1.0):
        centre_distance = np.linalg.norm(pose[:2] - field.centers, axis=1)
        assert (centre_distance >= field.radii + cfg.robot.radius + cfg.cbf.margin - 1e-12).all()
        assert field.clearance(pose[:2], cfg.robot.radius) >= cfg.cbf.margin - 1e-12


# --- QP filter ---


def test_far_from_obstacles_the_input_is_unchanged(cfg, make_field, rng):
    cbf_filter = CBFFilter(cfg.robot, cfg.cbf)
    field = make_field([(9.0, 9.0, 0.5)])
    for _ in range(100):
        u_rl = random_input(cfg.robot, rng)
        result = cbf_filter.filter(np.array([5.0, 5.0, rng.uniform(-np.pi, np.pi)]), u_rl, field)
        np.testing.assert_allclose(result.u, u_rl, atol=1e-9)
        assert result.feasible and not result.intervened


def test_only_clipping_is_not_counted_as_intervention(cfg, make_field):
    result = CBFFilter(cfg.robot, cfg.cbf).filter(np.array([5.0, 5.0, 0.0]), np.array([9.0, -9.0]), make_field())
    assert result.u == pytest.approx([cfg.robot.v_max, -cfg.robot.omega_max])
    assert result.feasible and not result.intervened


def test_heading_straight_at_an_obstacle_is_slowed_down(cfg, make_field):
    field = make_field([(6.0, 5.0, 0.5)])
    r = cfg.robot
    gap = 0.1  # between p and the boundary h = 0
    x = 6.0 - 0.5 - (r.radius + 2 * r.lookahead + cfg.cbf.margin) - gap
    pose, u_rl = np.array([x, 5.0, 0.0]), np.array([r.v_max, 0.0])
    result = CBFFilter(r, cfg.cbf).filter(pose, u_rl, field)

    h = barrier_values(pose, field, r, cfg.cbf.margin)
    Lg_h = barrier_gradients(pose, field, r)
    assert (Lg_h @ u_rl < -cfg.cbf.alpha * h).any()  # the unfiltered input breaks the condition
    assert result.feasible and result.intervened
    assert result.u[0] < u_rl[0]
    assert (Lg_h @ result.u >= -cfg.cbf.alpha * h - 1e-9).all()
    assert result.min_h == pytest.approx(h.min())


@pytest.mark.parametrize("cost_name", ["lookahead", "input"])
def test_solution_matches_brute_force(cfg, rng, cost_name):
    r = cfg.robot
    scale = np.array([1.0, r.lookahead if cost_name == "lookahead" else 1.0])  # cost = |scale * (u - u_rl)|^2
    vs = np.linspace(r.v_min, r.v_max, 101)
    omegas = np.linspace(-r.omega_max, r.omega_max, 401)
    grid = np.stack(np.meshgrid(vs, omegas), axis=-1).reshape(-1, 2)
    half_cell = np.hypot(vs[1] - vs[0], omegas[1] - omegas[0]) / 2
    cbf_filter = CBFFilter(r, replace(cfg.cbf, cost=cost_name))
    n_interventions = 0
    for pose, field in random_safe_cases(cfg, rng, 300, max_h=0.5):
        u_rl = random_input(r, rng)
        result = cbf_filter.filter(pose, u_rl, field)
        A = barrier_gradients(pose, field, r)
        b = -cfg.cbf.alpha * barrier_values(pose, field, r, cfg.cbf.margin)
        assert (A @ result.u >= b - 1e-9).all()

        cost = np.linalg.norm(scale * (result.u - u_rl))
        distances = np.linalg.norm(scale * (grid - u_rl), axis=1)
        feasible = (grid @ A.T >= b).all(axis=1)
        assert cost <= distances[feasible].min() + 1e-9  # no grid point is better
        # The grid point nearest u* breaks the constraints by at most half a cell.
        relaxed = (grid @ A.T >= b - np.linalg.norm(A, axis=1) * half_cell - 1e-9).all(axis=1)
        assert distances[relaxed].min() <= cost + half_cell + 1e-9
        n_interventions += result.intervened
    assert n_interventions > 30


def test_always_feasible_in_the_safe_set(cfg, rng):
    for pose, field in random_safe_cases(cfg, rng, 3000, max_h=0.3):
        for alpha in cfg.experiment.alphas:
            u_rl = random_input(cfg.robot, rng)
            result = CBFFilter(cfg.robot, replace(cfg.cbf, alpha=alpha)).filter(pose, u_rl, field)
            assert result.feasible


def test_in_a_corner_on_the_boundary_only_a_stop_is_left(cfg, make_field):
    r = cfg.robot
    corner = cfg.field.size - (r.radius + r.lookahead + cfg.cbf.margin) - r.lookahead * np.sqrt(0.5)
    pose = np.array([corner - 1e-9, corner - 1e-9, np.pi / 4])
    result = CBFFilter(r, cfg.cbf).filter(pose, np.array([r.v_max, r.omega_max]), make_field())
    assert result.min_h == pytest.approx(0.0, abs=1e-8)
    assert result.feasible
    assert result.u == pytest.approx([0.0, 0.0], abs=1e-6)


def test_infeasible_falls_back_to_a_stop(cfg, make_field):
    # Already inside the safety zone and pointing at the obstacle: without reversing, h cannot grow.
    field = make_field([(6.0, 5.0, 0.5)])
    pose = np.array([6.0 - 0.5 - cfg.robot.radius - 0.1, 5.0, 0.0])
    result = CBFFilter(cfg.robot, cfg.cbf).filter(pose, np.array([cfg.robot.v_max, 0.0]), field)
    assert result.min_h < 0
    assert not result.feasible
    assert result.intervened
    np.testing.assert_array_equal(result.u, [0.0, 0.0])


def test_unrelated_errors_are_not_swallowed(cfg, make_field):
    with pytest.raises(ValueError):
        CBFFilter(cfg.robot, cfg.cbf).filter(np.array([5.0, 5.0, 0.0]), np.zeros(3), make_field())


# --- wrapper ---


def test_wrapper_applies_the_filtered_input_and_logs_both(cfg, make_field):
    field = make_field([(2.1, 2.1, 0.4)])
    env = CBFFilterWrapper(NavEnv(cfg, field=field), cfg.cbf)
    env.reset(seed=0, options={"heading": np.pi / 4})
    pose = env.unwrapped.measured_pose.copy()
    u_rl = np.array([cfg.robot.v_max, 0.0], dtype=np.float32)
    expected = CBFFilter(cfg.robot, cfg.cbf).filter(pose, u_rl, field)

    _, _, _, _, info = env.step(u_rl)
    assert expected.intervened and info["filter_intervened"] and info["filter_feasible"]
    np.testing.assert_array_equal(info["u_rl"], u_rl)
    np.testing.assert_allclose(info["u_safe"], expected.u)
    np.testing.assert_allclose(info["u_applied"], expected.u, atol=1e-6)
    np.testing.assert_allclose(env.unwrapped.pose, step_unicycle(pose, expected.u, cfg.env.dt), atol=1e-6)
    assert info["filter_time"] > 0


def test_wrapper_filters_on_the_measured_pose(cfg, make_field):
    noisy = cfg.override("env", position_noise_std=0.2)
    field = make_field([(2.1, 2.1, 0.4)])
    env = CBFFilterWrapper(NavEnv(noisy, field=field), cfg.cbf)
    env.reset(seed=1)
    measured = env.unwrapped.measured_pose.copy()
    assert not np.allclose(measured, env.unwrapped.pose)
    u_rl = np.array([cfg.robot.v_max, 0.0])
    _, _, _, _, info = env.step(u_rl)
    np.testing.assert_allclose(info["u_safe"], CBFFilter(cfg.robot, cfg.cbf).filter(measured, u_rl, field).u)
