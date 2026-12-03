import numpy as np
import pytest

from safe_nav.envs.unicycle import step_unicycle, wrap_angle


@pytest.mark.parametrize(
    "angle, expected",
    [(0, 0), (np.pi, -np.pi), (-np.pi, -np.pi), (1.5 * np.pi, -0.5 * np.pi), (-1.5 * np.pi, 0.5 * np.pi)],
)
def test_wrap_angle_known_values(angle, expected):
    assert wrap_angle(angle) == pytest.approx(expected)


def test_wrap_angle_array_stays_in_half_open_interval():
    edges = [np.pi, -np.pi, np.nextafter(-np.pi, -10), np.nextafter(np.pi, 10), np.nextafter(np.pi, 0)]
    angles = np.concatenate([np.linspace(-20, 20, 1001), edges])
    wrapped = wrap_angle(angles)
    assert np.all((wrapped >= -np.pi) & (wrapped < np.pi))
    np.testing.assert_allclose(np.cos(wrapped), np.cos(angles), atol=1e-12)
    np.testing.assert_allclose(np.sin(wrapped), np.sin(angles), atol=1e-12)


@pytest.mark.parametrize(
    "theta, dx, dy", [(0.0, 1, 0), (np.pi / 2, 0, 1), (np.pi / 4, np.sqrt(0.5), np.sqrt(0.5))]
)
def test_one_metre_per_second_for_one_second(theta, dx, dy):
    pose = step_unicycle(np.array([2.0, 3.0, theta]), np.array([1.0, 0.0]), 1.0)
    np.testing.assert_allclose(pose, [2 + dx, 3 + dy, theta], atol=1e-12)


def test_turning_on_the_spot():
    pose = step_unicycle(np.array([2.0, 3.0, 0.0]), np.array([0.0, 0.5]), 2.0)
    np.testing.assert_allclose(pose, [2.0, 3.0, 1.0], atol=1e-12)


def test_quarter_circle():
    # Radius v/omega = 1, so a left quarter turn ends at (1, 1) heading along +y.
    pose = step_unicycle(np.zeros(3), np.array([1.0, 1.0]), np.pi / 2)
    np.testing.assert_allclose(pose, [1.0, 1.0, np.pi / 2], atol=1e-12)


def test_full_circle_returns_to_start():
    start = np.array([1.0, 2.0, 0.3])
    n = 100
    pose = start
    for _ in range(n):
        pose = step_unicycle(pose, np.array([1.0, 2.0]), np.pi / n)  # period 2 pi / omega = pi
    np.testing.assert_allclose(pose, start, atol=1e-10)


def test_arc_agrees_with_fine_euler_integration():
    start, v, omega, dt, n = np.array([1.0, 2.0, 0.4]), 0.8, -1.7, 0.5, 100_000
    x, y, theta = start
    for _ in range(n):
        x += v * np.cos(theta) * dt / n
        y += v * np.sin(theta) * dt / n
        theta += omega * dt / n
    np.testing.assert_allclose(step_unicycle(start, (v, omega), dt), [x, y, theta], atol=1e-5)


@pytest.mark.parametrize("omega", [1e-12, 1e-8, 1e-6, -1e-6])
def test_small_omega_approaches_straight_line(omega):
    pose = np.array([1.0, 2.0, 0.4])
    straight = step_unicycle(pose, (1.0, 0.0), 0.05)
    np.testing.assert_allclose(step_unicycle(pose, (1.0, omega), 0.05), straight, atol=1e-7)


def test_heading_is_wrapped_and_input_pose_unchanged():
    pose = np.array([0.0, 0.0, 3.0])
    new = step_unicycle(pose, (0.0, 1.0), 1.0)
    assert new[2] == pytest.approx(4.0 - 2 * np.pi)
    np.testing.assert_array_equal(pose, [0.0, 0.0, 3.0])
