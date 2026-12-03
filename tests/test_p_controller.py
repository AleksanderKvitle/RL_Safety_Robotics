import numpy as np
import pytest

from safe_nav.controllers.p_controller import PController
from safe_nav.envs.unicycle import step_unicycle


@pytest.fixture
def controller(cfg):
    return PController(cfg.robot)


def test_goal_straight_ahead_gives_full_speed_and_no_turning(controller, cfg):
    u = controller.act(np.array([1.0, 1.0, 0.0]), np.array([9.0, 1.0]))
    assert u == pytest.approx([cfg.robot.v_max, 0.0])


@pytest.mark.parametrize("goal_y, sign", [(2.0, 1.0), (0.0, -1.0)])
def test_turns_towards_goal(controller, goal_y, sign):
    assert np.sign(controller.act(np.array([1.0, 1.0, 0.0]), np.array([2.0, goal_y]))[1]) == sign


def test_goal_behind_turns_on_the_spot(controller, cfg):
    u = controller.act(np.array([5.0, 5.0, 0.0]), np.array([2.0, 5.1]))
    assert u == pytest.approx([0.0, cfg.robot.omega_max])


def test_bearing_error_is_wrapped(controller):
    # Heading 170 deg, goal at -170 deg: the short way is +20 deg, not -340.
    heading, bearing = np.deg2rad(170), np.deg2rad(-170)
    u = controller.act(np.array([0.0, 0.0, heading]), np.array([np.cos(bearing), np.sin(bearing)]))
    assert u[1] == pytest.approx(controller.k_omega * np.deg2rad(20))


def test_output_within_limits(controller, cfg):
    rng = np.random.default_rng(0)
    for _ in range(500):
        pose = np.append(rng.uniform(0, cfg.field.size, 2), rng.uniform(-np.pi, np.pi))
        v, omega = controller.act(pose, rng.uniform(0, cfg.field.size, 2))
        assert cfg.robot.v_min <= v <= cfg.robot.v_max
        assert abs(omega) <= cfg.robot.omega_max


def test_reaches_goal_from_any_heading_without_obstacles(controller, cfg):
    goal = np.array(cfg.field.goal)
    for heading in np.linspace(-np.pi, np.pi, 12, endpoint=False):
        pose = np.array([*cfg.field.start, heading])
        for _ in range(cfg.env.max_steps):
            pose = step_unicycle(pose, controller.act(pose, goal), cfg.env.dt)
            if np.linalg.norm(goal - pose[:2]) < cfg.env.goal_tolerance:
                break
        else:
            pytest.fail(f"goal not reached from heading {heading:.2f}")
