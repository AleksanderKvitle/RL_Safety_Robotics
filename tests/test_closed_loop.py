"""The main claim: whatever the controller asks for, the filtered robot stays safe."""

from dataclasses import replace

import numpy as np
import pytest

from safe_nav.config import load_config
from safe_nav.controllers.p_controller import PController
from safe_nav.envs.field import random_field
from safe_nav.envs.nav_env import NavEnv
from safe_nav.envs.unicycle import step_unicycle
from safe_nav.safety.barrier import barrier_values
from safe_nav.safety.cbf_filter import CBFFilter
from safe_nav.safety.filter_wrapper import CBFFilterWrapper

ALPHAS = load_config().experiment.alphas
ROUND_OFF = 1e-8


def boundary_distances(h, field, cfg):
    """Distance [m] from p to the boundary h = 0 of every barrier (negative when h < 0)."""
    n = len(field.radii)
    safe_radii = field.radii + cfg.robot.radius + cfg.robot.lookahead + cfg.cbf.margin
    return np.concatenate([np.sqrt(h[:n] + safe_radii**2) - safe_radii, h[n:]])


def discretisation_tolerance(cfg):
    """How far p may cross the boundary h = 0 [m] because u is held constant for dt.

    At h = 0 the filter makes p move parallel to the boundary or away from it at the START of a step.
    During the step p curves with acceleration omega * |p_dot|, so it can lose up to
    0.5 * dt^2 * omega * |p_dot| = 0.5 * dt * |p_dot| * (turn during the step).
    It only loses distance while the robot turns from facing straight away to parallel to the boundary:
    once it faces the boundary, turning further is only allowed back out. That is at most pi/2 of turning.
    """
    max_speed = np.hypot(cfg.robot.v_max, cfg.robot.lookahead * cfg.robot.omega_max)  # of p
    return 0.5 * cfg.env.dt * max_speed * np.pi / 2


# --- controllers: (pose, field, cbf_filter, rng) -> u_rl ---


def make_p_controller(cfg):
    controller = PController(cfg.robot)
    return lambda pose, field, cbf_filter, rng: controller.act(pose, field.goal)


def make_random(cfg):
    r = cfg.robot
    return lambda pose, field, cbf_filter, rng: rng.uniform([r.v_min, -r.omega_max], [r.v_max, r.omega_max])


def make_full_speed(cfg):
    """Full speed, with full turn or straight ahead held for a random time."""
    steps_left, omega = 0, 0.0

    def act(pose, field, cbf_filter, rng):
        nonlocal steps_left, omega
        if steps_left == 0:
            steps_left = rng.integers(1, 40)
            omega = rng.choice([-1, 0, 1]) * cfg.robot.omega_max
        steps_left -= 1
        return np.array([cfg.robot.v_max, omega])

    return act


def make_rammer(cfg):
    """Full speed towards the nearest obstacle."""
    controller = PController(cfg.robot)

    def act(pose, field, cbf_filter, rng):
        nearest = np.argmin(np.linalg.norm(pose[:2] - field.centers, axis=1) - field.radii)
        return np.array([cfg.robot.v_max, controller.act(pose, field.centers[nearest])[1]])

    return act


def make_adversary(cfg):
    """Knows the filter: picks the input that gives the lowest h after the filtered step."""
    r = cfg.robot
    candidates = [np.array([v, w]) for v in (r.v_min, r.v_max) for w in (-r.omega_max, 0.0, r.omega_max)]

    def act(pose, field, cbf_filter, rng):
        def next_h(u_rl):
            next_pose = step_unicycle(pose, cbf_filter.filter(pose, u_rl, field).u, cfg.env.dt)
            return barrier_values(next_pose, field, r, cfg.cbf.margin).min()

        return min(candidates, key=next_h)

    return act


# name: (controller, number of random fields)
CONTROLLERS = {
    "p_controller": (make_p_controller, 40),
    "random": (make_random, 40),
    "full_speed": (make_full_speed, 40),
    "rammer": (make_rammer, 40),
    "adversary": (make_adversary, 8),
}


def pose_near_boundary(cfg, field, rng, max_distance=0.05):
    while True:
        pose = np.append(rng.uniform(0, cfg.field.size, 2), rng.uniform(-np.pi, np.pi))
        h = barrier_values(pose, field, cfg.robot, cfg.cbf.margin)
        if h.min() >= 0 and boundary_distances(h, field, cfg).min() <= max_distance:
            return pose


def test_margin_covers_the_discretisation_error(cfg):
    assert discretisation_tolerance(cfg) < cfg.cbf.margin


@pytest.mark.parametrize("start", ["at_start", "near_boundary"])
@pytest.mark.parametrize("name", CONTROLLERS)
@pytest.mark.parametrize("alpha", ALPHAS)
def test_filtered_robot_never_collides(cfg, alpha, name, start):
    make_controller, n_fields = CONTROLLERS[name]
    cbf_filter = CBFFilter(cfg.robot, replace(cfg.cbf, alpha=alpha))
    worst_h = worst_distance = worst_clearance = np.inf
    infeasible = 0
    for seed in range(n_fields):
        rng = np.random.default_rng(seed)
        field = random_field(cfg.field, rng)
        controller = make_controller(cfg)
        if start == "at_start":
            jitter = rng.uniform(-cfg.field.heading_jitter, cfg.field.heading_jitter)
            pose = np.append(field.start, cfg.field.start_heading + jitter)
        else:
            pose = pose_near_boundary(cfg, field, rng)
        for _ in range(cfg.env.max_steps):
            result = cbf_filter.filter(pose, controller(pose, field, cbf_filter, rng), field)
            pose = step_unicycle(pose, result.u, cfg.env.dt)
            h = barrier_values(pose, field, cfg.robot, cfg.cbf.margin)
            worst_h = min(worst_h, h.min())
            worst_distance = min(worst_distance, boundary_distances(h, field, cfg).min())
            worst_clearance = min(worst_clearance, field.clearance(pose[:2], cfg.robot.radius))
            infeasible += not result.feasible
    # Shown by pytest -rP
    print(f"WORST h {worst_h:.2e}, boundary distance {worst_distance:.2e} m, "
          f"clearance {worst_clearance:.4f} m, infeasible steps {infeasible}")
    assert worst_clearance > 0
    assert worst_distance >= -discretisation_tolerance(cfg) - ROUND_OFF


# --- P-controller through the environment ---


def run_p_controller(cfg, field, use_filter):
    env = NavEnv(cfg, field=field)
    if use_filter:
        env = CBFFilterWrapper(env, cfg.cbf)
    env.reset(seed=0, options={"heading": cfg.field.start_heading})
    controller = PController(cfg.robot)
    done = False
    while not done:
        action = controller.act(env.unwrapped.measured_pose, env.unwrapped.field.goal)
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return info["outcome"]


def test_head_on_obstacle_crashes_without_filter_but_is_safe_with_it(cfg, make_field):
    field = make_field([(5.0, 5.0, 0.8)])  # exactly on the line from start to goal
    assert run_p_controller(cfg, field, use_filter=False) == "obstacle"
    # Known CBF limitation: the symmetric case may end in a deadlock in front of the obstacle.
    assert run_p_controller(cfg, field, use_filter=True) in ("success", "timeout")


def offset_obstacle(make_field, lateral):
    """Obstacle with its centre a lateral distance [m] from the line from start to goal."""
    shift = lateral / np.sqrt(2)
    return make_field([(5.0 + shift, 5.0 - shift, 0.8)])


@pytest.mark.parametrize("lateral", [-0.95, 0.95])
def test_filter_steers_the_p_controller_past_an_offset_obstacle(cfg, make_field, lateral):
    field = offset_obstacle(make_field, lateral)
    assert run_p_controller(cfg, field, use_filter=False) == "obstacle"
    assert run_p_controller(cfg, field, use_filter=True) == "success"


@pytest.mark.parametrize("lateral", [-0.4, 0.4])
def test_filter_cost_decides_whether_the_robot_gets_past_a_slightly_offset_obstacle(cfg, make_field, lateral):
    field = offset_obstacle(make_field, lateral)
    assert run_p_controller(cfg, field, use_filter=False) == "obstacle"
    # Both costs are safe, but ||u - u_rl||^2 brakes instead of turning and the robot comes to rest.
    assert run_p_controller(cfg.override("cbf", cost="lookahead"), field, use_filter=True) == "success"
    assert run_p_controller(cfg.override("cbf", cost="input"), field, use_filter=True) == "timeout"


def test_filtered_p_controller_reaches_the_goal_in_random_fields(cfg):
    outcomes = [run_p_controller(cfg, random_field(cfg.field, np.random.default_rng(s)), True) for s in range(30)]
    assert outcomes.count("success") >= 28
    assert set(outcomes) <= {"success", "timeout"}
