"""Barrier functions h(x) >= 0 for circular obstacles and walls, defined on a look-ahead point."""

from __future__ import annotations

import numpy as np

from safe_nav.config import RobotConfig
from safe_nav.envs.field import Field


def lookahead_point(pose: np.ndarray, d: float) -> np.ndarray:
    """Point p a distance d in front of the robot centre."""
    x, y, theta = pose
    return np.array([x + d * np.cos(theta), y + d * np.sin(theta)])


def barrier_values(pose: np.ndarray, field: Field, robot: RobotConfig, margin: float) -> np.ndarray:
    """h for the N obstacles [m^2], then the walls x=0, x=size, y=0, y=size [m].

    The barriers constrain p, but the centre can be up to d closer to an obstacle than p is.
    Adding d to the safety distance makes h >= 0 a guarantee for the robot body.
    """
    p = lookahead_point(pose, robot.lookahead)
    buffer = robot.radius + robot.lookahead + margin
    diff = p - field.centers
    h_obstacles = (diff**2).sum(axis=1) - (field.radii + buffer) ** 2
    h_walls = [p[0] - buffer, field.size - p[0] - buffer, p[1] - buffer, field.size - p[1] - buffer]
    return np.concatenate([h_obstacles, h_walls])


def barrier_gradients(pose: np.ndarray, field: Field, robot: RobotConfig) -> np.ndarray:
    """Lg_h with one row per barrier, so that h_dot = Lg_h @ [v, omega]."""
    d = robot.lookahead
    c, s = np.cos(pose[2]), np.sin(pose[2])
    p_dot = np.array([[c, -d * s], [s, d * c]])  # p_dot @ u is the velocity of p
    dh_dp_obstacles = 2 * (lookahead_point(pose, d) - field.centers)
    dh_dp_walls = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    return np.concatenate([dh_dp_obstacles, dh_dp_walls]) @ p_dot
