"""Proportional go-to-goal controller that ignores obstacles."""

from __future__ import annotations

import numpy as np

from safe_nav.config import RobotConfig
from safe_nav.envs.unicycle import wrap_angle


class PController:
    def __init__(self, robot: RobotConfig, k_v: float = 1.0, k_omega: float = 2.0):
        self.robot = robot
        self.k_v = k_v
        self.k_omega = k_omega

    def act(self, pose: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Turn towards the goal; drive forward only while roughly facing it."""
        dx, dy = goal[0] - pose[0], goal[1] - pose[1]
        error = wrap_angle(np.arctan2(dy, dx) - pose[2])
        v = self.k_v * np.hypot(dx, dy) * max(0.0, np.cos(error))
        omega = self.k_omega * error
        return np.array([
            np.clip(v, self.robot.v_min, self.robot.v_max),
            np.clip(omega, -self.robot.omega_max, self.robot.omega_max),
        ])
