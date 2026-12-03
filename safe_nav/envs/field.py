"""Square area with circular obstacles, a start and a goal."""

from dataclasses import dataclass

import numpy as np

from safe_nav.config import FieldConfig

# Limits on the rejection sampling (algorithm details, not experiment parameters).
TRIES_PER_OBSTACLE = 100
MAX_LAYOUTS = 1000


@dataclass
class Field:
    size: float
    start: np.ndarray  # (2,)
    goal: np.ndarray  # (2,)
    centers: np.ndarray  # (N, 2)
    radii: np.ndarray  # (N,)

    def _clearances(self, position, robot_radius):
        """Signed distance from the robot body to the nearest obstacle and to the nearest wall."""
        x, y = position
        wall = min(x, y, self.size - x, self.size - y) - robot_radius
        if len(self.radii) == 0:
            return np.inf, float(wall)
        distances = np.hypot(self.centers[:, 0] - x, self.centers[:, 1] - y) - self.radii
        return float(distances.min() - robot_radius), float(wall)

    def clearance(self, position, robot_radius) -> float:
        """Signed distance from the robot body to the nearest obstacle or wall (negative = collision)."""
        return min(self._clearances(position, robot_radius))

    def collision_type(self, position, robot_radius) -> str | None:
        """What the robot has collided with: "obstacle", "wall" or None. The deepest overlap wins."""
        obstacle, wall = self._clearances(position, robot_radius)
        if min(obstacle, wall) >= 0:
            return None
        return "obstacle" if obstacle <= wall else "wall"


def random_field(cfg: FieldConfig, rng: np.random.Generator) -> Field:
    """Random obstacles that respect the clearance to start/goal and the gap between obstacles.

    The number of obstacles is drawn once, so restarting a stuck layout does not favour few obstacles.
    """
    start, goal = np.array(cfg.start, dtype=float), np.array(cfg.goal, dtype=float)
    n = int(rng.integers(cfg.n_obstacles[0], cfg.n_obstacles[1], endpoint=True))
    for _ in range(MAX_LAYOUTS):
        layout = _try_layout(cfg, n, start, goal, rng)
        if layout is not None:
            centers, radii = layout
            return Field(cfg.size, start, goal, centers, radii)
    raise RuntimeError(f"Could not place {n} obstacles; the field config is too crowded")


def _try_layout(cfg, n, start, goal, rng):
    """Place n obstacles one by one. Returns (centers, radii), or None if one does not fit."""
    centers, radii = np.zeros((n, 2)), np.zeros(n)
    for i in range(n):
        for _ in range(TRIES_PER_OBSTACLE):
            r = rng.uniform(*cfg.obstacle_radius)
            c = rng.uniform(r, cfg.size - r, size=2)
            clear_of_ends = min(_distance(c, start), _distance(c, goal)) - r >= cfg.start_goal_clearance
            gaps = np.hypot(centers[:i, 0] - c[0], centers[:i, 1] - c[1]) - radii[:i] - r
            if clear_of_ends and np.all(gaps >= cfg.obstacle_gap):
                centers[i], radii[i] = c, r
                break
        else:
            return None
    return centers, radii


def _distance(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))
