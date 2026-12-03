"""Simulated range sensor: distance and bearing to the nearest obstacles."""

from dataclasses import dataclass

import numpy as np

from safe_nav.config import SensorConfig
from safe_nav.envs.unicycle import wrap_angle


@dataclass
class SensorReading:
    distances: np.ndarray  # (K,), robot centre to obstacle surface, nearest first
    bearings: np.ndarray  # (K,), to the obstacle centre in the robot frame, [-pi, pi)


class RangeSensor:
    def __init__(self, cfg: SensorConfig):
        self.cfg = cfg

    def measure(self, pose, field, rng) -> SensorReading:
        """Measure the n_nearest obstacles. Slots without an obstacle read (max_range, 0)."""
        cfg = self.cfg
        dx = field.centers[:, 0] - pose[0]
        dy = field.centers[:, 1] - pose[1]
        measured = np.hypot(dx, dy) - field.radii
        in_range = measured < cfg.max_range
        if cfg.noise_std > 0:
            measured = measured + rng.normal(0.0, cfg.noise_std, size=len(measured))
            in_range &= measured < cfg.max_range

        # Nearest first; obstacles that are not seen are sorted last and cut off.
        order = np.argsort(np.where(in_range, measured, np.inf))
        seen = order[: min(cfg.n_nearest, np.count_nonzero(in_range))]

        distances = np.full(cfg.n_nearest, cfg.max_range)
        bearings = np.zeros(cfg.n_nearest)
        distances[: len(seen)] = np.maximum(measured[seen], 0.0)
        bearings[: len(seen)] = wrap_angle(np.arctan2(dy[seen], dx[seen]) - pose[2])
        return SensorReading(distances, bearings)
