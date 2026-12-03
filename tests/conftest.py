"""Known test fields and a fake sensor shared by the tests."""

import numpy as np
import pytest

from safe_nav.config import load_config


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def make_field(cfg):
    """make_field([(x, y, r), ...], start=..., goal=...) -> Field with exactly these obstacles."""
    from safe_nav.envs.field import Field

    def _make(obstacles=(), start=cfg.field.start, goal=cfg.field.goal):
        obs = np.asarray(obstacles, dtype=float).reshape(-1, 3)
        return Field(
            size=cfg.field.size,
            start=np.array(start, float),
            goal=np.array(goal, float),
            centers=obs[:, :2],
            radii=obs[:, 2],
        )

    return _make


class FakeSensor:
    """Returns the readings it was given, whatever the robot's surroundings."""

    def __init__(self, distances, bearings):
        self.distances = np.asarray(distances, float)
        self.bearings = np.asarray(bearings, float)

    def measure(self, pose, field, rng):
        from safe_nav.envs.range_sensor import SensorReading

        return SensorReading(self.distances.copy(), self.bearings.copy())


@pytest.fixture
def fake_sensor():
    """The FakeSensor class: fake_sensor([0.5, ...], [0.0, ...])."""
    return FakeSensor
