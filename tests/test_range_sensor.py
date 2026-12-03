from dataclasses import replace

import numpy as np
import pytest

from safe_nav.envs.range_sensor import RangeSensor


@pytest.fixture
def measure(cfg):
    """measure(pose, field, seed=0, **sensor config changes) -> SensorReading"""

    def _measure(pose, field, seed=0, **changes):
        sensor = RangeSensor(replace(cfg.sensor, **changes))
        return sensor.measure(np.array(pose, float), field, np.random.default_rng(seed))

    return _measure


def test_obstacle_straight_ahead(cfg, make_field, measure):
    reading = measure((2, 5, 0), make_field([(5, 5, 1)]))
    k, max_range = cfg.sensor.n_nearest, cfg.sensor.max_range
    np.testing.assert_allclose(reading.distances, [2.0] + [max_range] * (k - 1))
    np.testing.assert_allclose(reading.bearings, np.zeros(k), atol=1e-12)


@pytest.mark.parametrize(
    "heading, bearing", [(np.pi / 2, -np.pi / 2), (-np.pi / 2, np.pi / 2), (0.3, -0.3), (-np.pi, -np.pi)]
)
def test_bearing_rotates_with_heading(make_field, measure, heading, bearing):
    reading = measure((2, 5, heading), make_field([(5, 5, 1)]))
    assert reading.distances[0] == pytest.approx(2.0)
    assert reading.bearings[0] == pytest.approx(bearing)


def test_bearing_is_wrapped(make_field, measure):
    # Obstacle in direction 3/4 pi, robot heading -3/4 pi: the difference 3/2 pi wraps to -pi/2.
    reading = measure((5, 5, -0.75 * np.pi), make_field([(3, 7, 0.5)]))
    assert reading.bearings[0] == pytest.approx(-np.pi / 2)


def test_nearest_surfaces_first_and_only_k(make_field, measure):
    # Surface distances 2.5, 1, 1.6 and 3. The second is nearest although the third has a nearer centre.
    field = make_field([(8, 5, 0.5), (5, 7, 1.0), (3.1, 5, 0.3), (5, 1.5, 0.5)])
    reading = measure((5, 5, 0.1), field, n_nearest=3)
    np.testing.assert_allclose(reading.distances, [1.0, 1.6, 2.5])
    np.testing.assert_allclose(reading.bearings, [np.pi / 2 - 0.1, np.pi - 0.1, -0.1], atol=1e-12)


def test_out_of_range_and_empty_field(cfg, make_field, measure):
    for field in (make_field([(9, 9, 0.5)]), make_field()):
        reading = measure((1, 1, 0.3), field)
        np.testing.assert_array_equal(reading.distances, np.full(cfg.sensor.n_nearest, cfg.sensor.max_range))
        np.testing.assert_array_equal(reading.bearings, np.zeros(cfg.sensor.n_nearest))


def test_distance_inside_obstacle_is_zero(make_field, measure):
    assert measure((5, 5.5, 0), make_field([(5, 5, 1)])).distances[0] == 0.0


def test_noise_on_distance_only(cfg, make_field, measure):
    field = make_field([(5, 5, 1)])
    readings = [measure((2, 5, 0.3), field, seed=s, noise_std=0.1) for s in range(2000)]
    distances = np.array([r.distances[0] for r in readings])
    assert distances.mean() == pytest.approx(2.0, abs=0.01)
    assert distances.std() == pytest.approx(0.1, rel=0.1)
    for r in readings:
        assert r.bearings[0] == pytest.approx(-0.3)
        assert np.all(r.distances[1:] == cfg.sensor.max_range)  # no noise on empty slots


def test_noisy_readings_stay_valid(cfg, make_field, measure):
    max_range = cfg.sensor.max_range
    field = make_field([(2.5, 5, 0.4), (7.4, 5, 0.5)])  # one very close, one just in range
    for seed in range(300):
        r = measure((2, 5, 0.3), field, seed=seed, noise_std=0.5)
        assert np.all((r.distances >= 0) & (r.distances <= max_range))
        assert np.all(np.diff(r.distances) >= 0)
        assert np.all(r.bearings[r.distances == max_range] == 0)
