from dataclasses import replace

import numpy as np
import pytest

from safe_nav.envs.field import random_field


def test_random_fields_satisfy_all_constraints(cfg):
    f = cfg.field
    counts = set()
    for seed in range(300):
        field = random_field(f, np.random.default_rng(seed))
        c, r = field.centers, field.radii
        n = len(r)
        counts.add(n)
        assert c.shape == (n, 2)
        assert np.all((r >= f.obstacle_radius[0]) & (r <= f.obstacle_radius[1]))
        assert np.all(c - r[:, None] >= 0) and np.all(c + r[:, None] <= f.size)
        for point in (f.start, f.goal):
            assert np.all(np.linalg.norm(c - point, axis=1) - r >= f.start_goal_clearance - 1e-12)
        for i in range(n):
            for j in range(i):
                assert np.linalg.norm(c[i] - c[j]) - r[i] - r[j] >= f.obstacle_gap - 1e-12
    assert counts == set(range(f.n_obstacles[0], f.n_obstacles[1] + 1))


def test_same_seed_same_field_other_seed_other_field(cfg):
    a, b, c = (random_field(cfg.field, np.random.default_rng(s)) for s in (7, 7, 8))
    np.testing.assert_array_equal(a.centers, b.centers)
    np.testing.assert_array_equal(a.radii, b.radii)
    assert not np.array_equal(a.centers, c.centers)


def test_zero_obstacles(cfg):
    field = random_field(replace(cfg.field, n_obstacles=(0, 0)), np.random.default_rng(0))
    assert field.centers.shape == (0, 2) and field.radii.shape == (0,)
    assert field.clearance([5.0, 5.0], 0.2) == pytest.approx(field.size / 2 - 0.2)


def test_impossible_config_raises_instead_of_looping(cfg):
    impossible = replace(cfg.field, start_goal_clearance=2 * cfg.field.size)
    with pytest.raises(RuntimeError):
        random_field(impossible, np.random.default_rng(0))


@pytest.mark.parametrize(
    "position, clearance, kind",
    [
        ((3.0, 5.0), 0.8, None),  # 2 m to the first centre
        ((7.0, 5.0), 0.3, None),  # the second obstacle is nearer
        ((3.9, 5.0), -0.1, "obstacle"),
        ((5.0, 5.0), -1.2, "obstacle"),
        ((0.5, 5.0), 0.3, None),
        ((0.1, 5.0), -0.1, "wall"),
        ((9.9, 5.0), -0.1, "wall"),
        ((5.0, 0.1), -0.1, "wall"),
        ((5.0, 9.9), -0.1, "wall"),
        ((-1.0, 5.0), -1.2, "wall"),  # outside the area
    ],
)
def test_clearance_and_collision_type(make_field, position, clearance, kind):
    field = make_field([(5, 5, 1), (8, 5, 0.5)])
    assert field.clearance(position, 0.2) == pytest.approx(clearance)
    assert field.collision_type(position, 0.2) == kind
