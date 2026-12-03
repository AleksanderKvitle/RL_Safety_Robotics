"""Unicycle kinematics: x' = v cos(theta), y' = v sin(theta), theta' = omega."""

import math

import numpy as np


def wrap_angle(a):
    """Wrap an angle (scalar or array) to [-pi, pi)."""
    wrapped = (a + math.pi) % (2 * math.pi) - math.pi
    # Round-off in the modulo can give exactly +pi, which belongs to -pi.
    return wrapped - 2 * math.pi * (wrapped >= math.pi)


def step_unicycle(pose, u, dt):
    """Exact pose after applying the constant input u = (v, omega) for dt seconds.

    The robot drives along a circular arc. The chord of that arc has length
    v*dt * sin(a)/a and direction theta + a, where a = omega*dt/2 is half the turn.
    """
    x, y, theta = pose
    v, omega = u
    half_turn = 0.5 * omega * dt
    # sin(a)/a -> 1 when a -> 0 (straight line)
    ratio = math.sin(half_turn) / half_turn if abs(half_turn) > 1e-9 else 1.0
    chord = v * dt * ratio
    return np.array(
        [
            x + chord * math.cos(theta + half_turn),
            y + chord * math.sin(theta + half_turn),
            wrap_angle(theta + omega * dt),
        ]
    )
