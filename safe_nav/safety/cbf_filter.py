"""CBF-QP safety filter: the smallest change to the input that keeps the robot in the safe set."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import quadprog

from safe_nav.config import CBFConfig, RobotConfig
from safe_nav.envs.field import Field
from safe_nav.safety.barrier import barrier_gradients, barrier_values

INTERVENTION_TOL = 1e-6  # changes smaller than this are solver round-off
H_ROUND_OFF = 1e-9  # |h| below this counts as h = 0 (a robot at rest on the boundary can have h = -1e-16)


@dataclass
class FilterResult:
    u: np.ndarray
    feasible: bool
    intervened: bool  # the filter changed u_rl by more than clipping it to the input limits
    min_h: float
    solve_time: float  # whole filter call [s]


class CBFFilter:
    """Solves min (u - u_rl)^T W (u - u_rl)  s.t.  Lg_h u >= -alpha h  and the input limits.

    cost "lookahead": W = diag(1, d^2), so the cost is the squared change in the velocity of p.
    cost "input":     W = I. It weighs 1 rad/s like 1 m/s although omega moves p only d metres per rad,
                      so the filter brakes rather than turns and the robot easily gets stuck.
    W changes which safe input is chosen, not which inputs are safe.
    """

    def __init__(self, robot: RobotConfig, cbf: CBFConfig):
        self.robot = robot
        self.cbf = cbf
        self.u_min = np.array([robot.v_min, -robot.omega_max])
        self.u_max = np.array([robot.v_max, robot.omega_max])
        omega_weights = {"lookahead": robot.lookahead**2, "input": 1.0}
        if cbf.cost not in omega_weights:
            raise ValueError(f"unknown cbf.cost {cbf.cost!r}, expected one of {list(omega_weights)}")
        self.W = np.diag([1.0, omega_weights[cbf.cost]])

    def filter(self, pose: np.ndarray, u_rl: np.ndarray, field: Field) -> FilterResult:
        start = perf_counter()
        u_rl = np.asarray(u_rl, dtype=float)
        h = barrier_values(pose, field, self.robot, self.cbf.margin)
        Lg_h = barrier_gradients(pose, field, self.robot)
        h_qp = np.where(np.abs(h) < H_ROUND_OFF, 0.0, h)

        # All constraints as A u >= b: barriers, lower limits, upper limits.
        A = np.concatenate([Lg_h, np.eye(2), -np.eye(2)])
        b = np.concatenate([-self.cbf.alpha * h_qp, self.u_min, -self.u_max])
        u, feasible = self._solve(u_rl, A, b)

        u = np.clip(u, self.u_min, self.u_max)
        change = np.abs(u - np.clip(u_rl, self.u_min, self.u_max)).max()
        return FilterResult(
            u=u,
            feasible=feasible,
            intervened=bool(change > INTERVENTION_TOL),
            min_h=float(h.min()),
            solve_time=perf_counter() - start,
        )

    def _solve(self, u_rl: np.ndarray, A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, bool]:
        """Cheapest u with A u >= b, or a stop if no such u exists.

        With all h >= 0 the stop u = 0 is itself feasible (b <= 0), so infeasibility needs some h < 0.
        If u = 0 is the ONLY feasible input, quadprog can report "no solution" because of round-off;
        the stop is then the correct solution and counts as feasible.
        """
        try:
            return quadprog.solve_qp(self.W, self.W @ u_rl, A.T, b)[0], True
        except ValueError as error:
            if "no solution" not in str(error):
                raise
            return np.zeros(2), bool((b <= 0).all())
