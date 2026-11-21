from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class SolverResult:
    """Normalized output from any MPC solver backend.

    Attributes populated by every backend's solve() call.
    """

    accel_cmd: float = 0.0          # [m/s²]  first optimal input
    steering_cmd: float = 0.0       # [rad]   first optimal input
    velocity_cmd: float = 0.0       # [m/s]   k+1 predicted velocity (sent to VESC as speed)
    jerk_cmd: Optional[float] = None
    steering_rate_cmd: Optional[float] = None
    u_sequence: np.ndarray = field(default_factory=lambda: np.zeros((2, 1)))   # (nu, N)
    x_sequence: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))   # (nx, N+1)
    u_prev: np.ndarray = field(default_factory=lambda: np.zeros(2))            # (nu,) for warm-start
    is_optimal: bool = False
    solve_time: float = 0.0
    status: str = 'uninitialized'
    error: Optional[str] = None     # post-solve exception message (None when no error)
    requires_immediate_stop: bool = False  # unsafe iterate; never bridge with last command


#: Fraction of the acceleration limits a plan must at least use to bring an
#: out-of-box speed back inside the speed box (see ``speed_box_envelope``).
SPEED_RECOVERY_FRACTION = 0.5


def _envelope(v0, vel_bound, v_brake, v_push, fraction):
    """Speed box that demands ``fraction`` of the reachable change toward ``vel_bound``."""
    lo, hi = float(vel_bound[0]), float(vel_bound[1])
    ub = np.maximum(hi, v_brake + (1.0 - fraction) * np.maximum(0.0, v0 - v_brake))
    lb = np.minimum(lo, v_push - (1.0 - fraction) * np.maximum(0.0, v_push - v0))
    return lb, ub


def speed_box_envelope(v0, vel_bound, acc_bound, dt, n_stages,
                       fraction=SPEED_RECOVERY_FRACTION, jerk_bound=None, a_prev=0.0,
                       stage0_acc_bound=None):
    """Per-stage speed box for stages ``k = 0..n_stages-1`` that a plan from ``v0`` can meet.

    After a live ``max_speed`` drop below the measured speed ``v0`` the true box is
    unreachable at stage 1 (a drop from 1.4 to 1.0 m/s at -3 m/s^2 and 0.05 s gave acados
    status 4). Widening the box to contain ``v0`` at every stage is feasible but lets
    the plan hold ``v0`` indefinitely: measured in closed loop, a drop from 0.73 to
    0.25 m/s left the plan parked at ~0.41 m/s with zero acceleration, because the box
    never tightens while the speed does not fall. Instead, with ``v_brake[k]`` the
    hardest braking the input limits allow, the upper bound at stage k is

        max(hi, v_brake[k] + (1 - fraction) * max(0, v0 - v_brake[k]))

    i.e. the plan must shed at least ``fraction`` of the speed it could shed. The
    braking trajectory itself always satisfies it, and the plan is forced inside the
    true box in bounded time. Without a jerk bound ``v_brake[k] = v0 - |a_min| k dt``,
    so the bound is ``max(hi, v0 - fraction |a_min| k dt)``. With a hard jerk bound the
    deceleration ramps from ``a_prev`` and the envelope follows, so it stays reachable.
    The lower bound mirrors it with ``a_max`` for a speed below ``lo`` (e.g. reversing
    faster than a raised ``min_speed``). Whenever braking can hold the box, both reduce
    to ``(lo, hi)``.

    :param v0: measured speed [m/s].
    :param vel_bound: ``(lo, hi)`` speed box [m/s].
    :param acc_bound: finite ``(a_min, a_max)`` acceleration box [m/s^2], a_min <= 0.
    :param dt: stage spacing of the OCP grid [s] (not necessarily the control period).
    :param n_stages: number of stages to return, starting at stage 0.
    :param fraction: share of the reachable speed change the envelope demands, in (0, 1).
    :param jerk_bound: ``(j_min, j_max)`` hard bound on the input change per second
        [m/s^3], or None when the acceleration rate is free (or only softly bounded).
    :param a_prev: acceleration applied on the previous tick [m/s^2]; used only with
        ``jerk_bound``.
    :param stage0_acc_bound: ``(lo, hi)`` acceleration box of stage 0 alone, when it is
        narrower than ``acc_bound`` (a per-tick slew bound around the last command).
    :return: ``(lb, ub)`` arrays of length ``n_stages``.
    """
    a_min, a_max = float(acc_bound[0]), float(acc_bound[1])
    v0, dt = float(v0), float(dt)
    steps = np.arange(1, n_stages, dtype=float)

    def _extreme(a_limit, jerk):
        # Speed under the hardest push toward a_limit: a_i for stages i = 0..n-2.
        if jerk is None or not np.isfinite(jerk):
            accel = np.full(steps.size, a_limit)
        else:
            accel = np.clip(a_prev + jerk * dt * steps, a_min, a_max)
        if stage0_acc_bound is not None and accel.size:
            accel[0] = np.clip(accel[0], *map(float, stage0_acc_bound))
        return v0 + dt * np.concatenate(([0.0], np.cumsum(accel)))

    j_min, j_max = (None, None) if jerk_bound is None else jerk_bound
    return _envelope(v0, vel_bound, _extreme(a_min, j_min), _extreme(a_max, j_max),
                     fraction)


def speed_box_envelope_at(v0, vel_bound, acc_bound, times, fraction=SPEED_RECOVERY_FRACTION):
    """``speed_box_envelope`` at arbitrary times ``t >= 0`` after ``v0`` (no rate bound).

    For a discretization that bounds the speed between grid points (collocation), each
    point must take the envelope at its own time: the envelope of the interval's end
    would cut points early in the interval that no admissible deceleration reaches,
    and the envelope of its start lets the plan coast through the first interval.

    :return: ``(lb, ub)`` arrays shaped like ``times``.
    """
    v0, t = float(v0), np.asarray(times, dtype=float)
    return _envelope(v0, vel_bound, v0 + float(acc_bound[0]) * t,
                     v0 + float(acc_bound[1]) * t, fraction)


class BaseSolver(ABC):
    """Abstract interface that every MPC backend adapter must implement."""

    # Set True by adapters that implement _apply_bounds.
    supports_runtime_bounds = False

    def initialize(self, x0: np.ndarray) -> None:
        """One-time warm-start after the first odometry message. Default: no-op."""

    def set_weights(self, Q: np.ndarray, R: np.ndarray,
                    Rd: np.ndarray, Qf: np.ndarray) -> None:
        """Update cost weight matrices between solves. Default: no-op."""

    def set_bounds(self, vel_bound, acc_bound, delta_bound) -> bool:
        """Request new speed [m/s], acceleration [m/s^2] and steering [rad] boxes.

        Each argument is a ``(lower, upper)`` pair. The request is only recorded here;
        ``_sync_bounds`` applies it at the start of the next ``solve()``. The parameter
        callback runs on a different executor thread from the control loop, and a
        solver's bound storage must not change while a solve is reading it.

        Returns False when the backend cannot change its bounds without a rebuild.
        """
        if not self.supports_runtime_bounds:
            return False
        self._requested_bounds = (
            (float(vel_bound[0]), float(vel_bound[1])),
            (float(acc_bound[0]), float(acc_bound[1])),
            (float(delta_bound[0]), float(delta_bound[1])))
        return True

    def _sync_bounds(self) -> None:
        """Apply the latest ``set_bounds`` request; call at the top of ``solve()``.

        Compares by identity instead of clearing the request, so a ``set_bounds`` that
        lands between the read and the apply is picked up on the next solve rather
        than lost.
        """
        requested = getattr(self, '_requested_bounds', None)
        if requested is not None and requested is not getattr(self, '_applied_bounds', None):
            self._apply_bounds(*requested)
            self._applied_bounds = requested

    def _apply_bounds(self, vel_bound, acc_bound, delta_bound) -> None:
        """Write the boxes into the solver. Called only from ``_sync_bounds``."""
        raise NotImplementedError

    @abstractmethod
    def solve(self, x0: np.ndarray, xref: np.ndarray,
              u_prev: np.ndarray) -> SolverResult:
        """
        Run one MPC step.

        Parameters
        ----------
        x0   : shape (nx,)   — current state [x, y, vel, psi]
        xref : shape (nx, N+1) — reference trajectory
        u_prev : shape (nu,) — previous applied input [acc, delta] (rad for steering)

        Returns
        -------
        SolverResult
        """

    @property
    @abstractmethod
    def nx(self) -> int:
        """Number of states (4: x, y, vel, psi)."""

    @property
    @abstractmethod
    def nu(self) -> int:
        """Number of inputs (2: acc, delta)."""
