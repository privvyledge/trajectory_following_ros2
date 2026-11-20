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
