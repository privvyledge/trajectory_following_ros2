import ctypes
import hashlib
import logging
import os
import sys
import tempfile
import time
from typing import Optional

try:
    # For flushing the C runtime's stdio buffers: the generated acados C code
    # printf()s, and when stdout is a file/pipe those messages sit in the C buffer —
    # they must be flushed while the fds still point at /dev/null or the "silenced"
    # output simply appears after the redirect window closes.
    _libc = ctypes.CDLL(None)
except OSError:  # non-POSIX fallback: silencing degrades gracefully
    _libc = None

import numpy as np

import rclpy
from rclpy.executors import ExternalShutdownException
from ament_index_python.packages import get_package_share_directory

from trajectory_following_ros2.base_tracker import BaseTrajectoryTracker, _make_executor
from trajectory_following_ros2.backends.base_solver import (
    BaseSolver, SolverResult, speed_box_envelope)
from trajectory_following_ros2.acados.acados_settings import acados_settings
from trajectory_following_ros2.utils.mpc_weight_utils import weight_matrix, weight_param_vector


def minimum_obstacle_clearance(x_sequence: np.ndarray,
                               obstacle_states: Optional[np.ndarray],
                               num_obstacles: int,
                               ego_radius: float,
                               safe_distance: float,
                               ego_disc_offsets: np.ndarray) -> float:
    """Return the minimum predicted disc-to-keep-out clearance over the horizon."""
    if num_obstacles <= 0 or obstacle_states is None:
        return float('inf')
    states = np.asarray(x_sequence, dtype=float)
    obstacles = np.asarray(obstacle_states, dtype=float).reshape(
        num_obstacles, 3, states.shape[1])
    offsets = np.asarray(ego_disc_offsets, dtype=float).reshape(-1, 1)
    disc_x = states[0][None, :] + offsets * np.cos(states[3])[None, :]
    disc_y = states[1][None, :] + offsets * np.sin(states[3])[None, :]
    dx = disc_x[:, None, :] - obstacles[None, :, 0, :]
    dy = disc_y[:, None, :] - obstacles[None, :, 1, :]
    keepout = ego_radius + safe_distance + obstacles[None, :, 2, :]
    return float(np.min(np.hypot(dx, dy) - keepout))


def is_unsafe_obstacle_iterate(physical_clearance: float,
                               stage0_physical_clearance: float) -> bool:
    """True when an iterate predicting physical overlap must be rejected.

    Exception — recovery: when stage 0 (the measured vehicle pose) is itself in
    physical overlap, no plan can be overlap-free and rejecting everything
    deadlocks the vehicle in contact, including the solver's own reverse-escape
    proposal. An iterate whose worst predicted clearance does not go deeper than
    where the vehicle already is stays acceptable; plans that press further in
    are still rejected.
    """
    if physical_clearance >= -1e-3:
        return False
    return not (stage0_physical_clearance < -1e-3
                and physical_clearance >= stage0_physical_clearance - 1e-3)


class AcadosSolverAdapter(BaseSolver):
    """Wraps the acados OCP solver to conform to BaseSolver."""

    def __init__(self, controller, horizon: int, wheelbase: float,
                 stage_cost_type: str = 'NONLINEAR_LS',
                 terminal_cost_type: str = 'NONLINEAR_LS',
                 num_obstacles: int = 0, ego_radius: float = 1.0,
                 safe_distance: float = 0.0,
                 ego_disc_offsets: Optional[np.ndarray] = None,
                 has_weight_params: bool = False,
                 Q: Optional[np.ndarray] = None,
                 R: Optional[np.ndarray] = None,
                 Qe: Optional[np.ndarray] = None,
                 Rd: Optional[np.ndarray] = None,
                 dt: float = 0.05,
                 ocp_dt: Optional[float] = None,
                 u_min: Optional[np.ndarray] = None,
                 u_max: Optional[np.ndarray] = None,
                 vel_bound: Optional[tuple] = None,
                 rate_max: Optional[np.ndarray] = None,
                 failure_dump_file: str = '',
                 solver_config_file: str = '',
                 suppress_solver_output: bool = True,
                 logger=None):
        self._controller = controller
        self._ros_logger = logger
        self._horizon = horizon
        self._wheelbase = wheelbase
        self._stage_cost_type = stage_cost_type
        self._terminal_cost_type = terminal_cost_type
        self._num_obstacles = num_obstacles
        self._ego_radius = ego_radius
        self._safe_distance = float(safe_distance)
        self._ego_disc_offsets = np.asarray(
            ego_disc_offsets if ego_disc_offsets is not None else [0.0], dtype=float)
        self._obstacle_states: Optional[np.ndarray] = None  # (3*n_obs, N+1)
        self._has_weight_params = has_weight_params
        # Input-rate (slew) bound applied to stage 0 each tick; None disables it.
        # rate_max is [max_jerk (m/s^3), max_steer_rate (rad/s)]; see
        # _apply_input_rate_bound.
        self._dt = float(dt)
        # The OCP grid step (prediction_time / N), which need not equal the control
        # period ``dt``; the speed envelope is built on this grid.
        self._ocp_dt = float(dt if ocp_dt is None else ocp_dt)
        self._u_min = (np.asarray(u_min, dtype=float) if u_min is not None
                       else np.array([-np.inf, -np.inf]))
        self._u_max = (np.asarray(u_max, dtype=float) if u_max is not None
                       else np.array([np.inf, np.inf]))
        self._rate_max = np.asarray(rate_max, dtype=float) if rate_max is not None else None
        # The generated speed box, rewritten per solve by _apply_speed_box; None leaves
        # the generated box alone.
        self._vel_bound = (None if vel_bound is None
                           else (float(vel_bound[0]), float(vel_bound[1])))
        self._vel_box_applied = None
        self._failure_dump_file = os.path.expanduser(str(failure_dump_file).strip())
        if self._failure_dump_file and not self._failure_dump_file.endswith('.npz'):
            self._failure_dump_file += '.npz'
        self._failure_dump_attempted = False
        self._failure_dump_written = False
        self._solver_config_file = os.path.abspath(
            os.path.expanduser(str(solver_config_file).strip())
        ) if solver_config_file else ''
        self._stage0_lbu = self._u_min.copy()
        self._stage0_ubu = self._u_max.copy()
        # Slow-solve diagnostics: any solve above 80% of the tick budget gets its SQP
        # statistics logged (throttled), failure or not — an optimal 1 s solve breaks
        # real time just as surely as a failed one.
        self._slow_solve_threshold = 0.8 * self._dt
        self._slow_solve_count = 0
        self._slow_solve_worst = 0.0
        self._slow_solve_last_log = 0.0
        # The generated acados C code printf()s directly (e.g. 'ocp_nlp_sqp: maximum
        # iterations reached' on every budget-limited solve), bypassing Python logging
        # entirely — at an on-path obstacle that is 90+ identical lines. When
        # suppressed, fds 1/2 are pointed at /dev/null for the duration of the C solve
        # call only; the throttled status-2 summary in solve() keeps the condition
        # diagnosable.
        self._devnull_fd = os.open(os.devnull, os.O_WRONLY) if suppress_solver_output else None
        self._budget_limited_count = 0
        self._budget_limited_last_log = 0.0
        if has_weight_params:
            self.set_weights(np.ones(4) if Q is None else Q, np.ones(2) if R is None else R,
                             np.ones(2) if Rd is None else Rd, np.ones(4) if Qe is None else Qe)

    def update_obstacles(self, obstacle_states: np.ndarray) -> None:
        self._obstacle_states = obstacle_states

    def set_weights(self, Q: np.ndarray, R: np.ndarray,
                    Rd: np.ndarray, Qf: np.ndarray) -> None:
        """Validate and store full weight matrices (EXTERNAL cost parameters).

        Accepts the forms ``mpc_weight_utils.weight_matrix`` does. The LS cost types bake
        ``W = blkdiag(Q, R)`` into the generated solver, so this has no effect there.
        """
        if self._has_weight_params:
            self._Q = weight_matrix(Q, 4, 'Q')[0]
            self._R = weight_matrix(R, 2, 'R')[0]
            self._Rd = weight_matrix(Rd, 2, 'Rd')[0]
            self._Qe = weight_matrix(Qf, 4, 'Qf')[0]
            self._weight_params = np.concatenate([
                weight_param_vector(self._Q), weight_param_vector(self._R),
                weight_param_vector(self._Qe), weight_param_vector(self._Rd)])

    supports_runtime_bounds = True

    def _apply_bounds(self, vel_bound, acc_bound, delta_bound) -> None:
        """Override the generated box bounds per stage, as the stage-0 rate bound does.

        The OCP box-bounds the inputs at stages 0..N-1 (``idxbu``), written here, and
        the speed at stages 1..N-1 (``idxbx``), written by ``_apply_speed_box`` on every
        solve. ``reset()`` clears only the iterate, so these survive the
        failure-recovery path.
        """
        self._u_min = np.array([acc_bound[0], delta_bound[0]], dtype=float)
        self._u_max = np.array([acc_bound[1], delta_bound[1]], dtype=float)
        for k in range(self._horizon):
            self._controller.constraints_set(k, 'lbu', self._u_min)
            self._controller.constraints_set(k, 'ubu', self._u_max)
        self._stage0_lbu = self._u_min.copy()
        self._stage0_ubu = self._u_max.copy()
        self._vel_bound = (float(vel_bound[0]), float(vel_bound[1]))
        self._vel_box_applied = None

    def _apply_speed_box(self, v0: float) -> None:
        """Write the stage 1..N-1 speed box as a braking envelope from ``v0``.

        Stage 0 is the x0 equality and the terminal stage has no state box. When the
        measured speed is outside the box (a live ``max_speed`` drop), the per-stage
        bounds come from ``speed_box_envelope``: reachable at every stage, and tight
        enough that the plan must actually slow down (see that function for the
        measurements behind both halves).
        """
        if self._vel_bound is None:
            return
        # An infinite input box here means "not given", not "unbounded": the generated
        # OCP still has its own, so fall back to containing v0 at every stage. Stage 0
        # can brake only as far as this tick's slew box allows (_apply_input_rate_bound
        # runs first).
        acc = tuple(a if np.isfinite(a) else 0.0 for a in (self._u_min[0], self._u_max[0]))
        stage0 = tuple(float(np.clip(a, *acc)) for a in
                       (self._stage0_lbu[0], self._stage0_ubu[0]))
        lb, ub = speed_box_envelope(v0, self._vel_bound, acc, self._ocp_dt, self._horizon,
                                    stage0_acc_bound=stage0)
        box = (tuple(lb[1:]), tuple(ub[1:]))
        if box == self._vel_box_applied:
            return
        for k in range(1, self._horizon):
            self._controller.constraints_set(k, 'lbx', np.array([lb[k]]))
            self._controller.constraints_set(k, 'ubx', np.array([ub[k]]))
        self._vel_box_applied = box

    def _obs_params(self, k: int) -> list:
        """Return the obstacle portion of the p vector for stage k."""
        if self._obstacle_states is not None:
            return [*self._obstacle_states[:, k], self._ego_radius]
        return [*([1000.0, 1000.0, 1.0] * self._num_obstacles), self._ego_radius]

    def _apply_input_rate_bound(self, u_prev: np.ndarray) -> None:
        """Bound the applied command's slew: ``|u0 - u_prev| <= rate_max * dt``.

        Implemented as a per-tick tightening of the stage-0 input box rather than as a
        generated constraint, because the OCP already box-bounds both inputs at every
        stage (``idxbu``) and acados lets those bounds be overridden per stage at
        runtime — the same mechanism the initial state uses just above. Nothing is
        generated, so this needs no re-codegen and no particular acados version.

        Stage 0 only: ``u_prev`` is the single command applied on the previous tick, so
        a rate bound is physically meaningful only for ``u0``, the command that reaches
        the actuator this tick. Interior-stage rate stays shaped by the ``Rd`` cost (a
        true per-stage rate bound would need the inputs augmented into the state).

        The bound is hard rather than slacked, and cannot make the QP infeasible:
        ``u_prev`` is clipped into the input box first, so the intersection of
        ``[u_prev - r, u_prev + r]`` with the box always contains ``u_prev`` and is
        therefore non-empty.
        """
        self._stage0_lbu = self._u_min.copy()
        self._stage0_ubu = self._u_max.copy()
        if self._rate_max is None:
            return
        u_prev = np.clip(np.asarray(u_prev, dtype=float).flatten(),
                         self._u_min, self._u_max)
        step = self._rate_max * self._dt
        self._stage0_lbu = np.maximum(self._u_min, u_prev - step)
        self._stage0_ubu = np.minimum(self._u_max, u_prev + step)
        self._controller.constraints_set(
            0, 'lbu', self._stage0_lbu)
        self._controller.constraints_set(
            0, 'ubu', self._stage0_ubu)

    def _solve_raw(self):
        """Run the C solve, silencing the solver's own fd-level prints when configured.

        The redirect covers only the C call, but fds 1/2 are process-wide, so another
        thread's output landing inside that ~ms window is swallowed too — an accepted
        cost at 20 Hz. Python-side logging in this adapter happens outside the window.
        """
        if self._devnull_fd is None:
            return self._controller.solve()
        sys.stdout.flush()
        sys.stderr.flush()
        if _libc is not None:
            _libc.fflush(None)
        saved_out, saved_err = os.dup(1), os.dup(2)
        os.dup2(self._devnull_fd, 1)
        os.dup2(self._devnull_fd, 2)
        try:
            return self._controller.solve()
        finally:
            # Flush the solver's buffered printf output into /dev/null BEFORE
            # restoring the fds — C stdio is block-buffered on files/pipes, so
            # without this the flood re-emerges on the restored fd later.
            if _libc is not None:
                _libc.fflush(None)
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(saved_out)
            os.close(saved_err)

    def _log(self, level: str, msg: str, *args) -> None:
        """Emit adapter diagnostics, preferring the ROS node logger.

        The module-level Python logger has no handler configured under ROS, so only
        WARNING and above reach the root ``lastResort`` handler — an ``info()`` call
        here is silently dropped. Route through the node logger when one was passed.

        Each severity must be emitted from its own source line: the rclpy logger keys
        its per-call-site context on (function, file, line), and raises
        ``ValueError: Logger severity cannot be changed between calls`` if one line
        ever logs at two different severities. A single ``getattr(...)(text)``
        dispatch is therefore a latent crash — the first INFO through it poisons
        every later WARN.
        """
        text = (msg % args) if args else msg
        logger = self._ros_logger if self._ros_logger is not None else logging.getLogger(__name__)
        if level == 'debug':
            logger.debug(text)
        elif level == 'info':
            logger.info(text)
        elif level == 'error':
            logger.error(text)
        else:
            logger.warning(text)

    def _solver_stat(self, name: str) -> np.ndarray:
        """Read one acados statistic without letting diagnostics affect control."""
        try:
            value = self._controller.get_stats(name)
            return np.asarray(value) if value is not None else np.array([])
        except Exception:
            return np.array([])

    def _dump_failure(self, x0: np.ndarray, xref: np.ndarray, u_prev: np.ndarray,
                      status, finite: bool, u: np.ndarray, x_seq: np.ndarray,
                      seed_x: np.ndarray, seed_u: np.ndarray) -> None:
        """Write the first hard-failure inputs and solver statistics for offline replay."""
        if not self._failure_dump_file or self._failure_dump_attempted:
            return
        self._failure_dump_attempted = True

        payload = {
            'x0': np.asarray(x0, dtype=float),
            'xref': np.asarray(xref, dtype=float),
            'u_prev': np.asarray(u_prev, dtype=float),
            'stage0_lbu': self._stage0_lbu,
            'stage0_ubu': self._stage0_ubu,
            'u_min': self._u_min,
            'u_max': self._u_max,
            'rate_max': (self._rate_max if self._rate_max is not None else np.array([])),
            'obstacle_states': (
                self._obstacle_states if self._obstacle_states is not None else np.array([])),
            'returned_u': np.asarray(u, dtype=float),
            'returned_x': np.asarray(x_seq, dtype=float),
            'seed_x': np.asarray(seed_x, dtype=float),
            'seed_u': np.asarray(seed_u, dtype=float),
            'status': np.array([str(status)]),
            'finite': np.array([int(finite)]),
            'horizon': np.array([self._horizon]),
            'wheelbase': np.array([self._wheelbase]),
            'ego_radius': np.array([self._ego_radius]),
            'dt': np.array([self._dt]),
            'stage_cost_type': np.array([self._stage_cost_type]),
            'terminal_cost_type': np.array([self._terminal_cost_type]),
            'solver_config_file': np.array([self._solver_config_file]),
            'num_obstacles': np.array([self._num_obstacles]),
            'has_weight_params': np.array([int(self._has_weight_params)]),
            'residuals': self._solver_stat('residuals'),
            'qp_stat': self._solver_stat('qp_stat'),
            'sqp_iter': self._solver_stat('sqp_iter'),
            'time_tot': self._solver_stat('time_tot'),
        }
        if self._has_weight_params:
            payload.update({'Q': self._Q, 'R': self._R, 'Qe': self._Qe, 'Rd': self._Rd})

        try:
            parent = os.path.dirname(self._failure_dump_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            np.savez_compressed(self._failure_dump_file, **payload)
            self._failure_dump_written = True
            self._log(
                'warning', 'Saved first acados hard-failure replay dump to %s',
                self._failure_dump_file)
        except (OSError, TypeError, ValueError) as exc:
            self._log(
                'warning', 'Could not save acados failure replay dump to %s: %s',
                self._failure_dump_file, exc)

    def _log_slow_solve(self, status, solve_time: float,
                        solve_time_cpu: float) -> None:
        """Log SQP statistics for solves that blow the tick budget (throttled).

        Aggregates between logs (at most one line per second) so a batch of slow
        solves at an obstacle is reported, not turned into its own flood.
        """
        self._slow_solve_count += 1
        self._slow_solve_worst = max(self._slow_solve_worst, solve_time)
        now = time.monotonic()
        if now - self._slow_solve_last_log < 1.0:
            return
        self._slow_solve_last_log = now

        def _ms(name):
            arr = self._solver_stat(name)
            try:
                return float(np.asarray(arr).flatten()[0]) * 1e3
            except (IndexError, TypeError, ValueError):
                return float('nan')

        sqp_iter = self._solver_stat('sqp_iter')
        residuals = self._solver_stat('residuals')
        # cpu << wall on a slow solve means the process was descheduled (OS/CPU
        # contention), not that the solver burned that much compute.
        self._log(
            'warning', 'Slow acados solve: %.1f ms wall / %.1f ms cpu (budget %.0f ms), '
            'status=%s, sqp_iter=%s, time_qp=%.1f ms, time_lin=%.1f ms, '
            'time_reg=%.1f ms, acados time_tot=%.1f ms, residuals=%s; '
            '%d slow solve(s) since last report, worst %.1f ms',
            solve_time * 1e3, solve_time_cpu * 1e3,
            self._slow_solve_threshold * 1e3, status,
            np.asarray(sqp_iter).flatten(), _ms('time_qp'), _ms('time_lin'),
            _ms('time_reg'), _ms('time_tot'),
            np.array2string(np.asarray(residuals, dtype=float),
                                             precision=2),
            self._slow_solve_count, self._slow_solve_worst * 1e3)
        self._slow_solve_count = 0
        self._slow_solve_worst = 0.0

    def _recover_from_failure(self, x0: np.ndarray, xref: np.ndarray) -> None:
        """Reset the solver after a failed solve and re-seed a clean iterate.

        Zeroes the primal/dual iterate and the QP-solver memory, then seeds every
        stage at the *current state* with zero inputs, so the next solve is a
        well-posed cold start instead of a re-linearization at a degenerate
        (possibly NaN) iterate.

        The seed deliberately ignores `xref`. Seeding stages 1..N from the
        reference looks like the better guess but is the opposite: the reference
        is anchored `distance_tolerance` (metres) ahead of the vehicle and is
        pushed laterally aside by the keep-out projection, so stage 0 -> stage 1
        becomes a metre-scale jump the dynamics cannot make in one `dt`. The
        seed's dynamics residual is then O(1) instead of ~1e-11, the first QP
        fails on it, and this method re-installs the *same* seed on the next
        tick -- a self-sustaining failure latch that freezes the vehicle with
        metres of clearance and no way out. Measured on two captured failure
        dumps across five ego speeds: seeding from the reference latched 8 of 10
        conditions permanently; tiling the current state latched none, escaping
        to status 0 on the very next solve. An RK4 rollout from x0 was also
        tried and is worse than tiling (it latched one observed state).

        `xref` is kept in the signature because the recovery is a documented
        extension point and callers already pass it.
        """
        try:
            self._controller.reset()
        except Exception:  # older interface without reset(): reseeding still helps
            pass
        x0 = np.asarray(x0, dtype=float)
        for i in range(self._horizon + 1):
            self._controller.set(i, 'x', x0)
        for i in range(self._horizon):
            self._controller.set(i, 'u', np.zeros(2))

    def initialize(self, x0: np.ndarray) -> None:
        for i in range(self._horizon + 1):
            self._controller.set(i, 'x', x0)
        for i in range(self._horizon):
            self._controller.set(i, 'u', np.zeros(2))
        self._controller.constraints_set(0, 'lbx', x0)
        self._controller.constraints_set(0, 'ubx', x0)
        self._solve_raw()  # initial guess

    def solve(self, x0: np.ndarray, xref: np.ndarray,
              u_prev: np.ndarray) -> SolverResult:
        # x0: (4,); xref: (4, N+1); u_prev: (2,)
        self._sync_bounds()
        self._apply_input_rate_bound(u_prev)
        self._apply_speed_box(x0[2])
        self._controller.constraints_set(0, 'lbx', x0)
        self._controller.constraints_set(0, 'ubx', x0)

        weight_params = list(self._weight_params) if self._has_weight_params else []

        # Heading-error wrapping at +/-pi crossings differs by cost type:
        #   EXTERNAL / NONLINEAR_LS -> wrapped in-solver via atan2 in the cost
        #     expression (using the psi_ref carried in the zref parameter), so the
        #     psi entry of yref must be ZERO here to avoid double-subtraction.
        #   LINEAR_LS -> cannot wrap in-solver (linear residual), so we pre-unwrap
        #     the psi reference trajectory and align it to the current heading;
        #     then psi - psi_ref already lies in [-pi, pi].
        # The p-vector (zref) always carries the true psi_ref for the in-solver wrap.
        psi_ref_lin = None
        if 'LINEAR_LS' in (self._stage_cost_type, self._terminal_cost_type):
            psi_ref_lin = np.unwrap(xref[3, :])
            psi_ref_lin = psi_ref_lin + np.round(
                (x0[3] - psi_ref_lin[0]) / (2.0 * np.pi)) * 2.0 * np.pi

        for j in range(self._horizon):
            yref = xref[:, j]
            if self._stage_cost_type == 'NONLINEAR_LS':
                self._controller.cost_set(
                    j, 'yref', np.array([yref[0], yref[1], yref[2], 0.0, 0.0, 0.0]))
            elif self._stage_cost_type == 'LINEAR_LS':
                self._controller.cost_set(
                    j, 'yref',
                    np.array([yref[0], yref[1], yref[2], psi_ref_lin[j], 0.0, 0.0]))
            p = [self._wheelbase, *yref, *np.zeros(2), *x0, *u_prev]
            if self._num_obstacles > 0:
                p = [*p, *self._obs_params(j)]
            if self._has_weight_params:
                p = [*p, *weight_params]
            self._controller.set(j, 'p', np.array(p))

        yref_N = xref[:, self._horizon]
        if self._terminal_cost_type == 'NONLINEAR_LS':
            self._controller.set(
                self._horizon, 'yref',
                np.array([yref_N[0], yref_N[1], yref_N[2], 0.0]))
        elif self._terminal_cost_type == 'LINEAR_LS':
            self._controller.set(
                self._horizon, 'yref',
                np.array([yref_N[0], yref_N[1], yref_N[2], psi_ref_lin[self._horizon]]))
        p_N = [self._wheelbase, *yref_N, *np.zeros(2), *x0, *u_prev]
        if self._num_obstacles > 0:
            p_N = [*p_N, *self._obs_params(self._horizon)]
        if self._has_weight_params:
            p_N = [*p_N, *weight_params]
        self._controller.set(self._horizon, 'p', np.array(p_N))

        seed_x = np.array([])
        seed_u = np.array([])
        if self._failure_dump_file and not self._failure_dump_attempted:
            try:
                seed_x = np.array([
                    self._controller.get(i, 'x')
                    for i in range(self._horizon + 1)]).T
                seed_u = np.array([
                    self._controller.get(i, 'u')
                    for i in range(self._horizon)]).T
            except Exception:
                # The primary x0/xref/u_prev snapshot is still useful on older wrappers
                # that cannot expose the current primal warm-start iterate.
                seed_x = np.array([])
                seed_u = np.array([])

        t0 = time.process_time()
        t0_wall = time.monotonic()
        status = self._solve_raw()
        solve_time_cpu = time.process_time() - t0
        solve_time = time.monotonic() - t0_wall

        if status == 2:
            # Replaces the C-level per-solve 'maximum iterations reached' print with a
            # throttled aggregate, so budget-limited batches stay visible without the
            # 90-line flood.
            self._budget_limited_count += 1
            now = time.monotonic()
            if now - self._budget_limited_last_log >= 5.0:
                self._budget_limited_last_log = now
                self._log(
                    'info',
                    '%d budget-limited acados solve(s) since last report (status=2: '
                    'SQP hit max_iter; near-converged iterate applied, RTI-style)',
                    self._budget_limited_count)
                self._budget_limited_count = 0

        u = self._controller.get(0, 'u')
        x_seq = np.array(
            [self._controller.get(i, 'x') for i in range(self._horizon + 1)]).T  # (4, N+1)
        u_seq = np.array(
            [self._controller.get(i, 'u') for i in range(self._horizon)]).T       # (2, N)

        # solve_time is measured with time.monotonic() around the C call, not from
        # acados' own 'time_tot': that statistic is taken from a settable clock, so a
        # system-clock step (e.g. WSL2 time resync) makes it report absurd — even
        # negative — durations. time_tot is still logged in the slow-solve line.
        if solve_time > self._slow_solve_threshold:
            self._log_slow_solve(status, solve_time, solve_time_cpu)

        # Real-time-iteration-style acceptance: status 2 (max SQP iterations) is a
        # budget-limited return, not a blow-up — near a nonconvex obstacle keep-out
        # the SQP can cycle on the stationarity residual while every inner QP
        # succeeds, and applying the near-converged iterate keeps the vehicle
        # progressing (the CasADi adapter applies the same policy to
        # Maximum_Iterations_Exceeded). Only a non-finite iterate is rejected;
        # genuinely degenerate statuses (QP failure, NaN detection) still count as
        # failures and feed the consecutive-failure zero-command safety fallback.
        finite = bool(np.isfinite(u).all() and np.isfinite(x_seq).all())
        min_clearance = minimum_obstacle_clearance(
            x_seq, self._obstacle_states, self._num_obstacles,
            self._ego_radius, self._safe_distance, self._ego_disc_offsets)
        # The generated constraint includes safe_distance as a deliberately soft
        # comfort margin. Spending some of that buffer is recoverable; crossing the
        # physical disc/obstacle boundary is not. Reject both status-0 and status-2
        # solutions that predict actual overlap. The base receives an explicit
        # immediate-stop flag so its normal bounded "hold last good command" bridge
        # cannot carry the vehicle farther into the obstacle.
        physical_clearance = min_clearance + self._safe_distance
        stage0_clearance = minimum_obstacle_clearance(
            x_seq[:, :1],
            self._obstacle_states[:, :1] if self._obstacle_states is not None else None,
            self._num_obstacles, self._ego_radius, self._safe_distance,
            self._ego_disc_offsets)
        unsafe_obstacle_iterate = finite and is_unsafe_obstacle_iterate(
            physical_clearance, stage0_clearance + self._safe_distance)
        is_optimal = finite and status in (0, 2) and not unsafe_obstacle_iterate

        if not is_optimal:
            self._dump_failure(
                x0, xref, u_prev, status, finite, u, x_seq, seed_x, seed_u)
            # A failed solve can leave a degenerate iterate in the solver memory
            # (worst case NaN after an inner-QP failure). acados warm-starts every
            # solve from that memory, so without a reset each later solve
            # re-linearizes at the poisoned iterate and fails at the first QP —
            # the failure becomes permanent even when a cold-started solve would
            # succeed. Reset the solver (incl. QP-solver memory) and re-seed from
            # the current state/reference so the next tick starts well-posed;
            # the CasADi adapter recovers the same way (reference cold start
            # after a degenerate solve).
            self._recover_from_failure(x0, xref)

        if not finite:
            # Never let a non-finite iterate reach the published command, the
            # u_prev echo, or the predicted-path debug topic. velocity_cmd is zeroed
            # explicitly rather than read off the sanitized x_seq: tiling x0 would
            # make it the *current* speed, i.e. "hold speed, steer straight" — the
            # worst command to publish while the solver is in a degenerate state, and
            # it would be applied for up to 4 more ticks before the consecutive-failure
            # fallback zeroes commands.
            u = np.zeros(2)
            u_seq = np.zeros((2, self._horizon))
            x_seq = np.tile(np.asarray(x0, dtype=float).reshape(4, 1),
                            (1, self._horizon + 1))

        return SolverResult(
            accel_cmd=float(u[0]),
            steering_cmd=float(u[1]),
            velocity_cmd=float(x_seq[2, 1]) if finite else 0.0,
            u_sequence=u_seq,
            x_sequence=x_seq,
            u_prev=u.copy(),
            is_optimal=is_optimal,
            solve_time=solve_time,
            status=str(status),
            error=(f'unsafe obstacle iterate (physical clearance '
                   f'{physical_clearance:.3f} m)'
                   if unsafe_obstacle_iterate else None),
            requires_immediate_stop=unsafe_obstacle_iterate,
        )

    @property
    def nx(self) -> int:
        return 4

    @property
    def nu(self) -> int:
        return 2


class KinematicCoupledAcados(BaseTrajectoryTracker):

    def __init__(self):
        super().__init__('kinematic_coupled_acados_controller')
        self.get_logger().info('kinematic_coupled_acados_controller started.')

    def _declare_backend_parameters(self):
        self.declare_parameter('ode_type', 'continuous_kinematic_coupled')
        # EXTERNAL is the default: it is the only cost module that applies the Rd
        # input-rate penalty (LINEAR_LS/NONLINEAR_LS silently drop it, so tuned
        # steering-rate damping vanishes and steering jitters) and the only one that
        # enables obstacle/CBF constraints. Its EXACT-Hessian cost (~5 ms/solve) is
        # negligible against the control budget. Override to *_LS only for a pure
        # tracking cost with no rate penalty.
        self.declare_parameter('stage_cost_type', 'EXTERNAL')
        self.declare_parameter('terminal_cost_type', 'EXTERNAL')
        self.declare_parameter('max_iter', 15)
        self.declare_parameter('termination_condition', 1e-6)
        self.declare_parameter('scale_cost', False)
        self.declare_parameter('generate_mpc_model', True)
        self.declare_parameter('build_with_cython', True)
        self.declare_parameter('qp_solver', 'PARTIAL_CONDENSING_HPIPM')
        # Full SQP by default (not single-iteration SQP_RTI): one RTI step is too
        # weak at a sharp corner under odometry noise + actuator lag and silently
        # stalls (index freezes, cross-track error diverges, no failure flag). Full
        # SQP tracks robustly. Use SQP_RTI only for a clean sim or a hard timing budget.
        self.declare_parameter('nlp_solver_type', 'SQP')
        # 'ERK' (default, continuous ODE) or 'DISCRETE' (RK4 one-step map via
        # model.disc_dyn_expr). Consumed at model-build time; a restart is
        # required to change it (not hot-reloadable — the base parameter callback
        # rejects unrecognized params).
        self.declare_parameter('integrator_type', 'ERK')
        # Unified name across backends (CasADi controller uses the same param). Holds
        # the generated acados C-code + compiled model here.
        self.declare_parameter('code_gen_directory',
                               os.path.join(
                                   get_package_share_directory('trajectory_following_ros2'),
                                   'data', 'model'))
        self.declare_parameter('obstacle_slack_weight', 100.0)
        self.declare_parameter('obstacle_slack_quadratic_weight', 0.0)
        # In-solver input-rate (slew) limiting. acados otherwise only penalizes the
        # input rate via the Rd cost and never bounds it, so the solver can plan a slew
        # faster than the actuator and get post-clipped (tracking mismatch). When
        # enabled, the stage-0 input box is tightened each tick to
        # |u0 - u_prev| <= [MAX_JERK, MAX_STEER_RATE] * dt — parity with the CasADi
        # backend's slacked rate bound. Applied at runtime via constraints_set, so no
        # re-codegen is needed to change it (restart-only only because the adapter reads
        # it once at construction).
        self.declare_parameter('enforce_input_rate_constraint', True)
        # Optional one-shot .npz dump of the first hard failure, written before reset.
        self.declare_parameter('acados_failure_dump_file', '')
        # Silence the generated C code's per-solve printf flood (e.g. 'ocp_nlp_sqp:
        # maximum iterations reached'); a throttled Python-side aggregate replaces it.
        # Same name/default as the CasADi node's parameter.
        self.declare_parameter('suppress_solver_output', True)

    def _init_solver(self) -> Optional[BaseSolver]:
        stage_cost_type = self.get_parameter('stage_cost_type').value
        terminal_cost_type = self.get_parameter('terminal_cost_type').value

        # The Rd input-rate penalty and obstacle/CBF constraints live ONLY in the
        # EXTERNAL cost branch. LINEAR_LS/NONLINEAR_LS silently drop Rd (steering then
        # jitters) and cannot carry obstacle constraints — warn loudly so a non-EXTERNAL
        # choice is a deliberate decision, not a silent regression.
        if stage_cost_type != 'EXTERNAL':
            self.get_logger().warn(
                f"stage_cost_type='{stage_cost_type}' (not EXTERNAL): the Rd input-rate "
                "penalty is dropped (steering may jitter) and obstacle/CBF constraints are "
                "unavailable. Set stage_cost_type:=EXTERNAL to enable them.")
        if terminal_cost_type != 'EXTERNAL':
            self.get_logger().warn(
                f"terminal_cost_type='{terminal_cost_type}' (not EXTERNAL): no terminal Rd "
                "rate penalty. Set terminal_cost_type:=EXTERNAL for parity with the stage cost.")

        max_iter = int(self.get_parameter('max_iter').value)
        tol = self.get_parameter('termination_condition').value
        scale_cost = self.get_parameter('scale_cost').value
        generate = self.get_parameter('generate_mpc_model').value
        with_cython = self.get_parameter('build_with_cython').value
        qp_solver = self.get_parameter('qp_solver').value
        nlp_solver_type = self.get_parameter('nlp_solver_type').value
        integrator_type = str(self.get_parameter('integrator_type').value).upper()
        if integrator_type not in ('ERK', 'DISCRETE'):
            self.get_logger().warn(
                f"integrator_type='{integrator_type}' not supported by this node "
                "(only 'ERK'/'DISCRETE'); falling back to 'ERK'.")
            integrator_type = 'ERK'
        model_dir = self.get_parameter('code_gen_directory').value
        # acados' generated Cython Makefile does not quote paths, so a space anywhere in
        # the code-generation directory breaks the build (`cython: error: unknown option
        # -`) AND the runtime load (the generated .json and compiled .so carry absolute
        # paths). Copying artifacts back into a spaced directory would only move the
        # failure to load time, so redirect to a space-free mirror under the system temp
        # dir and use it for both codegen and load. The mirror is deterministic (hashed
        # from the original path) so the built model is reused across launches.
        abs_model_dir = os.path.abspath(model_dir) if model_dir else os.getcwd()
        if ' ' in abs_model_dir:
            digest = hashlib.sha1(abs_model_dir.encode('utf-8')).hexdigest()[:12]
            redirected = os.path.join(
                tempfile.gettempdir(), f'trajectory_acados_codegen_{digest}')
            self.get_logger().warn(
                f"code_gen_directory '{abs_model_dir}' contains a space, which breaks "
                f"acados Cython code generation; redirecting to '{redirected}'. Set a "
                "space-free code_gen_directory to silence this.")
            model_dir = redirected
        num_obstacles = self.get_parameter('num_obstacles').value
        collision_method = self.get_parameter('obstacle_collision_avoidance_method').value
        safe_distance = self.get_parameter('safe_distance').value
        obstacle_slack_weight = self.get_parameter('obstacle_slack_weight').value
        obstacle_slack_quadratic_weight = self.get_parameter(
            'obstacle_slack_quadratic_weight').value
        enforce_input_rate = bool(self.get_parameter('enforce_input_rate_constraint').value)
        failure_dump_file = self.get_parameter('acados_failure_dump_file').value

        ego_radius = self.effective_ego_radius()
        ego_disc_offsets = self.effective_ego_disc_offsets()

        if collision_method == 'cbf':
            self.get_logger().warn(
                "obstacle_collision_avoidance_method='cbf' is not supported for acados "
                "(CBF links two stages; requires augmented state). Falling back to 'euclidean'.")

        if num_obstacles > 0:
            self.get_logger().warn(
                f"num_obstacles={num_obstacles}: acados parameter vector includes obstacle "
                "states. If num_obstacles changed since last build, set generate_mpc_model=True.")
            # The disc count sets the number of generated constraint rows, so changing
            # it needs a rebuild for exactly the same reason num_obstacles does.
            self.get_logger().info(
                f'acados ego collision discs: {np.array2string(ego_disc_offsets, precision=3)} m '
                f'ahead of the rear axle, radius {ego_radius:.3f} m each '
                f'({num_obstacles * ego_disc_offsets.size} keep-out rows). '
                'Changing ego_disc_offsets requires generate_mpc_model=True.')

        build_path = os.path.join(model_dir, 'c_generated_code')
        config_path = os.path.join(model_dir, 'kinematic_bicycle_acados_ocp.json')
        os.makedirs(build_path, exist_ok=True)

        if generate:
            self.get_logger().info(
                'Generating acados C-code and compiling the OCP solver'
                + (' (+ Cython wrapper)' if with_cython else '')
                + ' — first run can take ~30s-2min and the node will appear idle; '
                'set generate_mpc_model=False to reuse the built model...')
        else:
            self.get_logger().info('Loading pre-built acados OCP solver...')

        self.get_logger().info(f'acados integrator_type: {integrator_type}')
        if enforce_input_rate:
            self.get_logger().info(
                'acados input-rate constraint: ON (stage-0 steering box tightened each tick '
                f'to |delta0 - delta_prev| <= {self.MAX_STEER_RATE:.3g} rad/s * '
                f'{self.sample_time:.3g} s = '
                f'{np.degrees(self.MAX_STEER_RATE * self.sample_time):.2f} deg/tick; '
                'acceleration rate is left to the Rd cost).')
        else:
            self.get_logger().info(
                'acados input-rate constraint: OFF (input rate penalized only via Rd cost).')

        cwd = os.getcwd()
        os.chdir(build_path)

        _, _, controller, _, has_weight_params = acados_settings(
            Tf=self.prediction_time,
            N=self.horizon,
            x0=self.zk,
            scale_cost=scale_cost,
            Q=self.Q, R=self.R, Qe=self.Qf, Rd=self.Rd,
            wheelbase=self.WHEELBASE,
            vel_min=self.MIN_SPEED, vel_max=self.MAX_SPEED,
            acc_min=self.MAX_DECEL, acc_max=self.MAX_ACCEL,
            delta_min=self.MIN_STEER_ANGLE, delta_max=self.MAX_STEER_ANGLE,
            cost_module=stage_cost_type,
            cost_module_e=terminal_cost_type,
            qp_solver=qp_solver,
            nlp_solver_type=nlp_solver_type,
            integrator_type=integrator_type,
            generate=True,
            build=generate,
            with_cython=with_cython,
            num_iterations=max_iter,
            tolerance=tol,
            mpc_config_file=config_path,
            code_export_directory=build_path,
            num_obstacles=num_obstacles,
            ego_radius=ego_radius,
            safe_distance=safe_distance,
            obstacle_slack_weight=obstacle_slack_weight,
            obstacle_slack_quadratic_weight=obstacle_slack_quadratic_weight,
            ego_disc_offsets=tuple(ego_disc_offsets.tolist()),
        )

        os.chdir(cwd)

        self._stage_cost_type = stage_cost_type
        self._terminal_cost_type = terminal_cost_type

        self.get_logger().info('acados MPC built.')
        return AcadosSolverAdapter(
            controller,
            horizon=self.horizon,
            wheelbase=self.WHEELBASE,
            stage_cost_type=stage_cost_type,
            terminal_cost_type=terminal_cost_type,
            num_obstacles=num_obstacles,
            ego_radius=ego_radius,
            safe_distance=safe_distance,
            ego_disc_offsets=ego_disc_offsets,
            has_weight_params=has_weight_params,
            Q=self.Q, R=self.R, Qe=self.Qf, Rd=self.Rd,
            dt=self.sample_time,
            ocp_dt=self.prediction_time / self.horizon,
            u_min=np.array([self.MAX_DECEL, self.MIN_STEER_ANGLE]),
            u_max=np.array([self.MAX_ACCEL, self.MAX_STEER_ANGLE]),
            vel_bound=(self.MIN_SPEED, self.MAX_SPEED),
            # Steering rate only; the acceleration rate is left unbounded (inf) and
            # stays shaped by the Rd cost. max_steer_rate is a real servo slew limit,
            # but max_jerk is a comfort/Bryson-weight parameter, not an actuator limit —
            # and acceleration is not directly actuated here anyway (the published
            # command is speed + steering angle). Enforcing max_jerk as a hard bound at
            # its 1.5 m/s^3 default lets the acceleration move only 0.075 m/s^2 per
            # 0.05 s tick, so crossing the +/-3 m/s^2 range takes 2 s; measured on the
            # on-path-obstacle hairpin rollout that starves the accel input badly enough
            # to trip the consecutive-failure fallback (7 failures, 0.548 m max CTE vs
            # 0 failures, 0.086 m with steering-rate only).
            rate_max=(np.array([np.inf, self.MAX_STEER_RATE])
                      if enforce_input_rate else None),
            failure_dump_file=failure_dump_file,
            solver_config_file=config_path,
            suppress_solver_output=bool(
                self.get_parameter('suppress_solver_output').value),
            logger=self.get_logger(),
        )


def main(args=None):
    rclpy.init(args=args)
    try:
        node = KinematicCoupledAcados()
        executor = _make_executor(node)
        try:
            executor.spin()
        finally:
            executor.shutdown()
            node.destroy_node()
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        sys.exit(1)
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
