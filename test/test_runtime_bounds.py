"""Live speed/acceleration bound changes reach the solver, not just the output clip.

Covers the parameter callback (validation, the allow_reversing rule for ``min_speed``,
the hand-off to ``set_bounds``) and each backend's runtime bound update.
"""
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from trajectory_following_ros2.backends.base_solver import BaseSolver
from trajectory_following_ros2.base_tracker import BaseTrajectoryTracker


class _Tracker(BaseTrajectoryTracker):
    def _init_solver(self):
        return None


def _tracker(solver=None, allow_reversing=True):
    tracker = _Tracker.__new__(_Tracker)
    logger = mock.MagicMock()
    tracker.get_logger = lambda: logger
    tracker._apply_speed_policy = mock.MagicMock()
    tracker._solver = solver
    tracker.allow_reversing = allow_reversing
    tracker.MIN_SPEED = -1.5 if allow_reversing else 0.0
    tracker.MAX_SPEED = 1.5
    tracker.MAX_DECEL = -3.0
    tracker.MAX_ACCEL = 3.0
    tracker.MIN_STEER_ANGLE = -0.4
    tracker.MAX_STEER_ANGLE = 0.4
    return tracker


def _set(tracker, **values):
    params = [SimpleNamespace(name=k, value=v) for k, v in values.items()]
    return tracker.parameter_change_callback(params)


# ----------------------------------------------------------------------------- callback

def test_live_min_speed_cannot_reenable_reverse():
    solver = mock.MagicMock()
    tracker = _tracker(solver, allow_reversing=False)
    assert _set(tracker, min_speed=-1.5).successful
    assert tracker.MIN_SPEED == 0.0
    solver.set_bounds.assert_called_once_with((0.0, 1.5), (-3.0, 3.0), (-0.4, 0.4))


def test_live_min_speed_applies_when_reversing_is_allowed():
    tracker = _tracker(mock.MagicMock())
    assert _set(tracker, min_speed=-0.5).successful
    assert tracker.MIN_SPEED == -0.5


def test_bound_batch_reaches_the_solver_once():
    solver = mock.MagicMock()
    tracker = _tracker(solver)
    assert _set(tracker, max_speed=0.8, max_accel=1.0, max_decel=-2.0).successful
    solver.set_bounds.assert_called_once_with((-1.5, 0.8), (-2.0, 1.0), (-0.4, 0.4))
    tracker._apply_speed_policy.assert_called()


def test_inverted_box_is_rejected_and_restored():
    solver = mock.MagicMock()
    tracker = _tracker(solver)
    result = _set(tracker, max_speed=-2.0)
    assert not result.successful
    assert (tracker.MIN_SPEED, tracker.MAX_SPEED) == (-1.5, 1.5)
    tracker._apply_speed_policy.assert_called()  # the reference cap follows the restore
    solver.set_bounds.assert_not_called()
    assert not _set(tracker, max_decel=4.0).successful
    assert tracker.MAX_DECEL == -3.0


def test_rejected_batch_does_not_change_bounds():
    solver = mock.MagicMock()
    tracker = _tracker(solver)
    assert not _set(tracker, max_speed=0.8, not_a_parameter=1).successful
    assert tracker.MAX_SPEED == 1.5
    solver.set_bounds.assert_not_called()


def test_backend_without_runtime_bounds_warns():
    class _Fixed(BaseSolver):
        nx, nu = 4, 2

        def solve(self, x0, xref, u_prev):
            raise AssertionError

    tracker = _tracker(_Fixed())
    assert _set(tracker, max_speed=0.8).successful
    assert 'cannot change its bounds' in tracker.get_logger().warn.call_args[0][0]


def test_bounds_wait_for_the_next_solve_and_are_not_lost():
    class _Recording(BaseSolver):
        supports_runtime_bounds = True
        nx, nu = 4, 2

        def __init__(self):
            self.applied = []

        def _apply_bounds(self, *bounds):
            self.applied.append(bounds)

        def solve(self, x0, xref, u_prev):
            self._sync_bounds()

    s = _Recording()
    assert s.set_bounds((0, 1), (-1, 1), (-0.4, 0.4))
    assert s.applied == []  # nothing touches the solver from the callback thread
    s.solve(None, None, None)
    s.solve(None, None, None)  # an unchanged request is applied once
    s.set_bounds((0, 2), (-1, 1), (-0.4, 0.4))
    s.solve(None, None, None)
    assert [b[0] for b in s.applied] == [(0.0, 1.0), (0.0, 2.0)]


# ----------------------------------------------------------------------------- backends

H, DT = 10, 0.1


def _accelerate_problem():
    """Start at 1 m/s on a straight line whose reference asks for 3 m/s."""
    x0 = np.array([0.0, 0.0, 1.0, 0.0])
    xref = np.zeros((4, H + 1))
    xref[2] = 3.0
    xref[0] = np.cumsum(np.full(H + 1, 3.0 * DT)) - 3.0 * DT
    return x0, xref, np.zeros(2)


@pytest.mark.parametrize('use_opti', [False, True])
def test_casadi_live_speed_bound_limits_the_plan(use_opti, tmp_path):
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi import KinematicMPCCasadi
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi_opti import (
        KinematicMPCCasadiOpti)
    from trajectory_following_ros2.coupled_kinematic_casadi import CasAdiSolverAdapter
    kwargs = dict(horizon=H, sample_time=DT, wheelbase=0.256,
                  x0=np.zeros((4, 1)), u0=np.zeros((2, 1)),
                  Q=np.diag([1.0, 1.0, 10.0, 1.0]), R=np.diag([0.01, 0.01]),
                  Qf=np.diag([1.0, 1.0, 10.0, 1.0]), Rd=np.diag([0.01, 0.01]),
                  vel_bound=(-5.0, 5.0), acc_bound=(-3.0, 3.0),
                  solver_type='nlp', solver='ipopt', max_iter=200,
                  slack_weights_u_rate=None)
    if use_opti:
        ctrl = KinematicMPCCasadiOpti(**kwargs)
    else:
        ctrl = KinematicMPCCasadi(code_gen_directory=str(tmp_path), **kwargs)
    adapter = CasAdiSolverAdapter(ctrl, use_opti=use_opti, vel_bound=(-5.0, 5.0))
    x0, xref, u_prev = _accelerate_problem()

    free = adapter.solve(x0, xref, u_prev)
    assert free.is_optimal and free.x_sequence[2].max() > 1.6  # the test can see a cap

    assert adapter.set_bounds((-1.0, 1.2), (-1.0, 1.0), (-0.4, 0.4))
    capped = adapter.solve(x0, xref, u_prev)
    assert capped.is_optimal
    assert capped.x_sequence[2, 1:].max() <= 1.2 + 1e-6
    assert capped.u_sequence[0].max() <= 1.0 + 1e-6


def test_casadi_function_formulation_keeps_stage0_speed_unbounded(tmp_path):
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi import KinematicMPCCasadi
    ctrl = KinematicMPCCasadi(
        horizon=3, sample_time=DT, x0=np.zeros((4, 1)), u0=np.zeros((2, 1)),
        Q=np.eye(4), R=np.eye(2), Qf=np.eye(4), Rd=np.eye(2), solver_type='nlp',
        solver='ipopt', slack_weights_u_rate=None, max_iter=50,
        code_gen_directory=str(tmp_path))
    n_before = ctrl.lbx.numel()
    ctrl.set_bounds((-0.5, 0.7), (-2.0, 1.0), (-0.3, 0.3))
    lbx, ubx = np.array(ctrl.lbx).ravel(), np.array(ctrl.ubx).ravel()
    assert lbx.size == n_before
    assert np.isinf(lbx[2]) and np.isinf(ubx[2])
    np.testing.assert_array_equal(lbx[6:16:4], -0.5)
    np.testing.assert_array_equal(ubx[6:16:4], 0.7)
    np.testing.assert_array_equal(lbx[16:22:2], -2.0)
    np.testing.assert_array_equal(ubx[17:22:2], 0.3)


def test_acados_bounds_are_written_per_stage():
    from trajectory_following_ros2.coupled_kinematic_acados import AcadosSolverAdapter
    ocp = mock.MagicMock()
    adapter = AcadosSolverAdapter(ocp, horizon=4, wheelbase=0.256, dt=DT,
                                  u_min=np.array([-3.0, -0.4]), u_max=np.array([3.0, 0.4]),
                                  rate_max=np.array([np.inf, 1.0]),
                                  suppress_solver_output=False)
    adapter.set_bounds((-0.5, 0.7), (-2.0, 1.0), (-0.3, 0.3))
    ocp.constraints_set.assert_not_called()  # deferred to the solve thread
    adapter._sync_bounds()
    adapter._apply_speed_box(0.3)  # measured speed inside the box
    calls = {(c.args[0], c.args[1]): np.asarray(c.args[2]) for c in ocp.constraints_set.call_args_list}
    for k in range(4):
        np.testing.assert_array_equal(calls[(k, 'lbu')], [-2.0, -0.3])
        np.testing.assert_array_equal(calls[(k, 'ubu')], [1.0, 0.3])
    for k in range(1, 4):
        np.testing.assert_array_equal(calls[(k, 'lbx')], [-0.5])
        np.testing.assert_array_equal(calls[(k, 'ubx')], [0.7])
    assert (0, 'lbx') not in calls and (4, 'lbx') not in calls
    # The per-tick stage-0 slew box now intersects the new input box.
    adapter._apply_input_rate_bound(np.array([0.0, 0.0]))
    np.testing.assert_allclose(adapter._stage0_lbu, [-2.0, -0.1])
    np.testing.assert_allclose(adapter._stage0_ubu, [1.0, 0.1])


def test_acados_speed_box_widens_to_contain_the_measured_speed():
    from trajectory_following_ros2.coupled_kinematic_acados import AcadosSolverAdapter
    ocp = mock.MagicMock()
    adapter = AcadosSolverAdapter(ocp, horizon=4, wheelbase=0.256, dt=DT,
                                  vel_bound=(-1.5, 1.5), suppress_solver_output=False)
    adapter.set_bounds((-1.5, 0.5), (-3.0, 3.0), (-0.4, 0.4))
    adapter._sync_bounds()
    ocp.reset_mock()
    adapter._apply_speed_box(1.4)  # still faster than the new limit
    ubx = [np.asarray(c.args[2]) for c in ocp.constraints_set.call_args_list if c.args[1] == 'ubx']
    lbx = [np.asarray(c.args[2]) for c in ocp.constraints_set.call_args_list if c.args[1] == 'lbx']
    assert len(ubx) == 3 and all(u == [1.4] for u in ubx) and all(lb == [-1.5] for lb in lbx)
    ocp.reset_mock()
    adapter._apply_speed_box(1.4)  # unchanged box: no writes
    ocp.constraints_set.assert_not_called()
    adapter._apply_speed_box(0.2)  # back inside: the true box again
    assert all(np.asarray(c.args[2]) == [0.5] for c in ocp.constraints_set.call_args_list
               if c.args[1] == 'ubx')


def test_dompc_stays_feasible_after_a_live_speed_drop():
    from trajectory_following_ros2.coupled_kinematic_do_mpc import DoMpcSolverAdapter
    from trajectory_following_ros2.do_mpc.mpc_setup import initialize_mpc_problem
    _, ctrl, _ = initialize_mpc_problem(
        reference_path=None, horizon=H, sample_time=DT, Q=np.diag([1.0, 1.0, 10.0, 1.0]),
        R=np.diag([0.01, 0.01]), Qf=np.diag([1.0, 1.0, 10.0, 1.0]), Rd=np.diag([0.01, 0.01]),
        vel_min=-1.5, vel_max=1.5, model_type='discrete', compile_model=False,
        jit_compilation=False, max_iterations=200)
    adapter = DoMpcSolverAdapter(ctrl, vel_bound=(-1.5, 1.5))
    x0 = np.array([0.0, 0.0, 1.4, 0.0])
    adapter.initialize(x0)
    adapter.set_bounds((-1.5, 0.5), (-3.0, 3.0), (-0.4, 0.4))  # unreachable in one step
    xref = np.zeros((4, H + 1))
    xref[2] = 0.5
    xref[0] = np.arange(H + 1) * 0.5 * DT
    result = adapter.solve(x0, xref, np.zeros(2))
    assert result.is_optimal
    assert result.x_sequence[2, -1] < 1.4  # the cost still brings the speed down


def test_dompc_bounds_reach_the_built_nlp():
    from trajectory_following_ros2.coupled_kinematic_do_mpc import DoMpcSolverAdapter
    from trajectory_following_ros2.do_mpc.mpc_setup import initialize_mpc_problem
    _, ctrl, _ = initialize_mpc_problem(
        reference_path=None, horizon=3, sample_time=DT, Q=np.eye(4), R=np.eye(2),
        Qf=np.eye(4), Rd=np.diag([1.0, 1.0]), model_type='discrete',
        compile_model=False, jit_compilation=False)
    adapter = DoMpcSolverAdapter(ctrl)
    adapter.set_bounds((-0.5, 0.7), (-2.0, 1.0), (-0.3, 0.3))
    adapter._sync_bounds()
    mpc = ctrl.mpc
    for k in (1, 2):  # stage 0 is the x0 stage; the terminal stage is built unbounded
        assert float(mpc.lb_opt_x['_x', k, 0, -1, 'vel']) == pytest.approx(-0.5)
        assert float(mpc.ub_opt_x['_x', k, 0, -1, 'vel']) == pytest.approx(0.7)
    assert float(mpc.lb_opt_x['_u', 0, 0, 'acc']) == pytest.approx(-2.0)
    assert float(mpc.ub_opt_x['_u', 2, 0, 'delta']) == pytest.approx(0.3)
