"""Live speed/acceleration bound changes reach the solver, not just the output clip.

Covers the parameter callback (validation, the allow_reversing rule for ``min_speed``,
the hand-off to ``set_bounds``) and each backend's runtime bound update.
"""
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from trajectory_following_ros2.backends.base_solver import (
    BaseSolver, speed_box_envelope, speed_box_envelope_at)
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


# ------------------------------------------------- callback: nothing escapes, bad values rejected
# rclpy's parameter service catches only ParameterNotDeclaredException, so an exception
# out of parameter_change_callback ends executor.spin() from a plain ``ros2 param set``.

_WEIGHT_PARAMS = dict(
    use_bryson_weights=False, weight_psd_projection=False, weight_psd_floor=0.0,
    Q=[1.0, 1.0, 1.0, 1.0], R=[0.1, 0.1], Rd=[0.1, 0.1], Qf=[1.0, 1.0, 1.0, 1.0],
    max_error_x=1.0, max_error_y=1.0, max_error_v=1.0, max_error_psi=1.0,
    bryson_max_accel=3.0, bryson_max_steer=0.4, max_jerk=1.5)


def _weight_tracker(solver):
    tracker = _tracker(solver)
    tracker._gp = _WEIGHT_PARAMS.__getitem__
    tracker.NX, tracker.NU, tracker.MAX_STEER_RATE = 4, 2, 1.0
    tracker.Q, tracker.R = np.eye(4), np.eye(2)
    tracker.Rd, tracker.Qf = np.eye(2), np.eye(4)
    return tracker


def test_backend_refusing_weights_rejects_the_change_and_keeps_the_old_ones():
    solver = mock.MagicMock()
    solver.set_weights.side_effect = ValueError('do-mpc supports only a diagonal Rd')
    tracker = _weight_tracker(solver)
    result = _set(tracker, Rd=[1.0, 0.5, 0.5, 1.0])  # valid for the node, not for do-mpc
    assert not result.successful and 'diagonal Rd' in result.reason
    np.testing.assert_array_equal(tracker.Rd, np.eye(2))


@pytest.mark.parametrize('value', [0.0, -1.0, float('nan'), float('inf')])
def test_bad_bryson_bound_is_rejected_not_raised(value):
    solver = mock.MagicMock()
    tracker = _weight_tracker(solver)
    result = _set(tracker, use_bryson_weights=True, max_error_x=value)
    assert not result.successful
    np.testing.assert_array_equal(tracker.Q, np.eye(4))
    solver.set_weights.assert_not_called()


@pytest.mark.parametrize('name', ['min_speed', 'max_speed', 'max_accel', 'max_decel'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), float('-inf')])
def test_non_finite_bound_is_rejected(name, value):
    solver = mock.MagicMock()
    tracker = _tracker(solver)
    assert not _set(tracker, **{name: value}).successful
    assert (tracker.MIN_SPEED, tracker.MAX_SPEED, tracker.MAX_DECEL, tracker.MAX_ACCEL) == (
        -1.5, 1.5, -3.0, 3.0)
    solver.set_bounds.assert_not_called()


def test_accel_box_must_admit_zero_acceleration():
    tracker = _tracker(mock.MagicMock())
    assert not _set(tracker, max_decel=0.5, max_accel=3.0).successful
    assert tracker.MAX_DECEL == -3.0


def test_rejected_breakaway_value_restores_the_rest_of_the_batch():
    solver = mock.MagicMock()
    tracker = _tracker(solver)
    tracker.breakaway_speed = 0.2
    assert not _set(tracker, max_speed=0.3, breakaway_speed=-1.0).successful
    assert tracker.MAX_SPEED == 1.5 and tracker.breakaway_speed == 0.2
    solver.set_bounds.assert_not_called()


# ----------------------------------------------------------------------------- envelope

H, DT = 10, 0.1


def test_envelope_is_the_true_box_when_the_speed_is_inside_it():
    lb, ub = speed_box_envelope(0.3, (-1.5, 0.5), (-3.0, 3.0), 0.1, 5)
    np.testing.assert_array_equal(lb, -1.5)
    np.testing.assert_array_equal(ub, 0.5)


def test_envelope_forces_a_braking_ramp_after_a_drop():
    lb, ub = speed_box_envelope(1.4, (-1.5, 0.5), (-3.0, 3.0), 0.1, 10)
    # Half the decel limit: 0.15 m/s per 0.1 s stage, floored at the new limit.
    np.testing.assert_allclose(ub, np.maximum(0.5, 1.4 - 0.15 * np.arange(10)))
    assert ub[0] == 1.4 and ub[-1] == 0.5
    np.testing.assert_array_equal(lb, -1.5)


def test_envelope_mirrors_for_a_raised_reverse_limit():
    lb, ub = speed_box_envelope(-2.0, (-1.0, 1.5), (-3.0, 2.0), 0.1, 6)
    np.testing.assert_allclose(lb, np.minimum(-1.0, -2.0 + 0.1 * np.arange(6)))
    np.testing.assert_array_equal(ub, 1.5)


def test_envelope_without_an_accel_box_contains_v0_at_every_stage():
    lb, ub = speed_box_envelope(1.4, (-1.5, 0.5), (0.0, 0.0), 0.1, 4)
    np.testing.assert_array_equal(ub, 1.4)


def test_envelope_under_a_hard_jerk_bound_stays_reachable():
    # From a_prev = +1, deceleration ramps at 10 m/s^3: a = 0, -1, -2, -3, -3, ...
    lb, ub = speed_box_envelope(1.4, (-1.5, 0.5), (-3.0, 3.0), 0.1, 7,
                                jerk_bound=(-10.0, 10.0), a_prev=1.0)
    v_brake = 1.4 + 0.1 * np.concatenate(([0.0], np.cumsum([0.0, -1.0, -2.0, -3.0, -3.0, -3.0])))
    np.testing.assert_allclose(ub, np.maximum(0.5, v_brake + 0.5 * (1.4 - v_brake)))
    assert np.all(ub >= v_brake - 1e-12)  # the hardest braking plan always fits
    assert ub[1] == pytest.approx(1.4)  # a = 0 is the most the first step can brake


def test_envelope_respects_a_narrower_stage0_accel_box():
    # A slew box around a_prev = +3 lets stage 0 brake to +2.9 at most.
    lb, ub = speed_box_envelope(1.4, (-1.5, 0.5), (-3.0, 3.0), 0.1, 4,
                                stage0_acc_bound=(2.9, 3.0))
    v_brake = 1.4 + 0.1 * np.array([0.0, 2.9, 2.9 - 3.0, 2.9 - 6.0])
    np.testing.assert_allclose(ub, np.maximum(0.5, v_brake + 0.5 * np.maximum(0, 1.4 - v_brake)))
    assert ub[1] > 1.4  # stage 1 cannot be below v0, so neither is its bound


def test_envelope_at_times_matches_the_stage_envelope_on_the_grid():
    times = DT * np.arange(6)
    np.testing.assert_allclose(
        speed_box_envelope_at(1.4, (-1.5, 0.5), (-3.0, 2.0), times),
        speed_box_envelope(1.4, (-1.5, 0.5), (-3.0, 2.0), DT, 6))


# ----------------------------------------------------------------------------- backends


def _drop_problem():
    """Cruise at 1.4 m/s with a reference that still pulls forward at 3 m/s.

    This is the closed-loop failure case: the cost wants speed, so only the speed box
    can make the plan slow down after a live ``max_speed`` drop to 0.5 m/s.
    """
    x0 = np.array([0.0, 0.0, 1.4, 0.0])
    xref = np.zeros((4, H + 1))
    xref[2] = 3.0
    xref[0] = 1.4 * DT + np.arange(H + 1) * 3.0 * DT
    return x0, xref, np.zeros(2)


def _assert_plan_within(x_sequence, v0, envelope, last=H - 1):
    """``last`` is the last bounded stage: N for CasADi, N-1 for acados and do-mpc."""
    v = np.asarray(x_sequence[2], dtype=float)
    assert v[0] == pytest.approx(v0)  # the measured speed reaches the solver unclipped
    assert v[1] < v0 - 1e-3  # the applied first command brakes; holding v0 is excluded
    assert np.all(v[1:last + 1] <= envelope[1:last + 1] + 1e-5)
    assert np.all(np.diff(v[:H]) <= 1e-5)  # it slows down, against a reference at 3 m/s


def _assert_plan_brakes_to(x_sequence, v0, hi, decel, last=H - 1):
    envelope = np.maximum(hi, v0 - 0.5 * decel * DT * np.arange(H + 1))
    _assert_plan_within(x_sequence, v0, envelope, last)
    assert x_sequence[2][H - 1] <= hi + 1e-5


def _drive_after_a_drop(adapter, hi=0.5, ticks=6):
    """Cruise one tick, drop ``max_speed`` to ``hi``, then apply the plan for ``ticks``.

    The plant is the solver's own one-step prediction, so the measured speed is the
    plan's stage 1 and only the applied first command can move it. Returns the
    measured speeds, starting with the speed at the drop. Six ticks at half of
    -3 m/s^2 bring 1.4 m/s down to 0.5; the run stops there because qrqp returns
    ``Search_Direction_Becomes_Too_Small`` now and then while the speed sits exactly
    on an active bound, with or without a live change.
    """
    x, _, u_prev = _drop_problem()

    def _ref(x):
        xref = np.zeros((4, H + 1))
        xref[2] = 3.0
        xref[0] = x[0] + 1.4 * DT + np.arange(H + 1) * 3.0 * DT
        return xref

    cruise = adapter.solve(x, _ref(x), u_prev)
    assert cruise.is_optimal, cruise.status
    u_prev = np.array([cruise.accel_cmd, cruise.steering_cmd])
    assert u_prev[0] > 0.5  # accelerating toward 3 m/s when the limit drops
    assert adapter.set_bounds((-1.5, hi), (-3.0, 3.0), (-0.4, 0.4))
    speeds = [x[2]]
    for _ in range(ticks):
        result = adapter.solve(x, _ref(x), u_prev)
        assert result.is_optimal, result.status
        x = np.asarray(result.x_sequence[:, 1], dtype=float)
        u_prev = np.array([result.accel_cmd, result.steering_cmd])
        speeds.append(x[2])
    return np.array(speeds), result


def _assert_speed_follows_the_drop(speeds, hi=0.5, decel=3.0):
    """Each tick sheds at least half the reachable speed until the new limit holds."""
    over = speeds[:-1] > hi + 1e-4
    np.testing.assert_array_less(
        speeds[1:][over], np.maximum(hi, speeds[:-1][over] - 0.5 * decel * DT) + 1e-4)
    assert speeds[-1] <= hi + 1e-4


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


@pytest.mark.parametrize('rate_slack', [[1.0, 1.0], None], ids=['soft_rate', 'hard_rate'])
@pytest.mark.parametrize('use_opti,solver_type,solver', [
    (False, 'nlp', 'ipopt'), (False, 'quad', 'qrqp'), (True, 'nlp', 'ipopt')])
def test_casadi_plan_brakes_after_a_live_drop(use_opti, solver_type, solver, rate_slack,
                                              tmp_path):
    """Soft rate rows are the node default (``slack_weights_input_rate`` [1, 1])."""
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi import KinematicMPCCasadi
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi_opti import (
        KinematicMPCCasadiOpti)
    from trajectory_following_ros2.coupled_kinematic_casadi import CasAdiSolverAdapter
    kwargs = dict(horizon=H, sample_time=DT, wheelbase=0.256,
                  x0=np.zeros((4, 1)), u0=np.zeros((2, 1)),
                  Q=np.diag([10.0, 10.0, 10.0, 1.0]), R=np.diag([0.01, 0.01]),
                  Qf=np.diag([10.0, 10.0, 10.0, 1.0]), Rd=np.diag([0.01, 0.01]),
                  vel_bound=(-1.5, 1.5), acc_bound=(-3.0, 3.0),
                  jerk_bound=(-1.5, 1.5),
                  solver_type=solver_type, solver=solver, max_iter=200,
                  slack_weights_u_rate=rate_slack)
    if use_opti:
        ctrl = KinematicMPCCasadiOpti(**kwargs)
    else:
        ctrl = KinematicMPCCasadi(code_gen_directory=str(tmp_path), **kwargs)
    assert ctrl.hard_input_rate == (rate_slack is None)
    adapter = CasAdiSolverAdapter(ctrl, use_opti=use_opti, solver=solver,
                                  vel_bound=(-1.5, 1.5), acc_bound=(-3.0, 3.0))
    x0, xref, u_prev = _drop_problem()
    assert adapter.set_bounds((-1.5, 0.5), (-3.0, 3.0), (-0.4, 0.4))
    result = adapter.solve(x0, xref, u_prev)
    assert result.is_optimal, result.status
    if rate_slack is None:
        # 1.5 m/s^3 lets the deceleration grow by only 0.15 m/s^2 per stage.
        _, envelope = speed_box_envelope(1.4, (-1.5, 0.5), (-3.0, 3.0), DT, H + 1,
                                         jerk_bound=(-1.5, 1.5), a_prev=0.0)
        _assert_plan_within(result.x_sequence, 1.4, envelope, last=H)
        assert result.accel_cmd < 0.0
    else:
        _assert_plan_brakes_to(result.x_sequence, 1.4, 0.5, 3.0, last=H)
        assert result.accel_cmd < -1.0  # the applied command brakes, not just the tail


@pytest.mark.parametrize('use_opti,solver_type,solver', [
    (False, 'nlp', 'ipopt'), (False, 'quad', 'qrqp'), (True, 'nlp', 'ipopt')])
def test_casadi_speed_follows_a_live_drop_in_closed_loop(use_opti, solver_type, solver,
                                                         tmp_path):
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi import KinematicMPCCasadi
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi_opti import (
        KinematicMPCCasadiOpti)
    from trajectory_following_ros2.coupled_kinematic_casadi import CasAdiSolverAdapter
    kwargs = dict(horizon=H, sample_time=DT, wheelbase=0.256,
                  x0=np.zeros((4, 1)), u0=np.zeros((2, 1)),
                  Q=np.diag([10.0, 10.0, 10.0, 1.0]), R=np.diag([0.01, 0.01]),
                  Qf=np.diag([10.0, 10.0, 10.0, 1.0]), Rd=np.diag([0.01, 0.01]),
                  vel_bound=(-1.5, 1.5), acc_bound=(-3.0, 3.0), jerk_bound=(-1.5, 1.5),
                  solver_type=solver_type, solver=solver, max_iter=200,
                  slack_weights_u_rate=[1.0, 1.0])
    if use_opti:
        ctrl = KinematicMPCCasadiOpti(**kwargs)
    else:
        ctrl = KinematicMPCCasadi(code_gen_directory=str(tmp_path), **kwargs)
    adapter = CasAdiSolverAdapter(ctrl, use_opti=use_opti, solver=solver,
                                  vel_bound=(-1.5, 1.5), acc_bound=(-3.0, 3.0))
    speeds, last = _drive_after_a_drop(adapter)
    _assert_speed_follows_the_drop(speeds)
    assert np.all(np.asarray(last.x_sequence[2][1:]) <= 0.5 + 1e-5)  # stage N included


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


def test_acados_speed_box_contains_the_measured_speed_without_an_accel_box():
    from trajectory_following_ros2.coupled_kinematic_acados import AcadosSolverAdapter
    ocp = mock.MagicMock()
    adapter = AcadosSolverAdapter(ocp, horizon=4, wheelbase=0.256, dt=DT,
                                  vel_bound=(-1.5, 0.5), suppress_solver_output=False)
    adapter._apply_speed_box(1.4)  # faster than the limit, input box never given
    ubx = [np.asarray(c.args[2]) for c in ocp.constraints_set.call_args_list if c.args[1] == 'ubx']
    lbx = [np.asarray(c.args[2]) for c in ocp.constraints_set.call_args_list if c.args[1] == 'lbx']
    assert len(ubx) == 3 and all(u == [1.4] for u in ubx) and all(lb == [-1.5] for lb in lbx)
    ocp.reset_mock()
    adapter._apply_speed_box(1.4)  # unchanged box: no writes
    ocp.constraints_set.assert_not_called()
    adapter._apply_speed_box(0.2)  # back inside: the true box again
    assert all(np.asarray(c.args[2]) == [0.5] for c in ocp.constraints_set.call_args_list
               if c.args[1] == 'ubx')


def test_acados_speed_box_is_a_braking_envelope_with_an_accel_box():
    from trajectory_following_ros2.coupled_kinematic_acados import AcadosSolverAdapter
    ocp = mock.MagicMock()
    adapter = AcadosSolverAdapter(ocp, horizon=4, wheelbase=0.256, dt=DT,
                                  u_min=np.array([-3.0, -0.4]), u_max=np.array([3.0, 0.4]),
                                  vel_bound=(-1.5, 1.5), suppress_solver_output=False)
    adapter.set_bounds((-1.5, 0.5), (-3.0, 3.0), (-0.4, 0.4))
    adapter._sync_bounds()
    ocp.reset_mock()
    adapter._apply_speed_box(1.4)
    ubx = {c.args[0]: float(np.asarray(c.args[2])[0])
           for c in ocp.constraints_set.call_args_list if c.args[1] == 'ubx'}
    assert ubx == pytest.approx({1: 1.25, 2: 1.10, 3: 0.95})


def test_acados_envelope_uses_the_ocp_step_not_the_control_period():
    from trajectory_following_ros2.coupled_kinematic_acados import AcadosSolverAdapter
    ocp = mock.MagicMock()
    # prediction_time 0.5 s over N = 25 gives a 0.02 s grid under a 0.05 s control loop;
    # an envelope on 0.05 s would demand -3.75 m/s^2 per grid step.
    adapter = AcadosSolverAdapter(ocp, horizon=4, wheelbase=0.256, dt=0.05, ocp_dt=0.02,
                                  u_min=np.array([-3.0, -0.4]), u_max=np.array([3.0, 0.4]),
                                  vel_bound=(-1.5, 0.5), suppress_solver_output=False)
    adapter._apply_speed_box(1.4)
    ubx = {c.args[0]: float(np.asarray(c.args[2])[0])
           for c in ocp.constraints_set.call_args_list if c.args[1] == 'ubx'}
    assert ubx == pytest.approx({1: 1.37, 2: 1.34, 3: 1.31})


def test_acados_envelope_respects_a_finite_stage0_accel_slew():
    from trajectory_following_ros2.coupled_kinematic_acados import AcadosSolverAdapter
    ocp = mock.MagicMock()
    adapter = AcadosSolverAdapter(ocp, horizon=4, wheelbase=0.256, dt=DT,
                                  u_min=np.array([-3.0, -0.4]), u_max=np.array([3.0, 0.4]),
                                  rate_max=np.array([1.0, 1.0]),
                                  vel_bound=(-1.5, 0.5), suppress_solver_output=False)
    ocp.solve.side_effect = RuntimeError('stop after the bounds are written')
    with pytest.raises(RuntimeError):  # solve() writes the slew box, then the envelope
        adapter.solve(np.array([0.0, 0.0, 1.4, 0.0]), np.zeros((4, 5)), np.array([3.0, 0.0]))
    ubx = {c.args[0]: float(np.asarray(c.args[2])[0])
           for c in ocp.constraints_set.call_args_list if c.args[1] == 'ubx'}
    # Stage 0 brakes to +2.9 m/s^2 at most, so stage 1 cannot be held below v0.
    v_brake = 1.4 + DT * np.cumsum([2.9, -3.0, -3.0])
    expected = v_brake + 0.5 * np.maximum(0.0, 1.4 - v_brake)
    assert [ubx[k] for k in (1, 2, 3)] == pytest.approx(list(np.maximum(0.5, expected)))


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


@pytest.mark.parametrize('model_type', ['discrete', 'continuous'])
def test_dompc_plan_brakes_after_a_live_drop(model_type):
    from trajectory_following_ros2.coupled_kinematic_do_mpc import DoMpcSolverAdapter
    from trajectory_following_ros2.do_mpc.mpc_setup import initialize_mpc_problem
    _, ctrl, _ = initialize_mpc_problem(
        reference_path=None, horizon=H, sample_time=DT, Q=np.diag([10.0, 10.0, 10.0, 1.0]),
        R=np.diag([0.01, 0.01]), Qf=np.diag([10.0, 10.0, 10.0, 1.0]), Rd=np.diag([0.01, 0.01]),
        vel_min=-1.5, vel_max=1.5, acc_min=-3.0, acc_max=3.0, model_type=model_type,
        compile_model=False, jit_compilation=False, max_iterations=300)
    adapter = DoMpcSolverAdapter(ctrl, vel_bound=(-1.5, 1.5), acc_bound=(-3.0, 3.0))
    x0, xref, u_prev = _drop_problem()
    adapter.initialize(x0)
    adapter.set_bounds((-1.5, 0.5), (-3.0, 3.0), (-0.4, 0.4))
    result = adapter.solve(x0, xref, u_prev)
    assert result.is_optimal
    _assert_plan_brakes_to(result.x_sequence, 1.4, 0.5, 3.0)
    mpc = ctrl.mpc
    times = ctrl.state_point_times()
    _, ub = speed_box_envelope_at(1.4, (-1.5, 0.5), (-3.0, 3.0), times)
    for k in range(1, H):
        v = np.array([float(mpc.opt_x_num['_x', k, 0, p, 'vel']) for p in range(times.shape[1])])
        assert np.all(v <= ub[k - 1] + 1e-5)  # every collocation point, at its own time
        # Speed is linear in time within a stage (v' = a), which pins the point times.
        a = float(mpc.opt_x_num['_u', k - 1, 0, 'acc'])
        np.testing.assert_allclose(v, result.x_sequence[2][k - 1] + a * (times[k - 1] - (k - 1) * DT),
                                   atol=1e-6)


@pytest.mark.parametrize('model_type', ['discrete', 'continuous'])
def test_dompc_speed_follows_a_live_drop_in_closed_loop(model_type):
    from trajectory_following_ros2.coupled_kinematic_do_mpc import DoMpcSolverAdapter
    from trajectory_following_ros2.do_mpc.mpc_setup import initialize_mpc_problem
    _, ctrl, _ = initialize_mpc_problem(
        reference_path=None, horizon=H, sample_time=DT, Q=np.diag([10.0, 10.0, 10.0, 1.0]),
        R=np.diag([0.01, 0.01]), Qf=np.diag([10.0, 10.0, 10.0, 1.0]), Rd=np.diag([0.01, 0.01]),
        vel_min=-1.5, vel_max=1.5, acc_min=-3.0, acc_max=3.0, model_type=model_type,
        compile_model=False, jit_compilation=False, max_iterations=300)
    adapter = DoMpcSolverAdapter(ctrl, vel_bound=(-1.5, 1.5), acc_bound=(-3.0, 3.0))
    adapter.initialize(_drop_problem()[0])
    speeds, _ = _drive_after_a_drop(adapter)
    _assert_speed_follows_the_drop(speeds)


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
