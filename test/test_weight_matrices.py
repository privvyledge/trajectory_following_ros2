"""Cost-weight interpretation and full-matrix costs across the MPC backends.

Each backend test evaluates the cost expression the backend actually builds and compares
it with ``0.5 * e.T @ W @ e`` computed in numpy, using full (coupled) weight matrices, so
a backend that silently dropped the off-diagonal entries would fail.
"""
from types import SimpleNamespace
from unittest import mock

import casadi
import numpy as np
import pytest

from trajectory_following_ros2.utils import mpc_weight_utils as wu


def _spd(n, seed, rho=0.4):
    """A symmetric positive-definite matrix with clearly non-zero off-diagonals."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return a @ a.T + rho * np.eye(n)


def _wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# ----------------------------------------------------------------------------- parser

def test_vector_forms_and_row_major_reshape():
    d, info = wu.weight_matrix([1.0, 2.0, 3.0, 4.0], 4, 'Q')
    np.testing.assert_array_equal(d, np.diag([1.0, 2.0, 3.0, 4.0]))
    assert info.source == 'diagonal' and not info.is_warning
    col, _ = wu.weight_matrix(np.array([[1.0], [2.0]]), 2, 'R')
    np.testing.assert_array_equal(col, np.diag([1.0, 2.0]))
    m = np.array([[2.0, 0.5], [0.5, 1.0]])
    for form in (m.ravel(), m.ravel()[None, :], m.ravel()[:, None], m):
        got, info = wu.weight_matrix(form, 2, 'R')
        np.testing.assert_array_equal(got, m)
        assert info.off_diagonal and info.is_warning


@pytest.mark.parametrize('bad', [[1.0, 2.0, 3.0], np.ones((2, 3)), np.ones((3, 3)), [[1.0]]])
def test_unrecognised_shapes_are_rejected(bad):
    with pytest.raises(ValueError, match='expected 2 values'):
        wu.weight_matrix(bad, 2, 'R')


def test_non_finite_and_negative_floor_are_rejected():
    with pytest.raises(ValueError, match='non-finite'):
        wu.weight_matrix([1.0, np.nan], 2, 'R')
    with pytest.raises(ValueError, match='psd_floor'):
        wu.weight_matrix([1.0, 1.0], 2, 'R', psd_floor=-1.0)


def test_asymmetric_matrix_is_replaced_by_its_symmetric_part():
    a = np.array([[2.0, 1.0], [0.0, 3.0]])
    got, info = wu.weight_matrix(a, 2, 'R')
    np.testing.assert_allclose(got, [[2.0, 0.5], [0.5, 3.0]])
    assert info.symmetrized
    e = np.array([0.3, -1.2])
    assert e @ a @ e == pytest.approx(e @ got @ e)  # the cost is unchanged


def test_indefinite_matrix_is_rejected_by_default():
    with pytest.raises(ValueError, match='not positive semidefinite'):
        wu.weight_matrix([[1.0, 2.0], [2.0, 1.0]], 2, 'R')  # eigenvalues 3, -1
    with pytest.raises(ValueError, match='not positive semidefinite'):
        wu.weight_matrix([1.0, -0.5], 2, 'R')


def test_projection_is_the_frobenius_nearest_psd_matrix():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(4, 4))
    b = 0.5 * (a + a.T)
    w, v = np.linalg.eigh(b)
    assert w[0] < 0
    got, info = wu.weight_matrix(a, 4, 'Q', psd_projection=True)
    np.testing.assert_allclose(got, (v * np.maximum(w, 0.0)) @ v.T, atol=1e-12)
    assert info.projected and info.symmetrized
    assert info.clipped_eigenvalues == pytest.approx(w[w < 0].tolist())
    # Nearest: no PSD matrix from random perturbations of the answer is closer to b.
    best = np.linalg.norm(got - b)
    for _ in range(200):
        p = rng.normal(size=(4, 4))
        cand = got + 1e-2 * (p @ p.T)  # stays PSD
        assert np.linalg.norm(cand - b) >= best - 1e-12
    floored, _ = wu.weight_matrix(a, 4, 'Q', psd_projection=True, psd_floor=0.1)
    assert np.min(np.linalg.eigvalsh(floored)) == pytest.approx(0.1)


def test_psd_matrix_with_zero_eigenvalues_is_left_alone_even_with_a_floor():
    q = np.diag([1.0, 0.0, 2.0, 0.0])
    got, info = wu.weight_matrix(q, 4, 'Q', psd_projection=True, psd_floor=0.5)
    np.testing.assert_array_equal(got, q)
    assert not info.projected


def test_param_vector_is_column_major_for_casadi_reshape():
    m = np.arange(4.0).reshape(2, 2)
    np.testing.assert_array_equal(
        np.asarray(casadi.reshape(casadi.DM(wu.weight_param_vector(m)), 2, 2)), m)


def test_log_weight_info_levels():
    logger = mock.MagicMock(spec=['info', 'warn'])
    wu.log_weight_info(logger, wu.weight_matrix([1.0, 1.0], 2, 'R')[1])
    logger.info.assert_called_once()
    wu.log_weight_info(logger, wu.weight_matrix([[1.0, 0.2], [0.2, 1.0]], 2, 'R')[1])
    logger.warn.assert_called_once()


# ----------------------------------------------------------------------------- base_tracker

def test_base_tracker_parse_weights_full_diag_and_rejection():
    from trajectory_following_ros2.base_tracker import BaseTrajectoryTracker
    logger = mock.MagicMock()
    fake = SimpleNamespace(NX=4, NU=2, get_logger=lambda: logger)
    q = _spd(4, 0)
    params = {'Q': q.ravel().tolist(), 'R': [0.1, 0.2], 'Rd': [1.0, 0.3, 0.3, 2.0], 'Qf': [],
              'weight_psd_projection': False, 'weight_psd_floor': 0.0}
    Q, R, Rd, Qf = BaseTrajectoryTracker._parse_weights(fake, params.get)
    np.testing.assert_allclose(Q, q)
    np.testing.assert_array_equal(R, np.diag([0.1, 0.2]))
    np.testing.assert_array_equal(Rd, [[1.0, 0.3], [0.3, 2.0]])
    np.testing.assert_array_equal(Qf, Q)  # empty Qf = same as Q
    params['R'] = [1.0, 2.0, 2.0, 1.0]  # indefinite
    with pytest.raises(ValueError):
        BaseTrajectoryTracker._parse_weights(fake, params.get)
    params['weight_psd_projection'] = True
    _, R, _, _ = BaseTrajectoryTracker._parse_weights(fake, params.get)
    assert np.min(np.linalg.eigvalsh(R)) >= -1e-12


# ----------------------------------------------------------------------------- backends

N = 3
Q, R, QF, RD = _spd(4, 1), _spd(2, 2), _spd(4, 3), _spd(2, 4)


def _expected_cost(z, zref, u, u_prev, uref=None):
    """0.5 * sum of e'Qe + u'Ru + du'Rd du over stages + e_N' Qf e_N (heading wrapped)."""
    cost = 0.0
    for k in range(N):
        e = z[:, k] - zref[:, k]
        e[3] = _wrap(e[3])
        du = u[:, k] - (u_prev if k == 0 else u[:, k - 1])
        uu = u[:, k] if uref is None else u[:, k] - uref
        cost += e @ Q @ e + uu @ R @ uu + du @ RD @ du
    e = z[:, N] - zref[:, N]
    e[3] = _wrap(e[3])
    return 0.5 * (cost + e @ QF @ e)


def _random_problem(seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(4, N + 1))
    zref = rng.normal(size=(4, N + 1))
    zref[3] += 3.0  # heading errors straddle +/-pi, so the wrap matters
    return z, zref, rng.normal(size=(2, N)), rng.normal(size=2)


def test_casadi_function_formulation_uses_full_matrices(tmp_path):
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi import KinematicMPCCasadi
    ctrl = KinematicMPCCasadi(
        horizon=N, sample_time=0.05, wheelbase=0.256,
        x0=np.zeros((4, 1)), u0=np.zeros((2, 1)), Q=Q, R=R, Qf=QF, Rd=RD,
        solver_type='nlp', solver='ipopt', slack_weights_u_rate=None, max_iter=50,
        code_gen_directory=str(tmp_path))
    f = casadi.Function('J', [ctrl.z_dv, ctrl.u_dv, ctrl.z_ref, ctrl.u_prev, ctrl.Q_sym,
                              ctrl.R_sym, ctrl.Qf_sym, ctrl.Rd_sym], [ctrl.objective])
    z, zref, u, u_prev = _random_problem(0)
    w = [wu.weight_param_vector(m) for m in (Q, R, QF, RD)]
    got = float(f(z, u, zref, u_prev, *w))
    assert ctrl._lift_cost is False  # IPOPT path keeps the plain quadratic form
    assert got == pytest.approx(_expected_cost(z, zref, u, u_prev), rel=1e-10)
    np.testing.assert_allclose(ctrl.weight_parameter_values(), np.concatenate(w))


def test_casadi_opti_formulation_uses_full_matrices_and_set_weights():
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi_opti import (
        KinematicMPCCasadiOpti)
    ctrl = KinematicMPCCasadiOpti(horizon=N, sample_time=0.05, Q=np.eye(4), R=np.eye(2),
                                  Qf=np.eye(4), Rd=np.eye(2), max_iter=50)
    ctrl.set_weights(Q, R, RD, QF)  # the weights are Opti parameters now
    np.testing.assert_allclose(ctrl.Q_value, Q)
    np.testing.assert_allclose(ctrl.Rd_value, RD)
    z, zref, u, u_prev = _random_problem(1)
    named = [ctrl.z_dv, ctrl.u_dv, ctrl.z_ref, ctrl.previous_input,
             ctrl.Q, ctrl.R, ctrl.Qf, ctrl.Rd]
    # The original u_rate_dv variable stays in the graph although every row of it is
    # overwritten by an expression in objective_function_setup; its value cannot
    # reach the cost, so it (and anything else unnamed) is fed zeros.
    known = {s.name() for s in named}
    extra = [s for s in casadi.symvar(ctrl.cost) if s.name() not in known]
    f = casadi.Function('J', named + extra, [ctrl.cost])
    # Opti's reference holds stages 1..N (z_ref[i] pairs with z_dv[i + 1]).
    got = f(z.T, u.T, zref[:, 1:].T, u_prev, Q, R, QF, RD,
            *[np.zeros(s.shape) for s in extra])
    expected = 0.0
    for i in range(N):
        e = z[:, i + 1] - zref[:, i + 1]
        e[3] = _wrap(e[3])
        expected += e @ Q @ e
    for i in range(N - 1):  # Opti's input cost skips the last stage
        expected += u[:, i] @ R @ u[:, i]
    du = np.diff(np.hstack([u_prev[:, None], u]), axis=1)
    expected += sum(du[:, i] @ RD @ du[:, i] for i in range(N))
    e = z[:, N] - zref[:, N]
    e[3] = _wrap(e[3])
    expected = 0.5 * (expected + e @ QF @ e)
    assert float(got) == pytest.approx(expected, rel=1e-10)


def test_acados_external_cost_uses_full_matrices():
    from trajectory_following_ros2.acados import acados_settings as mod
    with mock.patch.object(mod, 'AcadosOcpSolver', mock.MagicMock()):
        _, _, _, ocp, has_wp = mod.acados_settings(
            Tf=N * 0.05, N=N, x0=np.zeros(4), scale_cost=False, Q=Q, R=R, Qe=QF, Rd=RD,
            cost_module='EXTERNAL', cost_module_e='EXTERNAL', generate=False, build=False,
            with_cython=False)
    assert has_wp
    m = ocp.model
    stage = casadi.Function('l', [m.x, m.u, m.p], [m.cost_expr_ext_cost])
    term = casadi.Function('m', [m.x, m.p], [m.cost_expr_ext_cost_e])
    rng = np.random.default_rng(2)
    x, u, zref, uref = rng.normal(size=4), rng.normal(size=2), rng.normal(size=4), rng.normal(size=2)
    zref[3] += 3.0
    u_prev = rng.normal(size=2)
    weights = np.concatenate([wu.weight_param_vector(mat) for mat in (Q, R, QF, RD)])
    p = np.concatenate([[0.256], zref, uref, np.zeros(4), u_prev, weights])
    assert p.size == m.p.size1()
    e = x - zref
    e[3] = _wrap(e[3])
    eu, du = u - uref, u - u_prev
    assert float(stage(x, u, p)) == pytest.approx(
        0.5 * (e @ Q @ e + eu @ R @ eu) + 0.5 * du @ RD @ du, rel=1e-10)
    assert float(term(x, p)) == pytest.approx(0.5 * e @ QF @ e, rel=1e-10)


def test_dompc_cost_uses_full_matrices_and_rejects_coupled_rd():
    from trajectory_following_ros2.do_mpc.mpc_setup import initialize_mpc_problem
    _, ctrl, _ = initialize_mpc_problem(
        reference_path=None, horizon=N, sample_time=0.05, Q=Q, R=R, Qf=QF,
        Rd=np.diag([1.0, 2.0]), model_type='discrete', compile_model=False,
        jit_compilation=False)
    model, mpc = ctrl.model, ctrl.mpc
    rng = np.random.default_rng(4)
    xv, uv = rng.normal(size=4), rng.normal(size=2)
    ref = rng.normal(size=4)
    ref[3] += 3.0
    tvp = model._tvp(0)
    tvp['x_ref'], tvp['y_ref'], tvp['vel_ref'], tvp['psi_ref'] = ref
    tvp['Q'], tvp['R'], tvp['Qf'] = Q, R, QF
    zeros = [model._z(0), model._p(0)]
    e = xv - ref
    e[3] = _wrap(e[3])
    assert float(mpc.lterm_fun(xv, uv, zeros[0], tvp, zeros[1])) == pytest.approx(
        e @ Q @ e + uv @ R @ uv, rel=1e-10)
    assert float(mpc.mterm_fun(xv, tvp, zeros[1])) == pytest.approx(
        e @ QF @ e, rel=1e-10)
    with pytest.raises(ValueError, match='diagonal Rd'):
        ctrl.set_weights(Q, R, [[1.0, 0.2], [0.2, 1.0]], QF)


def test_acados_stale_compiled_solver_is_refused(tmp_path):
    import json
    from trajectory_following_ros2.acados.acados_settings import (
        check_compiled_parameter_count)
    cfg = tmp_path / 'ocp.json'
    check_compiled_parameter_count(str(cfg), 40)  # no previous build: acados reports it
    cfg.write_text(json.dumps({'dims': {'np': 40}}))
    check_compiled_parameter_count(str(cfg), 40)
    cfg.write_text(json.dumps({'dims': {'np': 12}}))  # the pre-matrix weight layout
    with pytest.raises(RuntimeError, match='generate_mpc_model:=True'):
        check_compiled_parameter_count(str(cfg), 40)


def test_casadi_adapter_warns_on_coupled_weights_only_for_sqpmethod():
    from trajectory_following_ros2.coupled_kinematic_casadi import CasAdiSolverAdapter
    ctrl, log = mock.Mock(), mock.Mock()
    diag = (np.eye(4), np.eye(2), np.eye(2), np.eye(4))
    adapter = CasAdiSolverAdapter(ctrl, warn_coupled_weights=True, logger=log,
                                  initial_weights=diag)
    log.warn.assert_not_called()
    adapter.set_weights(Q, R, np.eye(2), np.eye(4))
    assert log.warn.call_count == 1 and 'Q/R' in log.warn.call_args[0][0]
    ctrl.set_weights.assert_called_once()
    quiet = CasAdiSolverAdapter(ctrl, warn_coupled_weights=False, logger=log,
                                initial_weights=(Q, R, RD, QF))
    quiet.set_weights(Q, R, RD, QF)
    assert log.warn.call_count == 1


# ------------------------------------------------------------------ sqpmethod cost lifting

def test_weight_factor_reconstructs_coupled_diagonal_and_singular_weights():
    for m in (_spd(4, 5), np.diag([4.0, 0.0, 9.0, 1.0]), np.zeros((2, 2)),
              np.outer([1.0, 2.0], [1.0, 2.0])):
        f = wu.weight_factor(m)
        np.testing.assert_allclose(f @ f.T, m, atol=1e-12)
    np.testing.assert_array_equal(wu.weight_factor(np.diag([4.0, 9.0])), np.diag([2.0, 3.0]))


def test_weight_split_keeps_the_largest_uniform_share_of_the_diagonal():
    d, fac = wu.weight_split(np.diag([4.0, 9.0]))
    np.testing.assert_array_equal(d, [4.0, 9.0])
    np.testing.assert_array_equal(fac, np.zeros((2, 2)))
    for m in (_spd(4, 6), np.outer([1.0, 2.0], [1.0, 2.0]), np.diag([0.0, 2.0])):
        d, fac = wu.weight_split(m)
        np.testing.assert_allclose(np.diag(d) + fac @ fac.T, m, atol=1e-12)
        assert np.min(np.linalg.eigvalsh(m - np.diag(d))) >= -1e-10
    rho = 0.3
    equi = np.full((3, 3), rho) + (1 - rho) * np.eye(3)
    np.testing.assert_allclose(wu.weight_split(equi)[0], [1 - rho] * 3)


def _sqp_controller(tmp_path, weights, lift):
    from trajectory_following_ros2.casadi.kinematic_mpc_casadi import KinematicMPCCasadi
    q, r, qf, rd = weights
    return KinematicMPCCasadi(
        horizon=N, sample_time=0.05, wheelbase=0.256,
        x0=np.zeros((4, 1)), u0=np.zeros((2, 1)), Q=q, R=r, Qf=qf, Rd=rd,
        solver_type='quad', solver='qrqp', slack_weights_u_rate=None, max_iter=100,
        code_gen_mode='none', code_gen_directory=str(tmp_path), lift_coupled_weights=lift)


def _solve_u(ctrl):
    ref = np.zeros((4, N + 1))
    ref[0] = 0.05 * np.arange(N + 1)
    ref[1] = 0.1
    ref[2] = 1.0
    ctrl.update(state=[0.0, 0.0, 0.5, 0.05], ref_traj=ref.tolist(), previous_input=[0.0, 0.0])
    sol = ctrl.solve()
    assert sol['solver_status']
    return sol['u_mpc']


def test_sqpmethod_lifts_coupled_weights_to_the_same_cost_and_solution(tmp_path):
    coupled = (Q, R, QF, RD)
    lifted = _sqp_controller(tmp_path / 'lift', coupled, True)
    plain = _sqp_controller(tmp_path / 'plain', coupled, False)
    assert lifted._lift_cost is True and plain._lift_cost is False

    # With w at its target L'e the lifted objective is the original cost.
    j = casadi.substitute(lifted.objective, lifted.w_dv, lifted.lift_target())
    f = casadi.Function('J', [lifted.z_dv, lifted.u_dv, lifted.z_ref, lifted.u_prev,
                              lifted.L_sym], [j])
    z, zref, u, u_prev = _random_problem(0)
    lift_values = np.concatenate([np.concatenate([d, wu.weight_param_vector(fac)])
                                  for d, fac in map(wu.weight_split, (Q, R, QF, RD))])
    assert float(f(z, u, zref, u_prev, lift_values)) == pytest.approx(
        _expected_cost(z, zref, u, u_prev), rel=1e-10)

    # Both stop at sqpmethod's 1e-6 primal/dual tolerances, not at the exact optimum.
    np.testing.assert_allclose(_solve_u(lifted), _solve_u(plain), rtol=0, atol=1e-5)
    # Runtime weight changes reach the factor parameters without a rebuild.
    diag = (np.diag([2.0, 3.0, 0.5, 1.0]), np.diag([0.1, 0.2]), np.zeros((4, 4)),
            np.diag([1.0, 0.5]))
    lifted.set_weights(diag[0], diag[1], diag[3], diag[2])
    plain.set_weights(diag[0], diag[1], diag[3], diag[2])
    np.testing.assert_allclose(_solve_u(lifted), _solve_u(plain), rtol=0, atol=1e-5)


def test_sqpmethod_keeps_diagonal_weights_unlifted(tmp_path):
    diag = (np.eye(4), np.eye(2), np.eye(4), np.eye(2))
    assert _sqp_controller(tmp_path, diag, True)._lift_cost is False
