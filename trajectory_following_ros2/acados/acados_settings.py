"""
Source:
    * https://github.com/acados/acados/blob/master/docs/problem_formulation/problem_formulation_ocp_mex.pdf
    * https://docs.google.com/spreadsheets/d/1rVRycLnCyaWJLwnV47u30Vokp7vRu68og3OhlDbSjDU/edit#gid=959941492

See:
    * https://github.com/commaai/openpilot/blob/master/selfdrive/controls/lib/lateral_mpc_lib/lat_mpc.py
    * https://github.com/commaai/openpilot/blob/master/selfdrive/controls/tests/test_lateral_mpc.py
    * https://github.com/mlab-upenn/mpcc/blob/master/scripts/acados/models.py
    * https://github.com/duynamrcv/quadrotor_acados/blob/master/controller.py#L86

Perfomance Tips:
    * https://discourse.acados.org/t/solver-runs-slower-in-nvidia-jetson-tx2-platform/531/2

Todo: get actuation limit values from arguments instead of hardcoding in the imported model
"""
import json
import os

import numpy as np
import scipy.linalg
import casadi

from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from trajectory_following_ros2.acados.kinematic_model import kinematic_model
from trajectory_following_ros2.utils.mpc_weight_utils import weight_matrix, weight_param_vector


def obstacle_slack_penalties(n_constraints, linear_weight, quadratic_weight):
    """Return acados lower/upper slack cost vectors for keep-out constraints."""
    zeros = np.zeros(n_constraints)
    return {
        'zl': linear_weight * np.ones(n_constraints),
        'zu': zeros.copy(),
        'Zl': quadratic_weight * np.ones(n_constraints),
        'Zu': zeros.copy(),
    }


def check_compiled_parameter_count(json_file, expected_np):
    """Refuse to load a compiled solver whose parameter vector has a different length.

    Without a rebuild, the existing shared library is loaded against freshly generated
    code. If its parameter count differs (cost-weight layout, ``num_obstacles``), the
    generated ``acados_update_params`` calls ``exit(1)`` on the first ``set(j, 'p')``,
    which kills the process with a message that never mentions regenerating. The json
    left by the previous generation records the count that library was compiled with.
    A missing or unreadable json is left for acados to report.
    """
    if not os.path.isfile(json_file):
        return
    try:
        with open(json_file) as f:
            compiled_np = int(json.load(f)['dims']['np'])
    except (OSError, ValueError, KeyError, TypeError):
        return
    if compiled_np != int(expected_np):
        raise RuntimeError(
            f'The compiled acados solver ({json_file}) takes {compiled_np} parameters but '
            f'this configuration needs {int(expected_np)}. It was built by an older code '
            'version or a different configuration (cost-weight layout, num_obstacles). '
            'Relaunch with generate_mpc_model:=True to rebuild it.')


def acados_settings(Tf, N, x0=None, scale_cost=True,
                    Q=None, R=None, Qe=None, Rd=None,
                    wheelbase=0.256,
                    vel_min=None, vel_max=None,
                    acc_min=None, acc_max=None,
                    delta_min=None, delta_max=None,
                    cost_module='external', cost_module_e='external',
                    qp_solver='PARTIAL_CONDENSING_HPIPM',
                    nlp_solver_type='SQP_RTI',
                    integrator_type='ERK',
                    qp_solver_cond_N=None,
                    generate=True, build=True, with_cython=True,
                    num_iterations=10, tolerance=1e-6,
                    mpc_config_file="kinematic_bicycle_acados_ocp.json",
                    code_export_directory="c_generated_code",
                    num_obstacles=0, ego_radius=1.0, safe_distance=0.5,
                    obstacle_slack_weight=100.0,
                    obstacle_slack_quadratic_weight=0.0,
                    ego_disc_offsets=(0.0,)):
    # generate = True  # generates the OCP and stores in the json file
    # build = True  # builds/compiles the model and stores in code_export_directory
    # the cython version is faster than bare C because there is no call overhead as opposed to the C code call overhead
    # todo: get constraints and max iterations

    # create render arguments
    ocp = AcadosOcp()

    # export model. Pass dt=Tf/N so the model carries a DISCRETE (RK4) one-step
    # map; acados only uses it when integrator_type='DISCRETE'.
    model, constraint = kinematic_model(dt=Tf / N)

    # Override constraint bounds from ROS params (fall back to kinematic_model defaults if None)
    if vel_min is not None:
        model.vel_min = vel_min
    if vel_max is not None:
        model.vel_max = vel_max
    if acc_min is not None:
        model.acc_min = acc_min
    if acc_max is not None:
        model.acc_max = acc_max
    if delta_min is not None:
        model.delta_min = delta_min
    if delta_max is not None:
        model.delta_max = delta_max

    # define acados ODE
    model_ac = AcadosModel()
    model_ac.f_impl_expr = model.f_impl_expr
    model_ac.f_expl_expr = model.f_expl_expr
    model_ac.x = model.x
    model_ac.xdot = model.xdot
    model_ac.u = model.u
    model_ac.z = model.z
    if model.disc_dyn_expr is not None:
        # Only consumed by acados when integrator_type='DISCRETE'; harmless otherwise.
        model_ac.disc_dyn_expr = model.disc_dyn_expr

    if num_obstacles > 0:
        _obs_states = casadi.SX.sym('obs_states', 3 * num_obstacles)
        _ego_r = casadi.SX.sym('ego_radius_p', 1)
        model_ac.p = casadi.vertcat(model.p, _obs_states, _ego_r)
    else:
        model_ac.p = model.p

    _has_weight_params = (cost_module.lower() == 'external'
                          and cost_module_e.lower() == 'external')
    if _has_weight_params:
        # Full n x n weight parameters (column-major, see weight_param_vector) so the
        # cost can couple error components and runtime updates need no regeneration.
        _nx, _nu = model.x.size()[0], model.u.size()[0]
        _Q_sym = casadi.SX.sym('Q', _nx * _nx)
        _R_sym = casadi.SX.sym('R', _nu * _nu)
        _Qe_sym = casadi.SX.sym('Qe', _nx * _nx)
        _Rd_sym = casadi.SX.sym('Rd', _nu * _nu)
        model_ac.p = casadi.vertcat(model_ac.p, _Q_sym, _R_sym, _Qe_sym, _Rd_sym)
        _Q_mat = casadi.reshape(_Q_sym, _nx, _nx)
        _R_mat = casadi.reshape(_R_sym, _nu, _nu)
        _Qe_mat = casadi.reshape(_Qe_sym, _nx, _nx)
        _Rd_mat = casadi.reshape(_Rd_sym, _nu, _nu)

    model_ac.name = model.name
    ocp.model = model_ac

    # # define constraint
    # ocp.model.con_h_expr = constraint.expr  # enable for soft/non linear constraints

    # dimensions
    nx = model.x.size()[0]  # number of states
    nu = model.u.size()[0]  # number of inputs
    nparams = model.p.size()[0]  # number of parameter
    ny = nx + nu  # number of outputs is the concatenation of x and u
    ny_e = nx  # number of residuals in Mayer term

    nsbx = 0  # (Default: 1) number of soft state bounds
    nh = 0  # (Default: constraint.expr.shape[0]) number of nonlinear constraints
    nsh = nh  # number of soft nonlinear constraints
    ns = nsh + nsbx  # total number of slacks at stages (1, N-1)

    # discretization
    ocp.dims.N = N  # prediction horizon (depracated)
    ocp.solver_options.N_horizon = N  # prediction horizon

    # set cost
    '''
    Tested with scale_cost = True
    Q = np.diag([100.0, 100.0, 1000.0, 0.001])), np.diag(100000.0, 100000.0, 1.0, 1.0])
    R = np.diag([1., 10.]), np.diag([1000., 10000.])
    Qe = np.diag([0.0, 0.0, 0.0, 10.0])
    '''
    # todo: initialize with nx, nu sizes
    if Q is None:
        Q = np.diag([100.0, 100.0, 1000.0, 0.001])  # np.diag(100000.0, 100000.0, 1.0, 1.0])

    # R = np.eye(nu)
    # R[0, 0] = 1e-3
    # R[1, 1] = 5e-3
    if R is None:
        R = np.diag([1., 10.])  # np.diag([1000., 10000.])

    if Qe is None:
        Qe = np.diag([1000.0, 1000.0, 1.0, 0.0001])  # terminal state  np.diag([5e0, 1e1, 1e-8, 1e-8]), np.zeros((nx, nx)), Q

    if Rd is None:
        Rd = np.diag([1., 10.])  # (optional) for external cost only

    # Any accepted form (diagonal values, full row-major values, matrix) -> validated
    # symmetric PSD matrix; the LS cost types use them in W, EXTERNAL as parameters.
    Q = weight_matrix(Q, nx, 'Q')[0]
    R = weight_matrix(R, nu, 'R')[0]
    Qe = weight_matrix(Qe, nx, 'Qe')[0]
    Rd = weight_matrix(Rd, nu, 'Rd')[0]

    unscale = 1.0
    if scale_cost:
        unscale = N / Tf  # rate = 1 / dt

    W = unscale * scipy.linalg.block_diag(Q, R)
    W_e = Qe / unscale

    # unpack parameters
    # wheelbase = model.p[0]

    zref = model.p[1:(nx + 1)]
    uref = model.p[(nx + 1):(nx + nu + 1)]  # model.p[(nx + nx + 1):(nx + nx + nu + 1)]

    z_k = model.p[(nx + nu + 1):(nx + nu + nx + 1)]   # model.p[(nx + 1):(nx + nx + 1)]
    u_prev = model.p[(nx + nu + nx + 1):(nx + nu + nx + nu + 1)]  # model.p[(nx + nx + nu + 1):(nx + nx + nu + nu + 1)]

    yref = casadi.vertcat(zref, uref)
    ocp.parameter_values = np.array([
        wheelbase,  # wheelbase
        *np.zeros(nx),  # zref
        *np.zeros(nu),  # uref
        *np.zeros(nx),  # zk
        *np.zeros(nu),  # u_prev
    ])
    if num_obstacles > 0:
        ocp.parameter_values = np.concatenate([
            ocp.parameter_values,
            np.ones(3 * num_obstacles) * 1000.0,  # obs_states: far away (won't constrain)
            [ego_radius],
        ])
    if _has_weight_params:
        ocp.parameter_values = np.concatenate([
            ocp.parameter_values,
            weight_param_vector(Q), weight_param_vector(R),
            weight_param_vector(Qe), weight_param_vector(Rd),
        ])

    '''
    LINEAR_LS:
        y = Vx @ x + Vu @ u
        cost =  0.5 * (y.T @ W @ y)
    NONLINEAR_LS:
        y = casadi.symbol(ny, 1)  # or any casadi expression, e.g with/without parameters
        cost = 0.5 * (y.T @ W @ y)
    EXTERNAL:
        y = casadi.vertcat(x, u). Optional
        cost = model.x.T @ Q @ model.x + model.u.T @ R @ model.u
    '''
    Vx = np.zeros((ny, nx))  # x matrix coefficient at intermediate shooting nodes (1 to N-1)
    Vx[:nx, :nx] = np.eye(nx)

    Vu = np.zeros((ny, nu))  # u matrix coefficient at intermediate shooting nodes (1 to N-1). todo
    # for u_k in range(nu):
    #     Vu[nx + u_k, u_k] = 1.0
    Vu[nx:, :] = np.eye(nu)

    Vx_e = np.zeros((ny_e, nx))  # x matrix coefficient for cost at terminal shooting node (N)
    Vx_e[:nx, :nx] = np.eye(nx)

    '''
    Lagrange/stage objective/cost type
    Options: "LINEAR_LS", "NONLINEAR_LS", "EXTERNAL"
    '''
    if cost_module.lower() == "LINEAR_LS".lower():
        # NOTE: the psi residual here is the linear psi - psi_ref. LINEAR_LS is
        # linear by construction (y = Vx@x + Vu@u), so the +/-pi wrap CANNOT be
        # applied in-solver as it is for NONLINEAR_LS/EXTERNAL. Instead the
        # adapter (AcadosSolverAdapter.solve) unwraps the psi reference trajectory
        # and aligns it to the current heading before cost_set('yref', ...), so
        # psi - psi_ref already lies in [-pi, pi]. See coupled_kinematic_acados.py.
        ocp.cost.cost_type = "LINEAR_LS"

        y = Vx @ model.x + Vu @ model.u
        ocp.cost.Vx = Vx
        ocp.cost.Vu = Vu

        ocp.cost.W = W  # weight matrix at intermediate shooting nodes (1 to N-1)

        # set initial reference. Note: will be overwritten
        ocp.cost.yref = np.zeros(ny)  # reference at intermediate shooting nodes (1 to N-1) [ny, 1]

    elif cost_module.lower() == "NONLINEAR_LS".lower():
        ocp.cost.cost_type = "NONLINEAR_LS"

        # The psi entry is expressed as the already-wrapped heading error
        # atan2(sin(psi - psi_ref), cos(psi - psi_ref)) using the psi_ref carried
        # in the zref parameter, so acados' internal y - yref does NOT re-subtract
        # a raw psi. The adapter therefore must set the psi entry of yref to 0
        # (the position/velocity/input entries keep the normal yref reference).
        # Without this the heading error would jump to ~2*pi at +/-pi crossings.
        psi_err = casadi.atan2(casadi.sin(model.x[3] - zref[3]),
                               casadi.cos(model.x[3] - zref[3]))
        y = casadi.vertcat(
                model.x[0], model.x[1], model.x[2], psi_err,
                model.u
        )
        ocp.model.cost_y_expr = y
        ocp.cost.W = W  # weight matrix at intermediate shooting nodes (1 to N-1)

        # set initial reference. Note: will be overwritten
        ocp.cost.yref = np.zeros(ny)  # reference at intermediate shooting nodes (1 to N-1) [ny, 1]

    elif cost_module.lower() == "EXTERNAL".lower():
        ocp.cost.cost_type = "EXTERNAL"
        z_err = model.x - zref
        # Wrap the heading error (state index 3) to [-pi, pi] via atan2(sin, cos).
        # acados forms this residual by plain subtraction, so without wrapping the
        # psi term jumps to ~2*pi whenever psi - psi_ref crosses +/-pi (vehicle
        # traveling in -x), sending the solver the long-way-around gradient and
        # saturating steering. atan2(sin, cos) is correct everywhere and C1-smooth.
        z_err = casadi.vertcat(
            z_err[0], z_err[1], z_err[2],
            casadi.atan2(casadi.sin(z_err[3]), casadi.cos(z_err[3])),
        )
        u_err = model.u - uref
        u_rate_err = model.u - u_prev  # casadi.vertcat(u_rate, casadi.diff(u_dv))  # to pack with horizon
        ocp.model.cost_expr_ext_cost = (
            0.5 * unscale * (casadi.bilin(_Q_mat, z_err, z_err)
                             + casadi.bilin(_R_mat, u_err, u_err))
            + 0.5 * casadi.bilin(_Rd_mat, u_rate_err, u_rate_err)
        )

    else:
        raise AttributeError(f'Invalid cost type ({cost_module}) specified.')

    '''
    Mayer/terminal objective/cost type (does not have to be the same as lagrange)
    Options: "LINEAR_LS", "NONLINEAR_LS", "EXTERNAL"
    '''
    if cost_module_e.lower() == "LINEAR_LS".lower():
        ocp.cost.cost_type_e = "LINEAR_LS"

        ocp.cost.Vx_e = Vx_e
        ocp.cost.W_e = W_e  # weight matrix at terminal shooting node (N)

        # set initial reference. Note: will be overwritten
        ocp.cost.yref_e = np.zeros(ny_e)  # cost reference at terminal shooting node (N)  [nx, 1]

    elif cost_module_e.lower() == "NONLINEAR_LS".lower():
        ocp.cost.cost_type_e = "NONLINEAR_LS"

        # Terminal psi entry is the wrapped heading error (see stage cost above);
        # the adapter zeros the psi entry of yref_e to match.
        psi_err_e = casadi.atan2(casadi.sin(model.x[3] - zref[3]),
                                 casadi.cos(model.x[3] - zref[3]))
        y_e = casadi.vertcat(
                model.x[0], model.x[1], model.x[2], psi_err_e,
        )
        ocp.model.cost_y_expr_e = y_e

        ocp.cost.W_e = W_e  # weight matrix at terminal shooting node (N)
        # set initial reference. Note: will be overwritten
        ocp.cost.yref_e = np.zeros(ny_e)  # cost reference at terminal shooting node (N)  [nx, 1]

    elif cost_module_e.lower() == "EXTERNAL".lower():
        ocp.cost.cost_type_e = "EXTERNAL"
        yref_e = yref[:nx]
        z_err_e = model.x - yref_e
        # Wrap the terminal heading error (index 3) to [-pi, pi]; see stage cost above.
        z_err_e = casadi.vertcat(
            z_err_e[0], z_err_e[1], z_err_e[2],
            casadi.atan2(casadi.sin(z_err_e[3]), casadi.cos(z_err_e[3])),
        )
        ocp.model.cost_expr_ext_cost_e = 0.5 / unscale * casadi.bilin(_Qe_mat, z_err_e, z_err_e)

    else:
        raise AttributeError(f'Invalid cost type ({cost_module_e}) specified.')

    # ocp.cost.zl = 100 * np.ones((ns,))  # gradient wrt lower slack at intermediate shooting nodes (0 to N-1)
    # ocp.cost.zu = 100 * np.ones((ns,))  # gradient wrt upper slack at intermediate shooting nodes (0 to N-1)
    # ocp.cost.Zl = 1 * np.ones((ns,))  # diagonal of Hessian wrt lower slack at intermediate shooting nodes (0 to N-1)
    # ocp.cost.Zu = 1 * np.ones((ns,))  # diagonal of Hessian wrt upper slack at intermediate shooting nodes (0 to N-1)

    # Euclidean obstacle-avoidance nonlinear constraints (stage 0..N-1 via con_h_expr,
    # terminal stage N via con_h_expr_e).  CBF is not supported for acados because the
    # CBF condition h(k+1)-h(k)+γh(k)>=0 links two stages and cannot be expressed in
    # acados's per-stage con_h_expr without augmenting the state vector.
    if num_obstacles > 0:
        # One row per (obstacle, ego collision disc). Disc c sits `offset` ahead of the
        # rear-axle reference point along the heading, so a body extending past the rear
        # axle is covered without inflating ego_radius to the circumscribing radius —
        # which would widen every detour. offsets == (0.0,) reproduces the single
        # reference-point keep-out exactly, one row per obstacle as before.
        _offsets = [float(o) for o in (ego_disc_offsets if len(ego_disc_offsets) else (0.0,))]
        h_exprs = [
            (model.x[0] + offset * casadi.cos(model.x[3]) - _obs_states[3 * j]) ** 2
            + (model.x[1] + offset * casadi.sin(model.x[3]) - _obs_states[3 * j + 1]) ** 2
            - (_ego_r + _obs_states[3 * j + 2] + safe_distance) ** 2
            for j in range(num_obstacles)
            for offset in _offsets
        ]
        h_expr = casadi.vertcat(*h_exprs)
        n_h = len(h_exprs)
        ocp.model.con_h_expr = h_expr    # stages 0..N-1
        ocp.model.con_h_expr_e = h_expr  # stage N (con_h_expr_e uses only model.x, no model.u)

        # One-sided keep-out h = dist^2 - keepout^2 >= 0 (lower-bounded; the upper
        # side is nominally unbounded). Do NOT use 1e15 for the "infinite" upper
        # bound: HPIPM's interior-point barrier cannot scale a box of that magnitude
        # and returns qp_stat=2 (max-iter) on EVERY SQP iteration, so the OCP never
        # converges from standstill even with the obstacle far away and inactive. A
        # finite, well-scaled bound converges cleanly (2 SQP iters). uh sits far above
        # any realistic value yet well below the breakdown: the unseen-obstacle
        # "parked far away" fallback is dist~1000 m -> h~2e6, so uh=1e8 keeps it
        # feasible with ~50x margin.
        #
        # lsh/ush are deliberately left at their zero defaults. In acados BOTH are
        # *lower* bounds on the slacks ("Lower bounds on slacks corresponding to soft
        # lower/upper bounds", zeros by default) — NOT upper bounds. Setting ush=1e15
        # therefore forced the upper-side slack to be >= 1e15, which is the far more
        # plausible source of the HPIPM breakdown than uh itself; anything non-zero
        # here just pushes a slack variable away from 0 for no benefit. Slacks are
        # unbounded above by default, which is what a soft constraint wants.
        _UH = 1e8    # constraint upper bound (>> max realistic dist^2, incl. far-park)
        ocp.constraints.lh = np.zeros(n_h)
        ocp.constraints.uh = np.full(n_h, _UH)
        ocp.constraints.lh_e = np.zeros(n_h)
        ocp.constraints.uh_e = np.full(n_h, _UH)

        ocp.constraints.idxsh = np.arange(n_h, dtype=int)
        ocp.constraints.idxsh_e = np.arange(n_h, dtype=int)

        # Penalize lower slack only (zu/Zu=0: h>=0 cannot be violated from above).
        # The linear term keeps even small margin intrusions expensive. The optional
        # quadratic term makes deep penetration disproportionately expensive without
        # turning the keep-out hard/infeasible when the initial state is already inside.
        slack_cost = obstacle_slack_penalties(
            n_h, obstacle_slack_weight, obstacle_slack_quadratic_weight)
        ocp.cost.zl = slack_cost['zl']
        ocp.cost.zu = slack_cost['zu']
        ocp.cost.Zl = slack_cost['Zl']
        ocp.cost.Zu = slack_cost['Zu']
        ocp.cost.zl_e = slack_cost['zl'].copy()
        ocp.cost.zu_e = slack_cost['zu'].copy()
        ocp.cost.Zl_e = slack_cost['Zl'].copy()
        ocp.cost.Zu_e = slack_cost['Zu'].copy()

    # Input-rate (slew) limiting is NOT generated here. It is applied by
    # AcadosSolverAdapter._apply_input_rate_bound, which tightens the stage-0 input box
    # (lbu/ubu) at runtime each tick — the OCP already box-bounds both inputs at every
    # stage, and acados allows those bounds to be overridden per stage. That needs no
    # generated constraint and no particular acados version.
    #
    # A previous revision built this as a soft stage-0 nonlinear constraint
    # (con_h_expr_0 + idxsh_0/zl_0/Zl_0). It never took effect: stage-0 nonlinear
    # constraints did not exist in this acados version, so every one of those
    # assignments silently created an unread attribute on a plain Python object while
    # the node logged the feature as ON. If you upgrade to an acados that supports
    # con_h_expr_0, note that setting it also OVERRIDES stage 0's con_h_expr — which
    # carries the obstacle keep-out above — so the two cannot simply coexist.

    # setting constraints
    ocp.constraints.constr_type = 'BGH'  # b: box/decision variables, g: dynamics, h:nonlinear constraints
    ocp.constraints.lbx = np.array([model.vel_min])  # state lower bound
    ocp.constraints.ubx = np.array([model.vel_max])  # state upper bound
    ocp.constraints.idxbx = np.array([2])  # velocity only; psi is unconstrained (continuous integrator state)

    ocp.constraints.lbu = np.array([model.acc_min, model.delta_min])  # input lower bound
    ocp.constraints.ubu = np.array([model.acc_max, model.delta_max])  # input upper bound
    ocp.constraints.idxbu = np.array([0, 1])

    # # Soft/slack state bounds on velocity (todo: enable if needed)
    # ocp.constraints.lsbx = np.zeros([nsbx])
    # ocp.constraints.usbx = np.zeros([nsbx])
    # ocp.constraints.idxsbx = np.array(range(nsbx))
    #
    # # Nonlinear constraints (todo: add rate constraints)
    # ocp.constraints.lh = np.array([model.delta_min])
    # ocp.constraints.uh = np.array([model.delta_max])
    # ocp.constraints.lsh = np.zeros(nsh)
    # ocp.constraints.ush = np.zeros(nsh)
    # ocp.constraints.idxsh = np.array(range(nsh))

    # set initial condition (optional). Note: will be overwritten
    if x0 is None:
        try:
            ocp.constraints.x0 = model.x0
        except AttributeError:
            pass

    else:
        ocp.constraints.x0 = x0

    # set QP solver and integration
    ocp.solver_options.qp_solver = qp_solver
    # PARTIAL_CONDENSING_HPIPM, FULL_CONDENSING_QPOASES, FULL_CONDENSING_HPIPM,
    # PARTIAL_CONDENSING_QPDUNES, PARTIAL_CONDENSING_OSQP, FULL_CONDENSING_DAQP
    ocp.solver_options.nlp_solver_type = nlp_solver_type  # SQP_RTI, SQP. SQP_RTI does only one iteration while SQP solves to a certain tolerance
    # ocp.solver_options.globalization = 'MERIT_BACKTRACKING'  # turns on globalization. 'FUNNEL_L1PEN_LINESEARCH' if not self.use_RTI else 'MERIT_BACKTRACKING'
    # GAUSS_NEWTON is only valid for [NON]LINEAR_LS costs. For EXTERNAL cost acados
    # cannot form a GN Hessian (it prints a warning and silently falls back to the
    # exact cost Hessian every solve), so select EXACT explicitly. The CONVEXIFY
    # regularization set below keeps the (possibly indefinite) exact Hessian usable.
    _uses_external_cost = ('external' in (cost_module.lower(), cost_module_e.lower()))
    ocp.solver_options.hessian_approx = "EXACT" if _uses_external_cost else "GAUSS_NEWTON"
    # 'IRK' (implicit), 'ERK' (explicit), 'GNSF', 'DISCRETE', 'LIFTED_IRK'.
    # DISCRETE consumes model.disc_dyn_expr (RK4 one-step map); the continuous
    # sim_method_* options below only apply to ERK/IRK.
    ocp.solver_options.integrator_type = integrator_type
    # ocp.solver_options.collocation_type = 'EXPLICIT_RUNGE_KUTTA'  # 'GAUSS_RADAU_IIA', 'GAUSS_LEGENDRE', 'EXPLICIT_RUNGE_KUTTA'
    ocp.solver_options.hpipm_mode = 'SPEED'  # 'BALANCE', 'SPEED_ABS', 'SPEED', 'ROBUST' (Tested)
    # NO_REGULARIZE, MIRROR, PROJECT (Tested), CONVEXIFY, PROJECT_REDUC_HESS
    ocp.solver_options.regularize_method = "CONVEXIFY"
    ocp.solver_options.reg_epsilon = 1e-4
    ocp.solver_options.print_level = 0
    if integrator_type.upper() != 'DISCRETE':
        ocp.solver_options.sim_method_num_stages = 4  # (1) RK1, (2) RK2, (4) RK4
        ocp.solver_options.sim_method_num_steps = 1  # 3, 1. Higher values improve discretization accuracy but with increased computational cost
    # ocp.solver_options.nlp_solver_step_length = 0.05
    ocp.solver_options.nlp_solver_max_iter = num_iterations
    # ocp.solver_options.tol = tolerance  # 1e-4
    # ocp.solver_options.nlp_solver_tol_comp = 1e-1
    ocp.solver_options.qp_solver_cond_N = qp_solver_cond_N if qp_solver_cond_N is not None else int(N / 2)
    # ocp.solver_options.qp_solver_warm_start = 2
    ocp.solver_options.qp_solver_iter_max = num_iterations
    # ocp.solver_options.qp_tol = tolerance  # 1e-3

    # set prediction horizon
    ocp.solver_options.tf = Tf

    # create solver
    ocp.code_export_directory = code_export_directory
    if not build:
        # Must run before generate() overwrites the json of the compiled solver.
        check_compiled_parameter_count(mpc_config_file, model_ac.p.size()[0])
    if with_cython:
        ocp.code_export_directory = f"{ocp.code_export_directory}_cython"
        if generate:
            AcadosOcpSolver.generate(ocp, json_file=mpc_config_file)
        if build:
            AcadosOcpSolver.build(ocp.code_export_directory, with_cython=True, verbose=True)
        acados_solver = AcadosOcpSolver.create_cython_solver(mpc_config_file)
    else:
        acados_solver = AcadosOcpSolver(ocp, json_file=mpc_config_file,
                                        build=build, generate=generate, verbose=True)

    return constraint, model, acados_solver, ocp, _has_weight_params


if __name__ == "__main__":
    constraint, model, acados_solver, ocp, _ = acados_settings(Tf=1.0, N=25)
    AcadosOcpSolver.generate(ocp, json_file="kinematic_bicycle_acados_ocp.json")
    # AcadosOcpSolver.build(ocp.code_export_directory, with_cython=True)
