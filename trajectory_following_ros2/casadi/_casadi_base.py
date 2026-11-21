import logging
import types
import numpy as np
import casadi
from abc import ABC, abstractmethod

from trajectory_following_ros2.utils import trajectory_utils
from trajectory_following_ros2.utils.mpc_weight_utils import (
    is_diagonal, weight_matrix, weight_param_vector, weight_split)

_logger = logging.getLogger('trajectory_following_ros2.casadi')


class KinematicMPCBase(ABC):
    """Shared constructor logic and utility methods for CasADi MPC solvers.

    Subclasses must implement:
        _build_vehicle_model  -- construct self.vehicle, self.model, self.ode, self.ode_function
        constraints_setup     -- return (constraints, lbg, ubg, lbx, ubx)
        setup_solver          -- return (solver, opt_variables, opt_params, opt_constraints)
        solve                 -- return sol_dict
    """

    _use_symbolic_weights: bool = True
    # Subclasses whose sqpmethod path should use the lifted cost (see _setup_cost_lifting).
    _lift_coupled_weights: bool = False
    _lift_cost: bool = False

    def __init__(self, vehicle=None, horizon=15, sample_time=0.02, wheelbase=0.256,
                 nx=4, nu=2, x0=None, u0=None,
                 Q=(1e-1, 1e-8, 1e-8, 1e-8), R=(1e-3, 5e-3),
                 Qf=(0.0, 0.0, 0.0, 0.0), Rd=(0.0, 0.0),
                 vel_bound=(-5.0, 5.0),
                 delta_bound=(-np.radians(23.0), np.radians(23.0)),
                 acc_bound=(-3.0, 3.0),
                 jerk_bound=(-1.5, 1.5),
                 delta_rate_bound=(-np.radians(352.9411764706), np.radians(352.9411764706)),
                 symbol_type='MX', warmstart=True,
                 solver_options=None, solver_type='nlp', solver='ipopt',
                 suppress_ipopt_output=None, suppress_solver_output=True,
                 sqp_convexify_strategy='regularize', sqp_hessian_approximation='exact',
                 qp_inner_max_iter=0, max_iter=2000, normalize_yaw_error=True,
                 slack_weights_u_rate=(1e-6, 1e-6),
                 slack_scale_u_rate=(1.0, 1.0),
                 slack_upper_bound_u_rate=None,
                 slack_objective_is_quadratic=False,
                 code_gen_mode='jit',
                 num_obstacles=0, collision_avoidance_scheme='euclidean',
                 ego_radius=None, safe_distance=0.5, ego_disc_offsets=None,
                 slack_weights_obstacle_avoidance=None,
                 slack_upper_bound_obstacle_avoidance=None):

        # --- Scalar / matrix attributes ---
        self.horizon = horizon
        self.nx = nx
        self.nu = nu
        # Weights: n values (diagonal), n*n values (full, row-major) or an n x n array;
        # validated symmetric PSD. With symbolic weights these numeric matrices are the
        # parameter values; the cost uses the symbolic copies set up in initialize_mpc.
        self.set_weights(Q, R, Rd, Qf)
        self.Q = casadi.DM(self.Q_value)
        self.R = casadi.DM(self.R_value)
        self.Qf = casadi.DM(self.Qf_value)
        self.Rd = casadi.DM(self.Rd_value)
        self.P_u_rate = (casadi.diag(slack_weights_u_rate)
                         if slack_weights_u_rate is not None
                         else casadi.DM.zeros(self.nu, self.nu))
        # The input-rate rows are hard exactly when their slack is disabled.
        jerk = (-1.5, 1.5) if jerk_bound is None else jerk_bound  # as constraints_setup
        self.jerk_bound = (float(jerk[0]), float(jerk[1]))
        self.hard_input_rate = bool(casadi.is_equal(
            self.P_u_rate, casadi.DM.zeros(self.nu, self.nu)))
        self.V_scale_u_rate = (casadi.diag(slack_scale_u_rate)
                               if slack_scale_u_rate is not None
                               else casadi.DM.eye(self.nu))
        if slack_upper_bound_u_rate is not None and isinstance(
                slack_upper_bound_u_rate, (list, tuple, np.ndarray)):
            if isinstance(slack_upper_bound_u_rate, np.ndarray):
                slack_upper_bound_u_rate = slack_upper_bound_u_rate.flatten().tolist()
            elif isinstance(slack_upper_bound_u_rate, tuple):
                slack_upper_bound_u_rate = list(slack_upper_bound_u_rate)
            for i in range(len(slack_upper_bound_u_rate)):
                if slack_upper_bound_u_rate[i] < 0:
                    slack_upper_bound_u_rate[i] = np.inf
        self.slack_upper_bound_u_rate = (casadi.DM(slack_upper_bound_u_rate)
                                         if slack_upper_bound_u_rate is not None
                                         else casadi.DM([np.inf, np.inf]))
        self.slack_objective_is_quadratic = slack_objective_is_quadratic
        self.warmstart = warmstart
        self.solver_options = solver_options
        self.solver_type = solver_type
        self.solver_ = solver
        self.code_gen_mode = code_gen_mode
        self.max_iter = max_iter
        self.normalize_yaw_error = normalize_yaw_error
        self.sqp_convexify_strategy = sqp_convexify_strategy
        self.sqp_hessian_approximation = sqp_hessian_approximation
        self.qp_inner_max_iter = qp_inner_max_iter
        self.suppress_solver_output = suppress_solver_output if suppress_ipopt_output is None else suppress_ipopt_output

        self.Ts = sample_time
        self.T_predict = self.Ts * self.horizon
        self.wheelbase = wheelbase
        self.lf = wheelbase / 2
        self.lr = self.wheelbase - self.lf
        self.width = 0.192

        self.vehicle = vehicle
        self.symbol_type = symbol_type
        if self.symbol_type.lower() == 'sx':
            self.symbol_type = casadi.SX
        else:
            self.symbol_type = casadi.MX

        self.discrete_model_type = getattr(self, 'discrete_model_type', 'nonlinear')

        # --- Subclass builds vehicle model, sets self.vehicle / self.model / self.ode / self.ode_function ---
        self._build_vehicle_model(vehicle, nx, nu, x0,
                                  vel_bound, delta_bound, acc_bound,
                                  jerk_bound, delta_rate_bound)

        # --- Value variables (all solvers share the same layout) ---
        self.u_prev = None
        self.z_k = x0
        self.u_prev_value = u0
        self.z_k_value = x0

        self.x_ref = None
        self.y_ref = None
        self.v_ref = None
        self.psi_ref = None
        self.z_ref = np.zeros((self.nx, self.horizon + 1))
        self.u_ref = np.zeros((self.nu, self.horizon))
        self.z_ref_value = np.zeros((self.nx, self.horizon + 1))
        self.u_ref_value = np.zeros((self.nu, self.horizon))

        self.x_dv = None
        self.y_dv = None
        self.v_dv = None
        self.psi_dv = None
        self.z_dv = np.zeros((self.nx, self.horizon + 1))
        self.z_dv_value = np.zeros((self.nx, self.horizon + 1))
        if self.discrete_model_type == 'ltv':
            self._z_op = np.zeros((self.nx, self.horizon + 1))
            self._u_op = np.zeros((self.nu, self.horizon))
        else:
            self._z_op = None
            self._u_op = None
        self.z_pred_dv = None
        self.z_pred_value = None

        self.acc_dv = None
        self.delta_dv = None
        self.u_dv = np.zeros((self.nu, self.horizon))
        self.u_dv_value = np.zeros((self.nu, self.horizon))

        self.jerk_dv = None
        self.delta_rate_dv = None
        self.u_rate_dv = None
        self.u_rate_dv_value = np.zeros((self.nu, self.horizon))

        self.sl_acc_dv = None
        self.sl_delta_dv = None
        self.sl_dv = np.zeros((self.nu, self.horizon))
        self.sl_dv_value = np.zeros((self.nu, self.horizon))

        self.lam_x_value = None
        self.lam_g_value = None
        self.lam_p_value = None

        # --- Obstacle avoidance attributes (no-ops when num_obstacles == 0) ---
        self.n_obstacles = num_obstacles
        self.P_obstacle_avoidance = (casadi.diag(slack_weights_obstacle_avoidance)
                                     if slack_weights_obstacle_avoidance is not None
                                     else casadi.DM.zeros(self.n_obstacles, self.n_obstacles))
        self.ego_radius = None
        self.ego_radius_value = ego_radius
        self.obstacles = None
        self.obstacles_value = np.ones((3 * self.n_obstacles, horizon + 1)) * 1000.0
        self.obstacle_distances = None
        self.obstacle_distances_value = np.ones((self.n_obstacles, horizon + 1)) * np.inf
        self.safe_distance = safe_distance
        # Longitudinal offsets (m, + forward from the rear-axle reference point) of the
        # ego collision discs; each carries ego_radius. Defaults to the single disc on
        # the reference point, which is the legacy one-circle keep-out.
        self.ego_disc_offsets = trajectory_utils.resolve_ego_disc_offsets(ego_disc_offsets)
        # Regularizes the distance norm when linearizing the obstacle constraint about
        # an operating point (the QP/LTV path). Keeps the gradient finite if an
        # operating point ever coincides with an obstacle centre (norm derivative 0/0).
        self._obstacle_linearization_eps = 1e-3
        self.collision_avoidance_scheme = collision_avoidance_scheme

        if self.n_obstacles > 0:
            self.obstacles_value[2, :] = 2.0  # radius of first obstacle placeholder

            if slack_weights_obstacle_avoidance is not None and collision_avoidance_scheme == 'cbf':
                raise NotImplementedError("The slack formulation with CBF isn't correct.")

            if slack_upper_bound_obstacle_avoidance is not None and isinstance(
                    slack_upper_bound_obstacle_avoidance, (list, tuple, np.ndarray)):
                if isinstance(slack_upper_bound_obstacle_avoidance, np.ndarray):
                    slack_upper_bound_obstacle_avoidance = slack_upper_bound_obstacle_avoidance.flatten().tolist()
                elif isinstance(slack_upper_bound_obstacle_avoidance, tuple):
                    slack_upper_bound_obstacle_avoidance = list(slack_upper_bound_obstacle_avoidance)
                for i in range(len(slack_upper_bound_obstacle_avoidance)):
                    if slack_upper_bound_obstacle_avoidance[i] < 0:
                        slack_upper_bound_obstacle_avoidance[i] = np.inf
            self.slack_upper_bound_obstacle_avoidance = (
                casadi.DM(slack_upper_bound_obstacle_avoidance)
                if slack_upper_bound_obstacle_avoidance is not None
                else casadi.DM([np.inf] * self.n_obstacles))
            self.sl_obs_dv = np.zeros((self.n_obstacles, self.horizon + 1))
            self.sl_obs_dv_value = np.zeros((self.n_obstacles, self.horizon + 1))

            if collision_avoidance_scheme == 'cbf':
                self.cbf = None
                self.h = None
                self.gamma = np.clip(0.7, 0.0, 1.0)

        # --- MPC problem formulation ---
        self.mpc, self.objective, self.constraints = self.initialize_mpc(
            horizon=self.horizon, nx=self.nx, nu=self.nu)

        self.constraints, self.lbg, self.ubg, self.lbx, self.ubx = self.constraints_setup(
            vel_bound=vel_bound, delta_bound=delta_bound, acc_bound=acc_bound,
            jerk_bound=jerk_bound, delta_rate_bound=delta_rate_bound, reset=False)

        self.u_rate_func = casadi.Function(
            "u_rate",
            [self.u_prev, self.u_dv], [self.u_rate_dv],
            ['u_prev_k', 'u_k'], ['u_rate_k'])

        if self.n_obstacles > 0:
            func_inputs = [self.z_k, self.z_dv, self.obstacles, self.ego_radius]
            func_input_names = ['z_k', 'z_dv', 'obstacles', 'ego_radius']
            if not casadi.is_equal(self.P_obstacle_avoidance,
                                   casadi.DM.zeros(self.n_obstacles, self.n_obstacles)):
                func_inputs.append(self.sl_obs_dv)
                func_input_names.append('slack_obs')
            if self.z_op_dv is not None:
                func_inputs.append(self.z_op_dv)
                func_input_names.append('z_op')
            if self.u_op_dv is not None:
                func_inputs.append(self.u_op_dv)
                func_input_names.append('u_op')

            self.obstacle_distances_func = casadi.Function(
                "obstacle_distances",
                func_inputs,
                [self.obstacle_distances],
                func_input_names,
                ['obstacle_distances'])
            self.ego_radius_func = casadi.Function(
                "ego_radius", [self.ego_radius], [self.ego_radius],
                ['ego_radius_value'], ['ego_radius'])
            self.update_ego_radius(ego_radius)

        self.objective = self.objective_function_setup()

        if x0 is not None:
            if isinstance(x0, np.ndarray):
                x0 = x0.flatten().tolist()
            self.update_initial_condition(x0[0], x0[1], x0[2], x0[3])

        if u0 is None:
            self.update_previous_input(0., 0.)
        else:
            if isinstance(u0, np.ndarray):
                u0 = u0.flatten().tolist()
            self.update_previous_input(u0[0], u0[1])

        open_loop_trajectory = np.zeros((self.nx, self.horizon + 1))
        open_loop_trajectory[:, 0] = x0
        for k in range(self.horizon):
            acc, delta = self.u_prev_value.flatten().tolist()
            if self.discrete_model_type == 'ltv':
                p_op_k = casadi.vertcat(open_loop_trajectory[:, k], [acc, delta])
                x0_ = self.ode_function(open_loop_trajectory[:, k], [acc, delta], p_op_k)
            else:
                x0_ = self.ode_function(open_loop_trajectory[:, k], [acc, delta])
            open_loop_trajectory[:, k + 1] = x0_.full()[:, 0]
        self.update_reference(*open_loop_trajectory.tolist())

        self.solver, self.opt_variables, \
            self.opt_params, self.opt_constraints = self.setup_solver(
                cost=self.objective, constraints=self.constraints,
                suppress_output=self.suppress_solver_output,
                solver_options=self.solver_options,
                solver=solver, solver_type=solver_type)

        self.solution = None
        self.solution_dict = None

        for _ in range(5):
            self.solution = self.solve()

    @abstractmethod
    def _build_vehicle_model(self, vehicle, nx, nu, x0,
                             vel_bound, delta_bound, acc_bound,
                             jerk_bound, delta_rate_bound):
        """Set self.vehicle, self.model, self.ode, self.ode_function."""

    def initialize_mpc(self, horizon, nx, nu):
        mpc = types.SimpleNamespace()
        self.u_prev = self.symbol_type.sym('u_prev', nu)
        self.z_k = self.symbol_type.sym('z_k', nx)
        self.z_ref = self.symbol_type.sym('z_ref', nx, horizon + 1)
        self.u_ref = self.symbol_type.sym('u_ref', nu, horizon)
        self.z_dv = self.symbol_type.sym('z_dv', nx, horizon + 1)
        self.u_dv = self.symbol_type.sym('u_dv', nu, horizon)
        if self.discrete_model_type == 'ltv':
            self.z_op_dv = self.symbol_type.sym('z_op_dv', nx, horizon + 1)
            self.u_op_dv = self.symbol_type.sym('u_op_dv', nu, horizon)
        else:
            self.z_op_dv = None
            self.u_op_dv = None
        self.u_rate_dv = None
        if not casadi.is_equal(self.P_u_rate, casadi.DM.zeros((self.nu, self.nu))):
            self.sl_dv = self.symbol_type.sym('sl_dv', nu, horizon)
        if self.n_obstacles > 0:
            if self.collision_avoidance_scheme in ['euclidean', 'cbf']:
                self.ego_radius = self.symbol_type.sym('ego_radius', 1)
                self.obstacles = self.symbol_type.sym(
                    'obstacles', 3 * self.n_obstacles, horizon + 1)
            if not casadi.is_equal(self.P_obstacle_avoidance,
                                   casadi.DM.zeros(self.n_obstacles, self.n_obstacles)):
                self.sl_obs_dv = self.symbol_type.sym(
                    'sl_obs_dv', self.n_obstacles, horizon + 1)
        if self._use_symbolic_weights:
            # Full n x n weight parameters (column-major, see weight_param_vector), so a
            # runtime switch between diagonal and coupled weights needs no rebuild.
            self.Q_sym = self.symbol_type.sym('Q', nx * nx)
            self.R_sym = self.symbol_type.sym('R', nu * nu)
            self.Qf_sym = self.symbol_type.sym('Qf', nx * nx)
            self.Rd_sym = self.symbol_type.sym('Rd', nu * nu)
            self.Q = casadi.reshape(self.Q_sym, nx, nx)
            self.R = casadi.reshape(self.R_sym, nu, nu)
            self.Qf = casadi.reshape(self.Qf_sym, nx, nx)
            self.Rd = casadi.reshape(self.Rd_sym, nu, nu)
        self._setup_cost_lifting(horizon, nx, nu)
        objective = 0.0
        constraints = []
        return mpc, objective, constraints

    @abstractmethod
    def constraints_setup(self, vel_bound, delta_bound, acc_bound,
                          jerk_bound, delta_rate_bound, reset):
        pass

    @staticmethod
    def _wrap_angle(angle):
        """Wrap an angle (difference) to [-pi, pi]; smooth and differentiable.

        Uses atan2(sin, cos) rather than fmod. CasADi's fmod follows C semantics —
        the result takes the sign of the dividend, range (-2*pi, 2*pi) — so the
        common ``fmod(x + pi, 2*pi) - pi`` trick is WRONG whenever x < -pi: it
        returns the long-way-around error and sends the solver's gradient the wrong
        direction. That mishandling manifested as steering saturation and IPOPT
        timeouts whenever the reference heading crossed +/-pi (vehicle travelling
        in -x). atan2(sin, cos) is correct everywhere and C1-smooth, which also
        conditions the NLP/SQP better than the piecewise fmod.
        """
        return casadi.atan2(casadi.sin(angle), casadi.cos(angle))

    def _state_error(self, k):
        """Tracking error at stage k, heading entry wrapped when normalize_yaw_error.

        The whole vector goes through one quadratic form so a full Q/Qf also couples
        the heading error with the others (splitting off the heading term would drop
        those cross terms).
        """
        err = self.z_dv[:, k] - self.z_ref[:, k]
        if self.normalize_yaw_error:
            err = casadi.vertcat(err[0:3], self._wrap_angle(err[3]))
        return err

    def _setup_cost_lifting(self, horizon, nx, nu):
        """Decide whether the quadratic cost terms are lifted, and declare their symbols.

        sqpmethod's default ``regularize`` convexification adds a Gershgorin bound to the
        whole Lagrangian Hessian. A coupled (non-diagonal) weight makes a positive-definite
        cost Hessian fail the row test, so every iteration is shifted by a large multiple
        of the identity and the SQP crawls (about 100 iterations instead of 2). Lifting
        splits each weight as ``W = diag(d) + L L'`` (``weight_split``) and writes
        ``e' W e`` as ``e' diag(d) e + w' w`` with the linear equality ``w = L' e``: the
        coupling moves into the constraint Jacobian, where convexification does not look.
        Keeping most of the diagonal on ``e`` matters near obstacles: without it the
        constraint curvature alone sets the shift, which then also distorts the cost
        curvature on ``w``.

        Only sqpmethod (``solver_type='quad'``) with a non-diagonal weight at build time is
        lifted, so diagonal weights and the IPOPT/QP paths keep their exact formulation.
        The factors ``L`` are parameters, so runtime weight changes need no rebuild.
        """
        self._lift_cost = bool(
            self._lift_coupled_weights and self._use_symbolic_weights
            and getattr(self, 'solver_type', None) == 'quad'
            and not all(is_diagonal(m) for m in (
                self.Q_value, self.R_value, self.Qf_value, self.Rd_value)))
        if not self._lift_cost:
            return
        # Split parameters in the weight-parameter order Q, R, Qf, Rd, each as the kept
        # diagonal d (n) followed by the factor L (n x n, column-major).
        sizes = (nx, nu, nx, nu)
        self.L_sym = self.symbol_type.sym('lift_weights', sum(n + n * n for n in sizes))
        splits, start = [], 0
        for n in sizes:
            d = self.L_sym[start:start + n]
            fac = casadi.reshape(self.L_sym[start + n:start + n + n * n], n, n)
            splits.append((d, fac))
            start += n + n * n
        self.LQ, self.LR, self.LQf, self.LRd = splits
        # w = [state terms 0..N (nx each), input terms (nu each), rate terms (nu each)]
        self.n_lift = nx * (horizon + 1) + 2 * nu * horizon
        self.w_dv = self.symbol_type.sym('w_dv', self.n_lift)
        self._lift_targets = [None] * self.n_lift

    def _cost_term(self, err, W, split, offset):
        """``err' W err``, or ``err' diag(d) err + w' w`` with ``w`` the lifted slice at
        ``offset`` (target ``L' err``) when the cost is lifted; ``split = (d, L)``."""
        if not self._lift_cost:
            return self._quad_form(err, W)
        d, fac = split
        n = err.shape[0]
        target = casadi.mtimes(fac.T, err)
        for i in range(n):
            self._lift_targets[offset + i] = target[i]
        w = self.w_dv[offset:offset + n]
        return casadi.dot(err, d * err) + casadi.dot(w, w)

    def lift_target(self):
        """The lifted variables' targets ``L' e`` in the order of ``w_dv``."""
        return casadi.vertcat(*self._lift_targets)

    def objective_function_setup(self):
        cost = 0
        u_prev = self.u_prev
        nzw = self.nx * (self.horizon + 1)
        for k in range(self.horizon):
            cost += self._cost_term(self._state_error(k), self.Q,
                                    getattr(self, 'LQ', None), k * self.nx)

            cost += self._cost_term(self.u_dv[:, k], self.R,
                                    getattr(self, 'LR', None), nzw + k * self.nu)
            cost += self._cost_term(self.u_dv[:, k] - u_prev, self.Rd,
                                    getattr(self, 'LRd', None),
                                    nzw + (self.horizon + k) * self.nu)
            u_prev = self.u_dv[:, k]

            if not casadi.is_equal(self.P_u_rate, casadi.DM.zeros((self.nu, self.nu))):
                if self.slack_objective_is_quadratic:
                    cost += self._quad_form(self.sl_dv[:, k], self.P_u_rate)
                else:
                    cost += casadi.mtimes(casadi.diag(self.P_u_rate).T, self.sl_dv[:, k])

            if (self.n_obstacles > 0
                    and not casadi.is_equal(
                        self.P_obstacle_avoidance,
                        casadi.DM.zeros(self.n_obstacles, self.n_obstacles))):
                if self.slack_objective_is_quadratic:
                    cost += self._quad_form(self.sl_obs_dv[:, k], self.P_obstacle_avoidance)
                else:
                    cost += casadi.mtimes(
                        casadi.diag(self.P_obstacle_avoidance).T, self.sl_obs_dv[:, k])

        cost += self._cost_term(self._state_error(self.horizon), self.Qf,
                                getattr(self, 'LQf', None), self.horizon * self.nx)
        cost *= 0.5
        return cost

    @abstractmethod
    def setup_solver(self, cost, constraints, solver_type, solver_options,
                     solver, suppress_output):
        pass

    @abstractmethod
    def solve(self):
        pass

    # --- Shared utility methods ---

    def _quad_form(self, z, Q):
        return casadi.mtimes(z.T, casadi.mtimes(Q, z))

    def update_initial_condition(self, x0, y0, vel0, psi0):
        self.z_k_value[:, 0] = [x0, y0, vel0, psi0]

    def update_reference(self, x_ref, y_ref, v_ref, psi_ref, acc_ref=0.0, delta_ref=0.0):
        self.z_ref_value[0, :] = x_ref
        self.z_ref_value[1, :] = y_ref
        self.z_ref_value[2, :] = v_ref
        self.z_ref_value[3, :] = psi_ref
        self.u_ref_value[0, :] = acc_ref
        self.u_ref_value[1, :] = delta_ref

    def update_previous_input(self, acc_prev, delta_prev):
        self.u_prev_value[:, 0] = [acc_prev, delta_prev]

    def update_u_rate(self, u_prev_value, u_dv_value):
        self.u_rate_dv_value = self.u_rate_func(u_prev_value, u_dv_value).full()

    def update_obstacles_state(self, obstacles_state):
        self.obstacles_value = obstacles_state

    def update_obstacle_distances(self, z_k, z_dv, obstacles_state, ego_radius,
                                  slack_obs=None):
        args = [z_k, z_dv, obstacles_state, ego_radius]
        if not casadi.is_equal(self.P_obstacle_avoidance,
                               casadi.DM.zeros(self.n_obstacles, self.n_obstacles)) and slack_obs is not None:
            args.append(slack_obs)
        if self.z_op_dv is not None:
            args.append(self._z_op)
        if self.u_op_dv is not None:
            args.append(self._u_op)
        self.obstacle_distances_value = self.obstacle_distances_func(*args).full()

    def update_ego_radius(self, ego_radius):
        self.ego_radius_value = self.ego_radius_func(ego_radius).full().item()

    def update(self, state=None, ref_traj=None, previous_input=None,
               warmstart_variables=None, z_op=None, u_op=None):
        self.update_initial_condition(*state)
        self.update_reference(*ref_traj)
        self.update_previous_input(*previous_input)

        if self.warmstart and warmstart_variables is not None and len(warmstart_variables) > 0:
            self.z_dv_value = warmstart_variables['z_ws']
            self.u_dv_value = warmstart_variables['u_ws']
            if not casadi.is_equal(self.P_u_rate, casadi.DM.zeros((self.nu, self.nu))):
                if warmstart_variables.get('sl_ws') is not None:
                    self.sl_dv_value = warmstart_variables['sl_ws']
            if (self.n_obstacles > 0
                    and not casadi.is_equal(
                        self.P_obstacle_avoidance,
                        casadi.DM.zeros(self.n_obstacles, self.n_obstacles))):
                if warmstart_variables.get('sl_obs_ws') is not None:
                    self.sl_obs_dv_value = warmstart_variables['sl_obs_ws']
            self.lam_x_value = warmstart_variables['lam_x']
            self.lam_g_value = warmstart_variables['lam_g']
            self.lam_p_value = warmstart_variables['lam_p']

        if self.discrete_model_type == 'ltv':
            if z_op is not None and u_op is not None:
                self._z_op = z_op
                self._u_op = u_op
            else:
                self._z_op = np.copy(self.z_dv_value)
                self._u_op = np.copy(self.u_dv_value)

    def _linearize(self, expr, vars_vec, op_vec):
        """
        Generic helper to linearize a nonlinear expression `expr` (which depends on
        decision variables `vars_vec`) around the operating point `op_vec`.
        Returns the first-order Taylor expansion: g_lin = g(op) + J_g(op) * (vars - op).
        """
        g_op = casadi.substitute(expr, vars_vec, op_vec)
        vars_flat = casadi.vec(vars_vec)
        op_flat = casadi.vec(op_vec)
        Jg = casadi.jacobian(expr, vars_flat)
        Jg_op = casadi.substitute(Jg, vars_vec, op_vec)
        return g_op + casadi.mtimes(Jg_op, vars_flat - op_flat)

    def set_weights(self, Q, R, Rd, Qf):
        """Validate and store new weights (see ``mpc_weight_utils.weight_matrix``).

        Raises ``ValueError`` on a bad shape or an indefinite matrix; projecting an
        indefinite matrix is the caller's choice (``base_tracker`` does it when
        ``weight_psd_projection`` is set), not something a solver does silently.
        """
        values = {}
        for name, w, n in (('Q', Q, self.nx), ('R', R, self.nu),
                           ('Rd', Rd, self.nu), ('Qf', Qf, self.nx)):
            values[name], info = weight_matrix(w, n, name)
            if info.is_warning:
                _logger.warning(info.summary())
        self.Q_value, self.R_value = values['Q'], values['R']
        self.Rd_value, self.Qf_value = values['Rd'], values['Qf']

    def weight_parameter_values(self):
        """Numeric weights in the order and layout of the symbolic weight parameters."""
        mats = (self.Q_value, self.R_value, self.Qf_value, self.Rd_value)
        values = [weight_param_vector(m) for m in mats]
        if self._lift_cost:
            for m in mats:
                d, fac = weight_split(m)
                values += [d, weight_param_vector(fac)]
        return np.concatenate(values)

    def reset(self, z0=None):
        if z0 is None:
            self.z_dv_value = np.zeros((self.nx, self.horizon + 1))
        self.u_dv_value = np.zeros((self.nu, self.horizon))
        self.z_k_value = self.symbol_type.sym('z_k', self.nx)
        self.u_prev_value = np.zeros((self.nu, 1))
        self.u_rate_dv_value = np.zeros((self.nu, self.horizon))
        self.sl_dv_value = np.zeros((self.nu, self.horizon))
        self.solve()

    def run(self, z0, u0, zref, zk, u_prev):
        pass
