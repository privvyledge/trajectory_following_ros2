"""
Abstract base class for kinematic bicycle simulator ROS 2 nodes.

Owns all shared ROS 2 infrastructure: parameter declarations, state variables,
Ackermann command subscription, odometry/acceleration/TF publishing, and the
simulation timer callback. Items 7a (actuation lag), 7b (steering rate clamp),
and 7e (Gaussian sensor noise) are implemented once here.

Subclasses implement two abstract methods:
  _build_integrator() -- set up backend-specific integrator once in __init__
  _step(x, u) -> np.ndarray -- advance state by one dt
"""
import collections
import math
from abc import ABC, abstractmethod

import numpy as np
import rclpy
from rclpy.node import Node
from tf2_ros import TransformBroadcaster
import tf_transformations
from rcl_interfaces.msg import ParameterDescriptor
from geometry_msgs.msg import AccelWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped


class BaseSimulator(Node, ABC):
    """Shared ROS 2 boilerplate for kinematic bicycle simulator nodes."""

    def __init__(self, node_name: str):
        super().__init__(node_name)
        self._declare_parameters()
        self._read_parameters()
        self._init_state()
        self._build_integrator()
        self._setup_pub_sub()
        self.get_logger().info(f'{node_name} node started.')

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _declare_parameters(self):
        pd = ParameterDescriptor
        self.declare_parameter(
            'robot_frame', 'base_link',
            pd(description='Local/body frame of the vehicle.'))
        self.declare_parameter(
            'global_frame', 'odom',
            pd(description='Global/world frame (odom or map).'))
        self.declare_parameter('update_rate', 20.0)
        self.declare_parameter('wheelbase', 0.256)
        self.declare_parameter(
            'min_steer', -30.0,
            pd(description='Minimum steering angle (degrees).'))
        self.declare_parameter(
            'max_steer', 30.0,
            pd(description='Maximum steering angle (degrees).'))
        self.declare_parameter(
            'max_steer_rate', 60.0 / 0.17,
            pd(description='Maximum steering rate (degrees/s).'))
        self.declare_parameter('max_speed', 10.5)
        self.declare_parameter('min_speed', -10.5)
        self.declare_parameter('max_accel', 3.0)
        self.declare_parameter('max_decel', -3.0)
        self.declare_parameter('saturate_input', True)
        self.declare_parameter('n_states', 4)
        self.declare_parameter('n_inputs', 2)
        self.declare_parameter('odom_topic', 'odometry/filtered')
        self.declare_parameter('acceleration_topic', 'accel/local')
        self.declare_parameter('ackermann_cmd_topic', 'drive')
        self.declare_parameter('debug', False)
        self.declare_parameter('initial_x', 0.0)
        self.declare_parameter('initial_y', 0.0)
        self.declare_parameter('initial_yaw', 0.0)
        self.declare_parameter('initial_speed', 0.0)
        # First-order actuation lag time constants (s); 0.0 = instantaneous
        self.declare_parameter('steering_time_constant', 0.0)
        self.declare_parameter('acceleration_time_constant', 0.0)
        # Command interface of the plant. 'acceleration' (default): a non-zero
        # drive.acceleration is applied directly and only a speed-only command tracks
        # its speed. 'speed': drive.acceleration is ignored and the plant follows
        # drive.speed, as an F1/10 VESC stack does (ackermann_to_vesc forwards the
        # speed only). The three knobs below model that path and apply only here.
        self.declare_parameter(
            'command_interface', 'acceleration',
            pd(description="'acceleration' | 'speed'. Which drive field moves the plant."))
        self.declare_parameter(
            'speed_rate_limit', 0.0,
            pd(description='Speed-mode command rate limit (m/s^2), like '
                           'ackermann_to_vesc: each command is clamped to the previous '
                           'one +/- limit*dt. 0.0 = off.'))
        self.declare_parameter(
            'speed_loop_delay', 0.0,
            pd(description='Speed-mode transport delay (s) before the speed loop, '
                           'rounded to whole simulation steps. 0.0 = none.'))
        self.declare_parameter(
            'speed_loop_time_constant', 0.0,
            pd(description='Speed-mode first-order speed-loop time constant (s). '
                           '0.0 = the commanded speed is reached in one step.'))
        # Gaussian sensor noise std devs; 0.0 = no noise
        self.declare_parameter('noise_std_x', 0.0)
        self.declare_parameter('noise_std_y', 0.0)
        self.declare_parameter('noise_std_v', 0.0)
        self.declare_parameter('noise_std_psi', 0.0)
        # Lockstep mode: advance physics by one dt only when a fresh command
        # arrives, instead of free-running the timer with zero-order hold. Lets a
        # slow controller drive the sim without the integrator running ahead on
        # stale inputs. Odometry is still republished every tick so the
        # controller's stale-odom guard does not trip.
        self.declare_parameter(
            'step_on_command', False,
            pd(description='If True, advance the simulation only when a new '
                           'Ackermann command is received (lockstep with the '
                           'controller).'))

    def _read_parameters(self):
        def gp(name):
            return self.get_parameter(name).value

        self.robot_frame = gp('robot_frame')
        self.global_frame = gp('global_frame')
        self.update_rate = gp('update_rate')
        self.WHEELBASE = gp('wheelbase')
        self.MAX_STEER_ANGLE = math.radians(gp('max_steer'))
        self.MIN_STEER_ANGLE = math.radians(gp('min_steer'))
        self.MAX_STEER_RATE = math.radians(gp('max_steer_rate'))
        self.MAX_SPEED = gp('max_speed')
        self.MIN_SPEED = gp('min_speed')
        self.MAX_ACCEL = gp('max_accel')
        self.MAX_DECEL = gp('max_decel')
        self.saturate_input = gp('saturate_input')
        self.NX = gp('n_states')
        self.NU = gp('n_inputs')
        self.odom_topic = gp('odom_topic')
        self.acceleration_topic = gp('acceleration_topic')
        self.ackermann_cmd_topic = gp('ackermann_cmd_topic')
        self.debug = gp('debug')
        self.dt = self.sample_time = 1.0 / self.update_rate
        self._tau_steer = gp('steering_time_constant')
        self._tau_accel = gp('acceleration_time_constant')
        self._command_interface = str(gp('command_interface')).strip().lower()
        if self._command_interface not in ('acceleration', 'speed'):
            raise ValueError(
                "command_interface must be 'acceleration' or 'speed', "
                f"got '{self._command_interface}'")
        self._speed_rate_limit = max(0.0, float(gp('speed_rate_limit')))
        self._speed_loop_delay = max(0.0, float(gp('speed_loop_delay')))
        self._tau_speed = max(0.0, float(gp('speed_loop_time_constant')))
        self._noise_std_x = gp('noise_std_x')
        self._noise_std_y = gp('noise_std_y')
        self._noise_std_v = gp('noise_std_v')
        self._noise_std_psi = gp('noise_std_psi')
        self.step_on_command = gp('step_on_command')

    def _init_state(self):
        def gp(name):
            return self.get_parameter(name).value

        self.x = gp('initial_x')
        self.y = gp('initial_y')
        self.yaw = gp('initial_yaw')
        self.speed = gp('initial_speed')
        self.speed_prev = 0.0
        self.yaw_rate = 0.0
        self.acceleration = 0.0
        self.rear_x = self.x - (self.WHEELBASE / 2) * math.cos(self.yaw)
        self.rear_y = self.y - (self.WHEELBASE / 2) * math.sin(self.yaw)

        self.acc_cmd = 0.0
        self.delta_cmd = 0.0
        self.velocity_cmd = 0.0
        self._track_speed_cmd = False  # last command carried a speed but no acceleration
        self.zk = np.zeros((self.NX, 1))  # column [x, y, v, psi]
        self.zk[0, 0] = self.x
        self.zk[1, 0] = self.y
        self.zk[2, 0] = self.speed
        self.zk[3, 0] = self.yaw
        self.uk = np.zeros((self.NU, 1))  # column [accel, delta]
        self.u_prev = np.zeros((self.NU, 1))

        # Actuator state: the slew-limited steering setpoint, then the
        # lag-filtered values that actually reach the integrator.
        self._delta_slewed = 0.0
        self._delta_actual = 0.0
        self._accel_actual = 0.0

        # Lockstep mode: set by the command callback, consumed by the timer.
        self._new_command = False

        # Speed-interface state: the rate-limited command and the delay line that
        # feeds the speed loop (one entry per simulation step).
        self._speed_cmd_limited = self.speed
        self._last_speed_cmd_time = None
        n_delay = int(round(self._speed_loop_delay / self.sample_time))
        self._speed_delay_line = collections.deque(
            [self.speed] * (n_delay + 1), maxlen=n_delay + 1)

    def _setup_pub_sub(self):
        self.br = TransformBroadcaster(self)
        self.ackermann_cmd_sub = self.create_subscription(
            AckermannDriveStamped, self.ackermann_cmd_topic,
            self.ackermann_cmd_callback, 1)
        self.odom_pub = self.create_publisher(Odometry, self.odom_topic, 1)
        self.accel_pub = self.create_publisher(
            AccelWithCovarianceStamped, self.acceleration_topic, 1)
        self.simulation_timer = self.create_timer(
            self.sample_time, self.update_timer_callback)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _build_integrator(self):
        """Set up backend-specific integrator. Called once during __init__."""

    @abstractmethod
    def _step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Advance state one dt. x: (4,) [x,y,v,psi], u: (2,) [accel,delta]. Returns (4,)."""

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def ackermann_cmd_callback(self, data):
        self.u_prev[:, :] = self.uk
        self.delta_cmd = data.drive.steering_angle
        self.velocity_cmd = data.drive.speed
        if self._command_interface == 'speed':
            self.velocity_cmd = self._rate_limit_speed_command(self.velocity_cmd)
            self._track_speed_cmd = True
        else:
            self._track_speed_cmd = data.drive.acceleration == 0.0
        if self._track_speed_cmd:
            self.acc_cmd = (self.velocity_cmd - self.speed) / self.sample_time
        else:
            self.acc_cmd = data.drive.acceleration
        self.uk[0, 0] = self.acc_cmd
        self.uk[1, 0] = self.delta_cmd
        self._new_command = True

    # ackermann_to_vesc skips its limiter after a gap this long (s).
    _SPEED_LIMIT_MAX_GAP = 1.0

    def _rate_limit_speed_command(self, speed_cmd: float) -> float:
        """Clamp a speed command to the previous one +/- ``speed_rate_limit * dt``.

        Mirrors ackermann_to_vesc, which limits the commanded speed (not the measured
        one) per received message, in both directions and through zero. ``dt`` is the
        time between message arrivals; in lockstep mode each command is one step. Like
        the driver, the first message and any message arriving 1.0 s or more after the
        previous one pass unlimited.
        """
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._speed_rate_limit > 0.0 and self._last_speed_cmd_time is not None:
            dt = self.sample_time
            if not self.step_on_command:
                dt = now - self._last_speed_cmd_time
            if 0.0 < dt < self._SPEED_LIMIT_MAX_GAP:
                max_step = self._speed_rate_limit * dt
                speed_cmd = float(np.clip(speed_cmd, self._speed_cmd_limited - max_step,
                                          self._speed_cmd_limited + max_step))
        self._last_speed_cmd_time = now
        self._speed_cmd_limited = float(speed_cmd)
        return self._speed_cmd_limited

    def _speed_loop_acceleration(self) -> float:
        """Acceleration that steps the speed loop exactly over one sample.

        The delayed command is approached as ``1 - exp(-t / tau)``; with ``tau == 0``
        it is reached in one step, as the acceleration interface's speed-only path does.
        """
        self._speed_delay_line.append(self.velocity_cmd)
        target = self._speed_delay_line[0]
        if self._tau_speed > 0.0:
            gain = -math.expm1(-self.sample_time / self._tau_speed)
        else:
            gain = 1.0
        return gain * (target - self.speed) / self.sample_time

    def _slew_steering(self, delta_cmd: float) -> float:
        """Move the steering toward ``delta_cmd`` by at most ``max_steer_rate * dt``.

        The step is measured from the steering applied on the previous simulation
        step, not from the previous command. Measuring from the command lets a
        held command jump the whole remaining distance once the next command
        arrives, and stalls the steering one step short when the simulator runs
        several steps between commands.
        """
        max_step = self.MAX_STEER_RATE * self.sample_time
        self._delta_slewed += float(np.clip(
            delta_cmd - self._delta_slewed, -max_step, max_step))
        return self._delta_slewed

    def update_timer_callback(self):
        # Lockstep mode: freeze physics until a fresh command arrives, but keep
        # republishing odom/accel/TF so the controller's stale-odom guard does
        # not trip and it keeps producing commands.
        if self.step_on_command and not self._new_command:
            self.publish_transform()
            self.publish_odometry()
            self.publish_acceleration()
            return
        self._new_command = False

        # Zero-order hold: reuses last uk if no new command arrived.
        uk = self.uk.copy()

        # A speed-only command holds the speed, not the acceleration it first needed.
        # Holding that acceleration for n steps takes a stop from v to (1 - n) * v, so a
        # late controller would reverse or speed the vehicle up instead of stopping it.
        if self._command_interface == 'speed':
            uk[0, 0] = self._speed_loop_acceleration()
        elif self._track_speed_cmd:
            uk[0, 0] = (self.velocity_cmd - self.speed) / self.sample_time

        # Steering slew limit, applied before the actuation lag.
        uk[1, 0] = self._slew_steering(uk[1, 0])

        # First-order actuation lag, stepped exactly for the held command. An Euler step
        # (gain dt/tau) has no lag at tau == dt and diverges below dt/2.
        if self._tau_steer > 0.0:
            self._delta_actual += -math.expm1(-self.sample_time / self._tau_steer) * (
                uk[1, 0] - self._delta_actual)
        else:
            self._delta_actual = uk[1, 0]

        if self._tau_accel > 0.0:
            self._accel_actual += -math.expm1(-self.sample_time / self._tau_accel) * (
                uk[0, 0] - self._accel_actual)
        else:
            self._accel_actual = uk[0, 0]

        # Guard 1 — clamp the effective acceleration to a physical bound before
        # integrating. A real plant cannot exceed this, and it neutralises the
        # (velocity_cmd - speed)/sample_time acceleration of a speed-only command,
        # which manufactures ~1e4 m/s^2 (gain 1/dt) whenever velocity_cmd and speed
        # diverge — the source of the +/-750 m/s runaway.
        _MAX_ABS_ACCEL = 50.0   # m/s^2 — beyond any kinematic test plant, catches blow-ups
        _MAX_ABS_SPEED = 50.0   # m/s   — ~180 km/h; sane hard cap for an F1/10-scale sim
        u_eff = np.array([float(np.clip(self._accel_actual, -_MAX_ABS_ACCEL, _MAX_ABS_ACCEL)),
                          self._delta_actual])
        x_next = self._step(self.zk.flatten(), u_eff)

        # Guard 2 — never propagate a diverged/NaN state. If the integrator ran away,
        # the upstream command was pathological (e.g. a diverged solve); log it and
        # clamp instead of flinging the vehicle hundreds of metres, so the failure
        # stays diagnosable rather than exploding the whole run.
        if not np.all(np.isfinite(x_next)) or abs(x_next[2]) > _MAX_ABS_SPEED:
            self.get_logger().error(
                f'Simulator state diverged (v={x_next[2]:.1f} m/s, '
                f'finite={bool(np.all(np.isfinite(x_next)))}, u_eff={u_eff}) — clamping. '
                f'Upstream command was pathological.',
                throttle_duration_sec=1.0)
            x_next = np.where(np.isfinite(x_next), x_next, self.zk.flatten())
            x_next[2] = float(np.clip(x_next[2], -_MAX_ABS_SPEED, _MAX_ABS_SPEED))

        self.zk[:, 0] = x_next

        self.x = x_next[0]
        self.y = x_next[1]
        self.speed = x_next[2]
        self.yaw = x_next[3]

        self.yaw_rate = (self.speed / self.WHEELBASE) * math.tan(self._delta_actual)
        self.acceleration = (self.speed - self.speed_prev) / self.sample_time

        self.publish_transform()
        self.publish_odometry()
        self.publish_acceleration()

        self.rear_x = self.x - (self.WHEELBASE / 2) * math.cos(self.yaw)
        self.rear_y = self.y - (self.WHEELBASE / 2) * math.sin(self.yaw)
        self.speed_prev = self.speed

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def _noise(self, std: float) -> float:
        """Return a zero-mean Gaussian sample; returns 0.0 when std is 0."""
        return float(np.random.normal(0.0, std)) if std > 0.0 else 0.0

    def publish_odometry(self):
        # Add optional Gaussian noise before publishing
        x_pub = self.x + self._noise(self._noise_std_x)
        y_pub = self.y + self._noise(self._noise_std_y)
        v_pub = self.speed + self._noise(self._noise_std_v)
        psi_pub = self.yaw + self._noise(self._noise_std_psi)

        odom_msg = Odometry()
        odom_msg.header.stamp = self.get_clock().now().to_msg()
        odom_msg.header.frame_id = self.global_frame
        odom_msg.child_frame_id = self.robot_frame
        odom_msg.pose.pose.position.x = x_pub
        odom_msg.pose.pose.position.y = y_pub
        odom_msg.pose.pose.position.z = 0.0
        q = tf_transformations.quaternion_from_euler(0, 0, psi_pub)
        odom_msg.pose.pose.orientation.x = q[0]
        odom_msg.pose.pose.orientation.y = q[1]
        odom_msg.pose.pose.orientation.z = q[2]
        odom_msg.pose.pose.orientation.w = q[3]
        odom_msg.twist.twist.linear.x = v_pub
        odom_msg.twist.twist.angular.z = self.yaw_rate
        self.odom_pub.publish(odom_msg)

    def publish_acceleration(self):
        accel_msg = AccelWithCovarianceStamped()
        accel_msg.header.stamp = self.get_clock().now().to_msg()
        accel_msg.header.frame_id = self.robot_frame
        accel_msg.accel.accel.linear.x = self.acceleration
        accel_msg.accel.accel.angular.z = self.yaw_rate / self.sample_time
        self.accel_pub.publish(accel_msg)

    def publish_transform(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.global_frame
        t.child_frame_id = self.robot_frame
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.translation.z = 0.0
        q = tf_transformations.quaternion_from_euler(0, 0, self.yaw)
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]
        self.br.sendTransform(t)


def main_spin(node_factory, args=None):
    """Shared spin loop for simulator entry points."""
    rclpy.init(args=args)
    node = node_factory()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
