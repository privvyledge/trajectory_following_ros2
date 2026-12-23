import csv
import logging
import math
import os
import queue
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
from scipy import interpolate
from scipy.spatial import distance

from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time
from rclpy.duration import Duration
from rclpy.clock import JumpThreshold, TimeJump
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult, ParameterType

from tf2_ros.transform_listener import TransformListener
from tf2_ros.buffer import Buffer
import tf_transformations

from std_msgs.msg import Float32, Float32MultiArray
from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import AccelWithCovarianceStamped, PoseStamped

from trajectory_following_ros2.utils.Trajectory import Trajectory
import trajectory_following_ros2.utils.trajectory_utils as trajectory_utils
from trajectory_following_ros2.backends.base_solver import BaseSolver, SolverResult
from trajectory_following_ros2.utils.mpc_weight_utils import (
    bryson_weights, log_weight_info, weight_matrix)

try:
    OBSTACLES_AVAILABLE = True
    from derived_object_msgs.msg import ObjectArray
except ImportError:
    OBSTACLES_AVAILABLE = False

_STALE_ODOM_THRESHOLD_S = 0.5  # seconds before odom is considered stale
# Path and speeds are separate topics with no shared id. After a path is swapped, its
# speed message may trail it by up to this long (s) and still be paired with it.
_SPEED_PAIRING_WINDOW_S = 0.5
# Seconds without an ObjectArray before the obstacle feed is reported as silent. Well
# above any plausible publish period (a 1 Hz feed is already slow for avoidance) so a
# normal feed never trips it.
_SILENT_OBSTACLE_FEED_S = 2.0
# Accepted values of the reference_start parameter (see _declare_common_parameters).
_REFERENCE_STARTS = ("projection", "anchor")
_SPEED_COMMAND_MODES = ("state", "integrated")
# Lateral offset below which an obstacle counts as sitting *on* the reference rather
# than to one side of it, for the projection-merge side test.
_ON_REFERENCE_TOLERANCE_M = 0.05


class ProgressWatchdog:
    """Detect sustained commanded motion without index or planar progress."""

    def __init__(self, timeout: float = 5.0, displacement_threshold: float = 0.5):
        self.timeout = float(timeout)
        self.displacement_threshold = float(displacement_threshold)
        self._anchor = None

    def reset(self) -> None:
        self._anchor = None

    def update(self, now: float, current_idx: int, position, speed: float,
               applied_speed: float, applied_accel: float,
               max_accel: float = 1.0,
               final_goal_reached: bool = False,
               forced_stop: bool = False) -> bool:
        """Return true once the no-progress condition has held for ``timeout``.

        ``forced_stop`` marks a zero command *imposed* by a safety intervention or a
        failed solve, as opposed to one the controller chose. The distinction is
        load-bearing: without it the watchdog is defeated by the very condition it
        exists to catch. An intervention publishes ``(0, 0, 0)``, which reads as both
        an intentional stop and an absence of drive command, so the anchor resets on
        every tick and the timeout can never elapse -- a vehicle wedged by a latched
        solver failure sat for 1770 ticks with an 8 s watchdog armed and never tripped
        it. A forced stop therefore suppresses both of those reset gates; every other
        gate (goal reached, reverse, index or planar progress, actually moving) still
        applies, so a deliberate stop at the goal or short of a blocked corridor --
        which leaves the command path alone -- is unaffected.

        The reverse gate is keyed on *measured* speed, not the commanded value, for
        the same reason. A reverse escape the plant never executes -- the vehicle in
        contact with an obstacle, wheels turned, commanding reverse into something
        solid -- keeps ``applied_speed`` negative forever while nothing moves, and a
        commanded-only gate resets the anchor on every one of those ticks. Both live
        runs ended exactly there: full-lock reverse commanded for over 160 s with the
        vehicle immobile to the last decimal and the watchdog armed and silent. A
        genuine reverse manoeuvre releases the gate as soon as it is under way (or on
        the displacement gate), so pulling away backwards is unaffected.

        Keying the reverse gate on measured speed is not sufficient on its own,
        because the two gates either side of it share a magnitude deadband. A wedge
        whose commanded reverse creep is *smaller* than 0.1 m/s falls inside the
        ``abs(applied_speed) < 0.1`` band, so it reads as an intentional stop and as
        an absence of drive command, and the anchor resets. Measured live: a wedge
        alternating between -0.093 and -0.138 m/s put 50% of its ticks inside the
        band, which capped the longest non-resetting streak at a single tick (0.1 s)
        against an 8 s timeout -- silent through 528 s of a pinned pose. Any
        commanded reverse is therefore an attempt to move, never an intentional
        stop: a deliberate hold commands zero or creeps forward, and whether the
        reverse is real is decided by the measured-speed gate above, not by its
        magnitude.
        """
        position = np.asarray(position, dtype=float)
        creeping_backwards = applied_speed < -0.02
        intentional_stop = (not forced_stop and not creeping_backwards
                            and abs(applied_speed) < 0.1 and applied_accel <= 0.0)
        reverse_command = applied_speed < -0.1 and speed < -0.05
        low_speed = abs(speed) < 0.2
        drive_command = (forced_stop
                         or creeping_backwards
                         or abs(applied_speed) >= 0.1
                         or applied_accel > 0.5 * abs(max_accel))

        if self._anchor is not None:
            _, anchor_idx, anchor_position = self._anchor
            progressed = (current_idx > anchor_idx
                          or np.linalg.norm(position - anchor_position)
                          > self.displacement_threshold)
        else:
            progressed = False

        if (final_goal_reached or intentional_stop or reverse_command or progressed
                or not low_speed or not drive_command):
            self._anchor = (float(now), int(current_idx), position.copy())
            return False
        if self._anchor is None:
            self._anchor = (float(now), int(current_idx), position.copy())
            return False
        return float(now) - self._anchor[0] >= self.timeout


class AvoidanceStopLatch:
    """Hysteresis for stop-instead-of-swerve decisions keyed by obstacle group."""

    def __init__(self, release_ratio: float = 0.8):
        self.release_ratio = float(release_ratio)
        self._active = set()

    def clear(self) -> None:
        self._active.clear()

    @property
    def active_groups(self) -> set:
        """Return a copy of the currently latched obstacle-id groups."""
        return set(self._active)

    def update(self, required_offsets: dict, bound: float) -> set:
        if bound <= 0.0:
            self.clear()
            return set()
        current = set(required_offsets)
        self._active.intersection_update(current)
        release = self.release_ratio * bound
        for key, required in required_offsets.items():
            if key in self._active:
                if required < release:
                    self._active.remove(key)
            elif required > bound:
                self._active.add(key)
        return set(self._active)


class ForwardEscapeRecovery:
    """ROS-free state for a bounded, forward-only escape from a stop-short wedge."""

    def __init__(self, stationary_speed: float = 0.1,
                 stationary_time: float = 1.0, offset_ratio: float = 0.8,
                 clearance_floor: float = 0.05,
                 group_absence_time: float = 0.5):
        self.stationary_speed = float(stationary_speed)
        self.stationary_time = float(stationary_time)
        self.offset_ratio = float(offset_ratio)
        self.clearance_floor = float(clearance_floor)
        self.group_absence_time = float(group_absence_time)
        self._stationary_since = None
        self._group_missing_since = None
        self.active = False
        self.group = frozenset()
        self.anchor_group = frozenset()
        self.entry_offset = 0.0
        self.side_hint = 0

    def reset(self) -> None:
        self._stationary_since = None
        self._group_missing_since = None
        self.active = False
        self.group = frozenset()
        self.anchor_group = frozenset()
        self.entry_offset = 0.0
        self.side_hint = 0

    def observe_stationary(self, now: float, speed: float) -> bool:
        """Return whether measured speed has stayed below the entry limit long enough."""
        if abs(float(speed)) >= self.stationary_speed:
            self._stationary_since = None
            return False
        if self._stationary_since is None:
            self._stationary_since = float(now)
        return float(now) - self._stationary_since >= self.stationary_time

    def activate(self, group, signed_offset: float, side_hint: int = 0,
                 anchor_group=None) -> None:
        """Commit the obstacle group and the already-occupied side of the route."""
        self.active = True
        self.group = frozenset(group)
        self.anchor_group = frozenset(
            group if anchor_group is None else anchor_group)
        self.entry_offset = float(signed_offset)
        self.side_hint = int(np.sign(side_hint or signed_offset))

    def group_absence_expired(self, now: float, present: bool) -> bool:
        """Return whether the committed group has stayed absent past its debounce."""
        if present:
            self._group_missing_since = None
            return False
        if self._group_missing_since is None:
            self._group_missing_since = float(now)
            return False
        return float(now) - self._group_missing_since >= self.group_absence_time

    def entry_allowed(self, stationary: bool, stop_groups: set, bound: float,
                      signed_offset: float, corridor_clearance: float) -> bool:
        """Evaluate all non-configuration entry gates without mutating state."""
        return bool(
            not self.active
            and stationary
            and stop_groups
            and bound > 0.0
            and abs(float(signed_offset)) >= self.offset_ratio * float(bound)
            and np.isfinite(corridor_clearance)
            and corridor_clearance >= self.clearance_floor)

    @staticmethod
    def displaced_reference(xref: np.ndarray, signed_offset: float,
                            taper_start: Optional[int], speed: float,
                            max_accel: float, dt: float) -> np.ndarray:
        """Build a parallel reference whose offset magnitude never increases."""
        escaped = xref.copy()
        count = xref.shape[1]
        offsets = np.full(count, float(signed_offset))
        if taper_start is not None and 0 <= taper_start < count:
            remaining = count - taper_start
            offsets[taper_start:] = np.linspace(signed_offset, 0.0, remaining)

        yaw = xref[3, :]
        escaped[0, :] += -np.sin(yaw) * offsets
        escaped[1, :] += np.cos(yaw) * offsets
        for stage in range(count - 1):
            dx = escaped[0, stage + 1] - escaped[0, stage]
            dy = escaped[1, stage + 1] - escaped[1, stage]
            if dx * dx + dy * dy > 1e-12:
                escaped[3, stage] = math.atan2(dy, dx)
        if count > 1:
            escaped[3, -1] = escaped[3, -2]

        target = max(0.0, float(speed))
        accel = max(0.0, float(max_accel))
        escaped[2, :] = np.minimum(target, accel * max(float(dt), 0.0)
                                   * np.arange(count))
        return escaped


def obstacle_shape_discs(shape: str, dimensions, position, yaw: float = 0.0,
                         decompose_boxes: bool = False, max_discs: int = 3,
                         min_radius: float = 0.3):
    """Return planar ``[x, y, radius]`` discs for one reported obstacle shape.

    The second return value reports a zero-radius detection before the configured
    floor was applied, allowing the ROS callback to emit a throttled warning.
    """
    dimensions = list(dimensions)
    x, y = float(position[0]), float(position[1])
    raw_radius = None
    states = []
    if shape == 'SPHERE' and dimensions:
        raw_radius = float(dimensions[0])
    elif shape == 'CYLINDER' and len(dimensions) >= 2:
        raw_radius = float(dimensions[1])
    elif shape == 'BOX' and len(dimensions) >= 3:
        length, width = map(float, dimensions[:2])
        aspect = length / width if width > 0.0 else 0.0
        if decompose_boxes and length > 0.0 and width > 0.0 and aspect > 1.5:
            count = min(int(math.ceil(aspect)), max(1, int(max_discs)))
            half_length = (length / count) / 2.0
            raw_radius = math.hypot(half_length, width / 2.0)
            axis = np.array([math.cos(yaw), math.sin(yaw)])
            extent = length / 2.0 - half_length
            fractions = np.linspace(-1.0, 1.0, count) if count > 1 else [0.0]
            states = [[x + axis[0] * extent * fraction,
                       y + axis[1] * extent * fraction,
                       max(raw_radius, float(min_radius))]
                      for fraction in fractions]
        else:
            raw_radius = math.hypot(length, width) / 2.0 / 1.3
    if raw_radius is None:
        return [], False
    degenerate = raw_radius == 0.0
    if not states:
        states = [[x, y, max(raw_radius, float(min_radius))]]
    return states, degenerate


class BaseTrajectoryTracker(Node, ABC):
    """
    Common ROS 2 boilerplate for all trajectory tracking controllers.

    Subclasses must implement:
      _init_solver()               → Optional[BaseSolver]
      _declare_backend_parameters() (optional override, default no-op)

    For non-MPC controllers (e.g. Pure Pursuit) that do not use BaseSolver,
    override _control_timer_callback() completely and return None from _init_solver().

    Override ``_odom_topic_default`` as a class attribute to change the default
    odometry topic (MPC nodes: ``odometry/local``; PurePursuit: ``odometry/filtered``).
    """

    _odom_topic_default: str = 'odometry/local'

    def __init__(self, node_name: str):
        super().__init__(node_name)
        self._declare_common_parameters()
        self._declare_backend_parameters()
        self._read_parameters()
        self._init_state()
        self._setup_tf()
        self._setup_pub_sub()
        self._solver: Optional[BaseSolver] = self._init_solver()
        self._setup_solver_log()

    # ------------------------------------------------------------------
    # Abstract / override points
    # ------------------------------------------------------------------

    @abstractmethod
    def _init_solver(self) -> Optional[BaseSolver]:
        """Create and return the backend solver adapter. Return None for non-MPC nodes."""

    def _declare_backend_parameters(self) -> None:
        """Declare backend-specific ROS parameters. Override in subclasses."""

    def _setup_solver_log(self) -> None:
        """Open the per-solve stats CSV if ``solver_log_file`` is set (else disabled).

        Backend-agnostic: writes one row per solve from the returned ``SolverResult``,
        so every MPC backend is covered without touching the adapters. Failures here
        never abort startup — a bad path just disables logging with a warning.
        """
        self._solver_log_fh = None
        self._solver_log_writer = None
        path = str(self.get_parameter('solver_log_file').value).strip()
        if not path or self._solver is None:
            return
        try:
            path = os.path.expanduser(path)
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._solver_log_fh = open(path, 'w', newline='')
            self._solver_log_writer = csv.writer(self._solver_log_fh)
            self._solver_log_writer.writerow([
                'wall_time', 'ref_idx', 'solve_time_ms', 'status', 'is_optimal',
                'consecutive_failures', 'accel_cmd', 'steering_cmd', 'velocity_cmd', 'error',
                'n_selected', 'sel_id', 'sel_side', 'sel_min_clearance',
                'sel_ego_clearance',
                'safety_stop', 'safety_reason', 'safety_obstacle_id',
                'physical_clearance', 'closing_speed', 'stopping_room',
                'applied_accel', 'applied_steering', 'applied_speed',
                'tick_interval_ms', 'reference_ms', 'obstacle_ms', 'solver_wall_ms',
                'pre_log_ms', 'previous_log_write_ms',
                'reference_cpu_ms', 'obstacle_cpu_ms', 'solver_cpu_ms', 'pre_log_cpu_ms',
                'avoidance_stop',
                # Appended, never inserted: analysis scripts index this file
                # positionally as well as by name.
                'ego_x', 'ego_y', 'ego_yaw',
                'safety_obstacle_x', 'safety_obstacle_y', 'safety_obstacle_keepout',
                'avoidance_required_offset', 'avoidance_bound',
                # The watchdog verdict on its own, because `safety_reason` cannot
                # carry it: when an intervention is already holding the vehicle the
                # reason column keeps that intervention's name, so a wedge and a
                # correctly-waited transient look identical in every other column.
                'no_progress',
                # Appended for compatibility with positional analysis scripts.
                'forward_escape_active',
                # Speed the breakaway floor substituted, 0 when it did not fire.
                # Its own column because an intervention run is unreadable if the
                # published speed silently differs from the solver's proposal.
                'breakaway_floor',
                # Arc length where this tick's reference starts, and the running
                # count of counter-branch escapes (one per reverse cusp driven).
                'reference_start_s', 'counter_branch_escapes',
            ])
            self._solver_log_fh.flush()
            self.get_logger().info(f'Solver stats logging to {path}')
        except OSError as exc:
            self.get_logger().warn(f'Could not open solver_log_file ({path}): {exc}; disabling.')
            self._solver_log_fh = None
            self._solver_log_writer = None

    def _obstacle_diag(self, result: SolverResult, selected: list, ego_pose=None):
        """Per-tick obstacle diagnostics for the stats CSV.

        Returns ``(n_selected, sel_id, sel_side, sel_min_clearance,
        sel_ego_clearance)`` for the top-ranked selected obstacle: its id, its
        committed go-around side (``self._keepout_side_hints`` after this tick's
        projection), and two clearances to that obstacle's keep-out boundary, both
        negative when inside the keep-out:

        - ``sel_min_clearance`` — minimum over the *planned* trajectory
          (``result.x_sequence``). The constraint is slacked, so a plan dipping
          into the margin is expected and does not mean the vehicle went there.
        - ``sel_ego_clearance`` — the *executed* clearance: where the vehicle
          measurably was this tick. This is the one to judge encroachment by.

        Both measure the worst of the ego collision discs (``ego_disc_offsets``)
        against ``ego_radius + obstacle_radius + safe_distance`` — the same discs
        the OCP constrains. With the default single disc on the rear-axle reference
        point that is the reference point alone, and a body extending past the rear
        axle can then clip an obstacle at positive clearance; configure the discs to
        cover the footprint and the reported number covers the body too.

        A weak detour shows clearance dipping negative with the side steady; a
        side-hint flip shows ``sel_side`` changing sign tick to tick.
        """
        n_sel = len(selected) if selected else 0
        if n_sel == 0:
            return 0, -1, 0, float('nan'), float('nan')
        obs = selected[0]
        sel_id = obs.get('id', -1)
        sel_side = self._keepout_side_hints.get(sel_id, 0)
        min_clear = float('nan')
        ego_clear = float('nan')
        try:
            centre = np.asarray(obs['state'][:2], dtype=float)
            keepout = float(self._keepout_radii([obs])[0])
            offsets = self.effective_ego_disc_offsets()

            def _clearance(x, y, yaw):
                discs = trajectory_utils.ego_disc_centres(x, y, yaw, offsets)
                d = np.hypot(discs[..., 0] - centre[0], discs[..., 1] - centre[1])
                return float(np.min(d) - keepout)

            xseq = getattr(result, 'x_sequence', None)
            if xseq is not None:
                min_clear = _clearance(xseq[0, :], xseq[1, :], xseq[3, :])
            if ego_pose is not None:
                ego_clear = _clearance(ego_pose[0], ego_pose[1], ego_pose[2])
        except (ValueError, IndexError, TypeError):
            pass
        return n_sel, sel_id, sel_side, min_clear, ego_clear

    def _envelope_decel(self) -> float:
        """Deceleration magnitude (m/s²) the braking envelope reserves room for.

        ``envelope_decel`` when set, else ``|max_decel|``. This is a single
        definition on purpose: the value that sizes ``stopping_room`` in
        :meth:`_obstacle_safety_check` MUST be the value
        :meth:`_safety_brake_command` actually sheds speed at, and the one
        :meth:`_hold_admissible_command` judges a recovery proposal against.
        Reserving room for a 6 m/s² stop and then braking at 3 m/s² fires the
        envelope later *and* stops slower — strictly less safe than either value
        used consistently.
        """
        return max(abs(float(self.ENVELOPE_DECEL)) or abs(float(self.MAX_DECEL)),
                   1e-3)

    def _obstacle_safety_check(self, selected: list, ego_pose,
                               speed: float, tick_interval_ms: float) -> dict:
        """State-based obstacle braking envelope, with per-tick diagnostics.

        Fires when the closing speed toward a selected obstacle leaves less
        clearance than the room needed to stop: one reaction tick at the current
        closing speed (the *observed* tick interval, so a cadence stall widens the
        envelope) plus the braking distance at :meth:`_envelope_decel`.

        ``tick_interval_ms`` must be measured in the time base the *dynamics*
        evolve in — the ROS clock, which follows sim time under ``use_sim_time``.
        Passing a wall-clock interval under a slowed simulator inflates the
        reaction window by 1/RTF (CARLA at RTF≈0.2: 0.25 s → 0.42 s, ≈1.3 m of
        phantom stopping room at 7.8 m/s) and the envelope over-fires.

        Returns a dict — ``stop`` (bool), ``obstacle_id``, ``physical_clearance``,
        ``closing_speed``, ``stopping_room``, ``margin`` — describing the most
        critical obstacle/ego-disc pair, i.e. the smallest
        ``clearance - stopping_room`` margin, **whether or not the envelope fired**.
        So every logged row shows how close that tick came, not just the ones that
        braked. ``physical_clearance`` is body-to-body
        (``distance - ego_radius - obstacle_radius``): it excludes ``safe_distance``,
        so negative means actual overlap, while the envelope itself is judged on the
        full keep-out clearance.
        """
        diag = {'stop': False, 'obstacle_id': -1, 'physical_clearance': float('nan'),
                'closing_speed': float('nan'), 'stopping_room': float('nan'),
                'margin': float('nan'), 'obstacle_x': float('nan'),
                'obstacle_y': float('nan'), 'obstacle_keepout': float('nan')}
        if not selected:
            return diag
        # No low-speed early-out: a stopped vehicle cannot fire (closing ≈ 0 fails
        # the closing > 0.05 gate) but its clearance/margin must still be reported —
        # skipping here blinded the tick right after a safety stop, and the solver's
        # creep command was applied unchecked on exactly those ticks.
        x, y, yaw = ego_pose
        offsets = self.effective_ego_disc_offsets()
        # ego_disc_centres returns (n_points, n_discs, 2); this is a single pose, so
        # flatten to one row per disc — reducing over the wrong axis here silently
        # turns the distance into per-coordinate magnitudes.
        discs = trajectory_utils.ego_disc_centres(x, y, yaw, offsets).reshape(-1, 2)
        ego_velocity = np.array([speed * np.cos(yaw), speed * np.sin(yaw)])
        decel = self._envelope_decel()
        # Reaction window: one observed tick plus the actuation lag — the plant keeps
        # executing the *previous* command while a brake command works through the
        # lag, so measured speed can still be rising for that long after a fire.
        reaction = min(max(self.sample_time, tick_interval_ms * 1e-3)
                       + self._ENVELOPE_ACTUATION_LAG_S, 0.7)
        # If the last applied command was accelerating, assume it keeps doing so
        # through the reaction window: an envelope that ignores this fires only
        # after a full-throttle launch toward the keep-out has already made the
        # stop physically impossible.
        accel_headroom = max(0.0, float(getattr(self, 'acc_cmd', 0.0)))
        margin_gate = float(self._gp('safe_distance'))
        # Report rank: an obstacle that actually fired outranks any that did not, and
        # within each group the smallest margin wins. Without the first key a stop can
        # be reported alongside a *different* obstacle's (non-closing) numbers.
        best_rank = (2, float('inf'))

        for obs in selected:
            centre = np.asarray(obs['state'][:2], dtype=float)
            obstacle_velocity = np.asarray(obs.get('velocity', [0.0, 0.0]), dtype=float)
            keepout = float(self._keepout_radii([obs])[0])
            toward = centre[None, :] - discs
            distance = np.linalg.norm(toward, axis=1)
            unit_toward = toward / np.maximum(distance[:, None], 1e-9)
            relative_velocity = ego_velocity - obstacle_velocity
            closing = unit_toward @ relative_velocity
            clearance = distance - keepout
            reacted = np.maximum(closing, 0.0) + accel_headroom * reaction
            stopping_room = (closing * reaction
                             + 0.5 * accel_headroom * reaction**2
                             + reacted**2 / (2.0 * decel))
            margin = clearance - stopping_room
            fires = (closing > 0.05) & (margin <= 0.0)
            candidates = np.flatnonzero(fires) if fires.any() else np.arange(margin.size)
            worst = int(candidates[np.argmin(margin[candidates])])
            if fires.any():
                diag['stop'] = True
            rank = (0 if fires.any() else 1, float(margin[worst]))
            if rank < best_rank:
                best_rank = rank
                diag.update({
                    'obstacle_id': obs.get('id', -1),
                    'physical_clearance': float(clearance[worst] + margin_gate),
                    'closing_speed': float(closing[worst]),
                    'stopping_room': float(stopping_room[worst]),
                    'margin': float(margin[worst]),
                    # Position and keep-out radius of the reported pair. A clearance
                    # scalar cannot distinguish a blocked corridor (stopping is
                    # correct) from a passable gap the planner declined, because it
                    # says nothing about WHERE the obstacle sits relative to the
                    # route. Logging the centre makes that reconstructable offline.
                    'obstacle_x': float(centre[0]),
                    'obstacle_y': float(centre[1]),
                    'obstacle_keepout': keepout,
                })
        return diag

    #: Keep-out margin (m) the envelope must recover before a latched safety hold
    #: releases. At standstill stopping_room ≈ 0, so this is effectively "clearance
    #: has grown this far past the keep-out boundary again".
    _SAFETY_HOLD_RELEASE_MARGIN = 0.05

    #: Actuation lag (s) budgeted into the envelope's reaction window: the plant
    #: keeps executing the previous command while a brake command works through
    #: the command filter, so measured speed can still rise this long after a fire.
    _ENVELOPE_ACTUATION_LAG_S = 0.2

    #: Body-to-body clearance (m) a held vehicle must keep in hand: while a safety
    #: hold is latched, a closing proposal is admitted only if it could stop with
    #: at least this much physical clearance remaining.
    _HOLD_PHYSICAL_FLOOR = 0.05

    def _hold_admissible_command(self, result: SolverResult,
                                 selected: list, ego_pose) -> bool:
        """Whether a proposal may be applied while a safety hold is latched.

        A held vehicle must still be allowed to *leave* — the solver's
        reverse/step-aside escape is exactly the recovery path. A proposal is
        judged against every selected obstacle still inside the release margin
        (not just the one that fired: between two obstacles, backing away from
        the one ahead can close on the one behind) and passes when either

        - it does not close on that keep-out, or
        - it closes slowly enough to stop with ``_HOLD_PHYSICAL_FLOOR`` of
          body-to-body clearance still in hand. The comfort margin
          (``safe_distance``) is spendable during recovery, exactly as the OCP's
          slack treats it — without this, a vehicle parked just inside the
          comfort band admits no command at all and the hold becomes a
          standstill deadlock (observed as a 1400-tick latched stop).
        """
        x, y, yaw = ego_pose
        offsets = self.effective_ego_disc_offsets()
        discs = trajectory_utils.ego_disc_centres(x, y, yaw, offsets).reshape(-1, 2)
        command_velocity = (float(result.velocity_cmd)
                            * np.array([np.cos(yaw), np.sin(yaw)]))
        decel = self._envelope_decel()
        reaction = self.sample_time + self._ENVELOPE_ACTUATION_LAG_S
        margin_gate = float(self._gp('safe_distance'))
        keepouts = self._keepout_radii(selected)
        for obs, keepout in zip(selected, keepouts):
            centre = np.asarray(obs['state'][:2], dtype=float)
            toward = centre[None, :] - discs
            dist = np.linalg.norm(toward, axis=1)
            clearance = float(dist.min()) - float(keepout)
            if clearance >= self._SAFETY_HOLD_RELEASE_MARGIN:
                continue
            unit = toward / np.maximum(dist[:, None], 1e-9)
            closing = float(np.max(unit @ command_velocity))
            if closing <= 0.02:
                continue
            stopping_room = closing * reaction + closing**2 / (2.0 * decel)
            if stopping_room > clearance + margin_gate - self._HOLD_PHYSICAL_FLOOR:
                return False
        return True

    def _safety_brake_command(self, result: SolverResult, speed: float):
        """Bounded-decel stop action: ``(accel, steering, speed)`` for a safety stop.

        Sheds one tick of speed at :meth:`_envelope_decel` — the same deceleration
        the envelope's stopping-room formula assumes — while keeping the solver's
        steering, so braking mid-avoidance-arc does not straighten the wheel the
        way a hard zero did (that straightened lurch is what ratcheted the vehicle
        into contact). Falls back to the last applied steering when the iterate is
        not trusted.

        The returned accel deliberately bypasses ``_input_saturation`` (the caller
        applies it in place of, not before, saturation), so with
        ``envelope_decel > |max_decel|`` this publishes a harder decel than normal
        driving is allowed to plan. That is the point of the separate parameter:
        an emergency stop is not bound by the comfort limit.

        The commanded speed is monotone over a braking sequence: measured speed can
        keep *rising* through the actuation lag right after the envelope fires, and
        ``measured - step`` alone would then command increasing speeds while
        nominally braking. The bound resets whenever a tick publishes normally.
        """
        decel = self._envelope_decel()
        step = decel * self.sample_time
        self._brake_speed_bound = max(
            0.0, min(abs(speed), self._brake_speed_bound) - step)
        speed_cmd = math.copysign(self._brake_speed_bound, speed)
        accel_cmd = -math.copysign(decel, speed) if abs(speed) > 1e-3 else 0.0
        steering = float(result.steering_cmd) if result.is_optimal else self.delta_cmd
        steering = float(np.clip(steering, self.MIN_STEER_ANGLE, self.MAX_STEER_ANGLE))
        return accel_cmd, steering, speed_cmd

    def _log_solver_stats(self, result: SolverResult, selected: list = None,
                          timing: Optional[dict] = None, ego_pose=None,
                          safety: Optional[dict] = None, safety_reason: str = '',
                          applied=None) -> None:
        """Append one CSV row for this solve (no-op when logging is disabled).

        ``accel_cmd``/``steering_cmd``/``velocity_cmd`` are what the solver
        *proposed*; ``applied_*`` are what the controller actually published this
        tick (zeros on a safety stop, the held command on a bridged failure), so
        the two are never conflated. ``safety_reason`` names the intervention that
        zeroed the tick (empty when the proposed command was applied).
        """
        if self._solver_log_writer is None:
            return
        try:
            timing = timing or {}
            safety = safety or {}
            applied = applied if applied is not None else (
                float('nan'), float('nan'), float('nan'))
            n_sel, sel_id, sel_side, sel_clear, ego_clear = self._obstacle_diag(
                result, selected or [], ego_pose)
            # The tick's own pose, not a re-read of self.x/y/yaw, which the odometry
            # callback may have rebound on another thread since the solve.
            pose = ego_pose if ego_pose is not None else (
                float('nan'), float('nan'), float('nan'))
            trajectory = getattr(self, 'trajectory', None)
            previous_log_ms = self._last_solver_log_ms
            log_started = time.monotonic()
            self._solver_log_writer.writerow([
                f'{time.time():.6f}',
                getattr(self, 'current_idx', -1),
                f'{result.solve_time * 1e3:.4f}',
                result.status,
                int(result.is_optimal),
                self._consecutive_failures,
                f'{result.accel_cmd:.6f}',
                f'{result.steering_cmd:.6f}',
                f'{result.velocity_cmd:.6f}',
                result.error or '',
                n_sel,
                sel_id,
                sel_side,
                f'{sel_clear:.6f}',
                f'{ego_clear:.6f}',
                int(bool(safety_reason)),
                safety_reason,
                safety.get('obstacle_id', -1),
                f"{safety.get('physical_clearance', float('nan')):.6f}",
                f"{safety.get('closing_speed', float('nan')):.6f}",
                f"{safety.get('stopping_room', float('nan')):.6f}",
                f'{applied[0]:.6f}',
                f'{applied[1]:.6f}',
                f'{applied[2]:.6f}',
                f"{timing.get('tick_interval_ms', float('nan')):.4f}",
                f"{timing.get('reference_ms', float('nan')):.4f}",
                f"{timing.get('obstacle_ms', float('nan')):.4f}",
                f"{timing.get('solver_wall_ms', float('nan')):.4f}",
                f"{timing.get('pre_log_ms', float('nan')):.4f}",
                f'{previous_log_ms:.4f}',
                f"{timing.get('reference_cpu_ms', float('nan')):.4f}",
                f"{timing.get('obstacle_cpu_ms', float('nan')):.4f}",
                f"{timing.get('solver_cpu_ms', float('nan')):.4f}",
                f"{timing.get('pre_log_cpu_ms', float('nan')):.4f}",
                int(bool(getattr(self, '_avoidance_stop_active', False))),
                f'{pose[0]:.6f}',
                f'{pose[1]:.6f}',
                f'{pose[2]:.6f}',
                f"{safety.get('obstacle_x', float('nan')):.6f}",
                f"{safety.get('obstacle_y', float('nan')):.6f}",
                f"{safety.get('obstacle_keepout', float('nan')):.6f}",
                f"{getattr(self, '_avoidance_required_offset', float('nan')):.6f}",
                f"{getattr(self, 'max_avoidance_offset', float('nan')):.6f}",
                int(bool(getattr(self, '_no_progress_active', False))),
                int(bool(getattr(self, '_forward_escape_active', False))),
                f"{getattr(self, '_breakaway_applied', 0.0):.6f}",
                f"{getattr(trajectory, 'reference_start_s', float('nan')):.6f}",
                int(getattr(trajectory, 'counter_branch_escapes', 0)),
            ])
            self._solver_log_fh.flush()
            self._last_solver_log_ms = (time.monotonic() - log_started) * 1e3
        except (OSError, ValueError):
            pass  # never let logging disturb the control loop

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    def _declare_common_parameters(self):
        self.declare_parameter('robot_frame', 'base_link',
                               ParameterDescriptor(description='Local/body frame of the vehicle.'))
        self.declare_parameter('global_frame', 'odom',
                               ParameterDescriptor(description='Global/world frame (odom or map).'))
        self.declare_parameter('control_rate', 20.0)
        # Debug/viz publish rate. Runs on its own ReentrantCallbackGroup thread,
        # independent of the MPC control timer, so raising it does not slow the
        # control loop (only adds viz CPU). 10 Hz keeps the predicted path/goal
        # point within ~100 ms of the live state; raise toward control_rate (20)
        # for tighter viz, lower on resource-constrained hardware (Jetson).
        self.declare_parameter('debug_frequency', 10.0)
        # Per-solve solver-stats CSV log. Empty string (default) = disabled. When set
        # to a path, one row per solve tick is appended (backend-agnostic: works for
        # every MPC backend since it logs the returned SolverResult). Restart-only.
        self.declare_parameter('solver_log_file', '')
        self.declare_parameter(
            'solver_failure_mode', 'hold_last',
            ParameterDescriptor(description=(
                "Solver failure action: 'zero' publishes a zero command immediately; "
                "'hold_last' may bridge a failure subject to the count/time/saturation gates.")))
        self.declare_parameter(
            'solver_failure_hold_count', 1,
            ParameterDescriptor(description=(
                'Maximum consecutive failures allowed to hold the last command. '
                '0 disables the count gate.')))
        self.declare_parameter(
            'solver_failure_hold_time', 0.1,
            ParameterDescriptor(description=(
                'Maximum wall time in seconds since the last successful command publication '
                'during which hold_last may bridge a failure. 0 disables the time gate.')))
        self.declare_parameter(
            'solver_failure_zero_on_saturation', False,
            ParameterDescriptor(description=(
                'When true, never hold a command at an accel, steering, or speed limit. '
                'Default False: a legitimately saturated last-good command (max steer '
                'mid-corner, max-speed cruise) is safer to hold through a transient '
                'failure than to zero.')))
        self.declare_parameter(
            'distance_tolerance', 0.2,
            ParameterDescriptor(description=(
                'Look-ahead distance (m) of the target waypoint; the route ends when the '
                'vehicle is this close to its last waypoint. Under reference_start '
                "'anchor' the horizon reference also starts this far ahead.")))
        self.declare_parameter(
            'goal_tolerance', 0.0,
            ParameterDescriptor(description=(
                'Radius (m) around the final waypoint that counts as "at the goal". '
                '0.0 (default) reuses distance_tolerance, which is also the reference '
                'anchor distance -- so the vehicle stops about that far short and '
                'completion is knife-edge against the same number. Set it larger than '
                'distance_tolerance to decouple the two.')))
        self.declare_parameter('speed_tolerance', 0.5)
        self.declare_parameter('wheelbase', 0.256)
        self.declare_parameter('min_steer', -27.0)   # degrees
        self.declare_parameter('max_steer', 27.0)    # degrees
        self.declare_parameter('min_jerk', -1.5)     # m/s³
        self.declare_parameter('max_jerk', 1.5)
        self.declare_parameter('max_steer_rate', 60 / 0.17)   # deg/s
        self.declare_parameter('max_speed', 1.5)     # m/s
        self.declare_parameter('min_speed', -1.5)
        self.declare_parameter('max_accel', 3.0)     # m/s²
        self.declare_parameter('max_decel', -3.0)
        self.declare_parameter('saturate_input', True)
        self.declare_parameter('allow_reversing', True)
        self.declare_parameter('n_states', 4)
        self.declare_parameter('n_inputs', 2)
        self.declare_parameter('horizon', 25)
        self.declare_parameter('prediction_time', 0.0)
        # Cost weights: n values = the diagonal, n*n values = a full matrix (row-major).
        # Must be symmetric positive semidefinite (an asymmetric matrix is replaced by
        # its symmetric part); see weight_psd_projection for indefinite input.
        _weight_desc = ('{n} values (diagonal) or {nn} values (full {n}x{n} matrix, '
                        'row-major); symmetric positive semidefinite.')
        for _name, _default, _n in (('R', [0.1, 0.1], 2), ('Rd', [10.0, 100.0], 2),
                                    ('Q', [1.0, 1.0, 10.0, 10.0], 4),
                                    ('Qf', [0.04, 0.04, 0.1, 1.0], 4)):
            self.declare_parameter(_name, _default, descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE_ARRAY,
                description=_weight_desc.format(n=_n, nn=_n * _n)))
        self.declare_parameter('weight_psd_projection', False, descriptor=ParameterDescriptor(
            description='False: reject a weight matrix with a negative eigenvalue. True: '
                        'replace it by the nearest PSD matrix (Frobenius norm) and warn.'))
        self.declare_parameter('weight_psd_floor', 0.0, descriptor=ParameterDescriptor(
            description='Eigenvalue floor (>= 0) used by weight_psd_projection.'))
        self.declare_parameter('path_topic', 'trajectory/path')
        self.declare_parameter(
            'path_qos', 'transient_local',
            ParameterDescriptor(description=(
                "QoS durability for the path subscription. "
                "'transient_local' (default): latching — waypoint_loader style. "
                "'volatile': live replanning — Nav2 /plan style.")))
        self.declare_parameter('speed_topic', 'trajectory/speed')
        self.declare_parameter('odom_topic', self._odom_topic_default)
        self.declare_parameter('acceleration_topic', 'accel/local')
        self.declare_parameter('ackermann_cmd_topic', 'drive')
        self.declare_parameter('publish_twist_topic', True)
        self.declare_parameter('twist_topic', 'cmd_vel')
        self.declare_parameter('desired_speed', 0.0)
        # Reference speed policy (see _apply_speed_policy / generate_reference_trajectory_by_interpolation)
        self.declare_parameter('use_speed_profile', True)    # track the recorded speed profile over the horizon
        self.declare_parameter('max_lateral_accel', 3.0)     # m/s²; curvature speed cap v ≤ sqrt(a_lat/|κ|). 0 disables
        self.declare_parameter('min_reference_speed', 0.3)   # m/s; forward creep floor to lift a noisy near-zero start
        # Drivetrain breakaway floor. From rest the published speed is the solver's
        # one-step state, v_measured + a*dt, so it is capped at max_accel*dt no matter
        # what the reference asks for -- 0.15 m/s at the defaults. Measured on gosling1
        # (2026-08-07, speed staircase): a stopped motor needs 0.18 m/s forward /
        # 0.15 m/s reverse to turn reliably on stands, and about the same on the ground
        # (2026-08-08, floor off: forward median 0.185 m/s, range 0.124-0.198).
        # The ceiling therefore sits below the floor and the vehicle cannot reliably
        # start itself; when an external event stops it mid-drive, restart takes
        # 0.5-0.8 s of sub-deadband creep instead of one tick. This republishes the
        # solver's command at a magnitude the drivetrain actually responds to while it
        # is stalled, and hands control straight back once the vehicle is rolling.
        # It is a property of one drivetrain, not of the controller: default 0.0 =
        # disabled, set it per platform. `min_reference_speed` cannot substitute --
        # that floors the *reference*, and the published command is derived from the
        # measured speed, not from the reference.
        self.declare_parameter('breakaway_speed', 0.0)        # m/s; 0 disables
        self.declare_parameter('breakaway_engage_speed', 0.05)  # m/s; |v| below this counts as stopped
        self.declare_parameter('breakaway_release_speed', 0.0)  # m/s; 0 = half of breakaway_speed
        # Reference-index advance mode. True = along-track (arc-length) projection: the
        # target index advances with longitudinal progress even when the vehicle is held
        # laterally off the line (obstacle-avoidance swerve), so it never freezes at a
        # standoff. False = legacy Euclidean distance-gate. See utils/Trajectory.py.
        self.declare_parameter('arclength_index_advance', True)
        # Forward arc-length span (m) of the arc-length projection window. Kept short
        # so the projection cannot leap to end-of-path points sitting physically near
        # the start on a closed loop; must be < loop length and > one tick's travel.
        self.declare_parameter('projection_window', 5.0)
        # Where the horizon reference starts: 'projection' = at the vehicle's own arc
        # length on the path; 'anchor' = at the look-ahead target distance_tolerance
        # ahead, the earlier behaviour, which drives the vehicle above its speed
        # profile (by ~0.2 m/s at distance_tolerance 0.2 on an F1/10). Kept to
        # reproduce earlier results and as a per-platform rollback.
        self.declare_parameter('reference_start', 'projection')
        # How the published speed is formed from a solve. 'state' = the plan's
        # one-step speed, measured speed + a0*dt, so every command restarts from the
        # odometry and from rest is capped at max_accel*dt. 'integrated' = the last
        # published speed + a0*dt: the command ramps at the planned acceleration like
        # a speed setpoint on a vehicle with its own speed loop (an F1/10 VESC), so
        # tick-to-tick changes never exceed max_accel*dt and a stopped car's command
        # keeps rising until it moves. To stop a stalled car winding it up, it is held
        # within `speed_command_max_lead` of the 'state' command, and it never crosses
        # zero ahead of the plan. Restart-only.
        self.declare_parameter('speed_command_mode', 'state')
        # m/s. Steady lead of a speed setpoint over a first-order speed loop at
        # acceleration a is about a * (tau + delay); 2.5 * (0.11 + 0.045) = 0.39 on
        # gosling1 (2026-12-19), less the a*dt already in the 'state' command.
        self.declare_parameter('speed_command_max_lead', 0.5)
        # m/s^2. Rate limit the actuator applies to each speed command before its speed
        # loop sees it (ackermann_to_vesc: 2.5 on gosling1, against the previous
        # limited command, using the time between messages, skipped after a gap of
        # 1 s or more). 'integrated' advances that limited setpoint, so a zeroing
        # intervention does not restart it from 0 when the car only dropped it by
        # rate*dt. 0 = the actuator applies commands as sent. Restart-only.
        self.declare_parameter('speed_command_rate_limit', 0.0)
        self.declare_parameter(
            'loop', 0,
            ParameterDescriptor(
                type=ParameterType.PARAMETER_INTEGER,
                description=(
                    'Trajectory repetition mode. '
                    '0 = stop at goal (default). '
                    '-1 = loop indefinitely. '
                    'N > 0 = run the trajectory N times total then stop.')))
        self.declare_parameter('n_ind_search', 10)
        self.declare_parameter('smooth_yaw', False)
        self.declare_parameter('debug', False)
        self.declare_parameter('num_obstacles', 0)
        self.declare_parameter('ego_radius', -1.0)
        # Longitudinal offsets (m, + forward from the rear-axle reference point) of the
        # ego collision discs; every disc carries ego_radius. The default [0.0] is the
        # single legacy disc on the reference point. Two or more discs cover a body that
        # extends past the rear axle without inflating one radius to the circumscribing
        # one — see trajectory_utils.resolve_ego_disc_offsets. Restart-only (the disc
        # count is baked into the OCP constraint rows at build time).
        self.declare_parameter('ego_disc_offsets', [0.0])
        # Extra keep-out buffer added to (ego_radius + obstacle_radius) when building
        # the obstacle constraint. Restart-only (baked into the OCP at build time).
        self.declare_parameter('safe_distance', 0.5)
        self.declare_parameter('decompose_obstacle_boxes', False)
        self.declare_parameter('obstacle_max_discs', 3)
        self.declare_parameter('min_obstacle_radius', 0.3)
        self.declare_parameter('obstacle_ingest_radius', 0.0)
        self.declare_parameter('max_avoidance_offset', 0.0)
        self.declare_parameter('keepout_engagement_distance', 0.0)
        self.declare_parameter('forward_escape_enabled', False)
        self.declare_parameter('forward_escape_speed', 1.0)
        self.declare_parameter('obstacle_topic', 'fake_obstacles/object_array')
        self.declare_parameter('obstacle_collision_avoidance_method', 'euclidean')
        # Propagate each obstacle over the horizon at the constant velocity reported in
        # its twist, so stage k keeps out of where it will be rather than where it was.
        # A zero/absent twist reduces this exactly to a static fill; turn it off when a
        # perception feed reports velocities too noisy to extrapolate.
        self.declare_parameter('predict_obstacle_motion', True)
        # State-based braking envelope on/off (hot-reloadable). Off, the check still
        # runs and its diagnostics are logged every tick — it just never intervenes —
        # so an A/B run compares identical CSV columns.
        self.declare_parameter('obstacle_braking_envelope', True)
        # Deceleration (m/s², magnitude) the braking envelope assumes for a
        # last-resort stop. 0.0 = follow |max_decel|, which is the historical
        # behaviour. Kept separate because max_decel is a *comfort* planning value
        # that also shapes the reference speed ramp and the stop-before-keep-out
        # profile: raising it globally to shrink the envelope changes normal
        # driving everywhere. A real vehicle brakes far harder than it plans to.
        self.declare_parameter('envelope_decel', 0.0)
        self.declare_parameter('progress_watchdog_enabled', True)
        self.declare_parameter('progress_watchdog_timeout', 5.0)
        self.declare_parameter('actuator_feedback_topic', '')
        self.declare_parameter('delay_compensation_enabled', False)
        self.declare_parameter('delay_compensation_method', 'forward_simulation')
        self.declare_parameter('estimated_delay', 0.0)

        self.declare_parameter(
            'executor_threads', 3,
            ParameterDescriptor(description=(
                'Number of threads for MultiThreadedExecutor. '
                'Minimum 3 (MPC timer + subscriptions + debug timer). '
                'Increase on multi-core hardware (e.g. 4-6 on Jetson Orin).')))

        # Bryson's rule weight parameters (active when use_bryson_weights: true)
        self.declare_parameter('use_bryson_weights', False)
        self.declare_parameter('max_error_x', 1.0)    # m
        self.declare_parameter('max_error_y', 0.3)    # m
        self.declare_parameter('max_error_v', 0.5)    # m/s
        self.declare_parameter('max_error_psi', 0.1)  # rad
        self.declare_parameter('bryson_max_accel', 3.0)   # m/s²
        self.declare_parameter('bryson_max_steer', 0.4)   # rads

    def _gp(self, name):
        return self.get_parameter(name).value

    def _read_parameters(self):
        self.robot_frame = self._gp('robot_frame')
        self.global_frame = self._gp('global_frame')
        self.control_rate = self._gp('control_rate')
        self.debug_frequency = self._gp('debug_frequency')
        self.solver_failure_mode = str(self._gp('solver_failure_mode')).strip().lower()
        if self.solver_failure_mode not in ('zero', 'hold_last'):
            self.get_logger().warn(
                f"Invalid solver_failure_mode='{self.solver_failure_mode}'; "
                "falling back to the fail-safe 'zero' mode.")
            self.solver_failure_mode = 'zero'
        self.solver_failure_hold_count = max(
            0, int(self._gp('solver_failure_hold_count')))
        self.solver_failure_hold_time = max(
            0.0, float(self._gp('solver_failure_hold_time')))
        self.solver_failure_zero_on_saturation = bool(
            self._gp('solver_failure_zero_on_saturation'))
        if (self.solver_failure_mode == 'hold_last'
                and self.solver_failure_hold_count == 0
                and self.solver_failure_hold_time == 0.0):
            self.get_logger().warn(
                'solver_failure_mode=hold_last has both hold gates disabled; '
                'failures will publish zero commands rather than hold without a bound.')
        self.distance_tolerance = self._gp('distance_tolerance')
        self.goal_tolerance = self._gp('goal_tolerance')
        self.speed_tolerance = self._gp('speed_tolerance')
        self.WHEELBASE = self._gp('wheelbase')
        self.MAX_STEER_ANGLE = math.radians(self._gp('max_steer'))
        self.MIN_STEER_ANGLE = math.radians(self._gp('min_steer'))
        _max_steer_deg = self._gp('max_steer')
        if _max_steer_deg > 180.0:
            self.get_logger().warn(
                f'max_steer={_max_steer_deg} deg exceeds 180° — physically impossible; '
                f'clamping will apply. Check your config.')
        elif 0 < _max_steer_deg < 5.0:
            self.get_logger().warn(
                f'max_steer={_max_steer_deg} deg is suspiciously small. '
                f'This parameter expects degrees — did you accidentally enter radians? '
                f'({_max_steer_deg} rad ≈ {math.degrees(_max_steer_deg):.1f}°)')
        self.MIN_JERK = self._gp('min_jerk')
        self.MAX_JERK = self._gp('max_jerk')
        self.MAX_STEER_RATE = math.radians(self._gp('max_steer_rate'))
        self.MAX_SPEED = self._gp('max_speed')
        self.MIN_SPEED = self._gp('min_speed')
        self.MAX_ACCEL = self._gp('max_accel')
        self.MAX_DECEL = self._gp('max_decel')
        self.ENVELOPE_DECEL = self._gp('envelope_decel')
        self.saturate_input = self._gp('saturate_input')
        self.allow_reversing = self._gp('allow_reversing')
        if not self.allow_reversing:
            self.MIN_SPEED = 0.0
        self.NX = self._gp('n_states')
        self.NU = self._gp('n_inputs')
        self.horizon = int(self._gp('horizon'))
        self.prediction_time = self._gp('prediction_time')
        self._recompute_weights()
        self.path_topic = self._gp('path_topic')
        self.path_qos = self._gp('path_qos')
        self.speed_topic = self._gp('speed_topic')
        self.odom_topic = self._gp('odom_topic')
        self.acceleration_topic = self._gp('acceleration_topic')
        self.ackermann_cmd_topic = self._gp('ackermann_cmd_topic')
        self.actuator_feedback_topic = self._gp('actuator_feedback_topic')
        self.delay_compensation_enabled = self._gp('delay_compensation_enabled')
        self.delay_compensation_method = self._gp('delay_compensation_method')
        self.estimated_delay = self._gp('estimated_delay')
        self.publish_twist_topic = self._gp('publish_twist_topic')
        self.twist_topic = self._gp('twist_topic')
        self.desired_speed = self._gp('desired_speed')
        self.use_speed_profile = self._gp('use_speed_profile')
        self.max_lateral_accel = self._gp('max_lateral_accel')
        self.arclength_index_advance = self._gp('arclength_index_advance')
        self.projection_window = self._gp('projection_window')
        self.reference_start = str(self._gp('reference_start'))
        if self.reference_start not in _REFERENCE_STARTS:
            # Fatal: an A/B arm or a platform pin that silently ran the other start
            # would be worse than not starting.
            raise ValueError(
                f"reference_start must be one of {_REFERENCE_STARTS}, "
                f"got '{self.reference_start}'")
        self.get_logger().info(f'Reference start: {self.reference_start}')
        self.speed_command_mode = str(self._gp('speed_command_mode')).strip().lower()
        if self.speed_command_mode not in _SPEED_COMMAND_MODES:
            # Fatal for the same reason as reference_start.
            raise ValueError(
                f"speed_command_mode must be one of {_SPEED_COMMAND_MODES}, "
                f"got '{self.speed_command_mode}'")
        self.speed_command_max_lead = max(0.0, float(self._gp('speed_command_max_lead')))
        self.speed_command_rate_limit = max(
            0.0, float(self._gp('speed_command_rate_limit')))
        self.get_logger().info(
            f'Speed command: {self.speed_command_mode}'
            + (f' (max lead {self.speed_command_max_lead:.2f} m/s, actuator rate limit '
               f'{self.speed_command_rate_limit:.2f} m/s^2)'
               if self.speed_command_mode == 'integrated' else ''))
        self.min_reference_speed = self._gp('min_reference_speed')
        self.breakaway_speed = self._gp('breakaway_speed')
        self.breakaway_engage_speed = self._gp('breakaway_engage_speed')
        self.breakaway_release_speed = self._gp('breakaway_release_speed')
        self.loop = int(self._gp('loop'))
        self.n_ind_search = self._gp('n_ind_search')
        self.smooth_yaw = self._gp('smooth_yaw')
        self.debug = self._gp('debug')
        self._num_obstacles = self._gp('num_obstacles')
        self._predict_obstacle_motion = self._gp('predict_obstacle_motion')
        self.decompose_obstacle_boxes = bool(self._gp('decompose_obstacle_boxes'))
        self.obstacle_max_discs = max(1, int(self._gp('obstacle_max_discs')))
        self.min_obstacle_radius = max(0.0, float(self._gp('min_obstacle_radius')))
        self.obstacle_ingest_radius = max(0.0, float(self._gp('obstacle_ingest_radius')))
        self.max_avoidance_offset = max(0.0, float(self._gp('max_avoidance_offset')))
        self.keepout_engagement_distance = max(
            0.0, float(self._gp('keepout_engagement_distance')))
        self.forward_escape_enabled = bool(self._gp('forward_escape_enabled'))
        self.forward_escape_speed = max(0.0, float(self._gp('forward_escape_speed')))
        self.obstacle_braking_envelope = bool(self._gp('obstacle_braking_envelope'))
        self.progress_watchdog_enabled = bool(self._gp('progress_watchdog_enabled'))
        self.progress_watchdog_timeout = max(
            0.0, float(self._gp('progress_watchdog_timeout')))
        # Latched safety hold: armed on the first envelope fire, released only once
        # the keep-out margin recovers (see _control_timer_callback). Without the
        # latch the envelope zeroes single ticks while the solver's creep command is
        # applied on the alternating ticks, ratcheting the vehicle into contact.
        self._safety_hold = False
        self._brake_speed_bound = float('inf')
        self._progress_watchdog = ProgressWatchdog(self.progress_watchdog_timeout)
        self._avoidance_stop_latch = AvoidanceStopLatch()
        self._avoidance_stop_active = False
        self._forward_escape = ForwardEscapeRecovery()
        self._forward_escape_active = False
        self._forward_escape_relief_ids = frozenset()
        #: Watchdog verdict for this tick, logged separately from `safety_reason`
        #: because an intervention already holding the vehicle keeps that column.
        self._no_progress_active = False
        #: Worst group's required lateral detour on the last projection (diagnostic).
        self._avoidance_required_offset = float('nan')
        self._avoidance_required_offsets = {}
        self.dt = self.sample_time = 1.0 / self.control_rate
        if not self.prediction_time:
            self.prediction_time = self.sample_time * self.horizon

        np.set_printoptions(suppress=True)

    def _init_state(self):
        self.x = self.y = self.yaw = self.speed = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.omega = self.yaw_rate = self.acceleration = 0.0
        self.direction = 1.0
        self.rear_x = self.rear_y = 0.0
        self.cumulative_distance = 0.0

        self.acc_cmd = self.delta_cmd = self.velocity_cmd = 0.0
        # The speed last sent to the vehicle: the base of the 'integrated' command.
        # The speed setpoint the actuator holds after its own rate limit, and the ROS
        # time (s) of the last command, for the 'integrated' speed command.
        self._speed_setpoint = 0.0
        self._last_command_time = None
        # Breakaway-floor latch: engaged while the vehicle is stalled against a
        # command that wants motion, released once it is measurably rolling.
        # `_breakaway_sign` is the commanded direction captured at engage; a change
        # in it releases the latch, which the measured speed cannot do reliably at
        # standstill because it dithers across zero.
        self._breakaway_active = False
        self._breakaway_applied = 0.0
        self._breakaway_sign = 0.0
        self.jerk_cmd: Optional[float] = None
        self.delta_rate_cmd: Optional[float] = None

        self.zk = np.zeros((self.NX, 1))
        self.uk = np.zeros((self.NU, 1))
        self.u_prev = np.zeros((self.NU, 1))
        self.xref = np.zeros((self.horizon + 1, self.NX))
        self.mpc_predicted_states = np.zeros((self.horizon + 1, self.NX))
        self.mpc_predicted_inputs = np.zeros((self.horizon, self.NU))

        self.initial_pose_received = False
        self.initial_accel_received = False
        self.path_received = False
        self.desired_speed_received = False
        self.mpc_initialized = False
        self.trajectory_initialized = False
        self.stop_flag = False

        self.path = None
        self.des_yaw_list = None
        self.speeds = None
        self.current_idx = 0
        self.target_point = None
        self.final_idx = None
        self.final_goal = None
        self.final_goal_reached = False
        self._loop_count = 0
        self.state_frame_id = ''

        self.solution_time = 0.0
        self.solver_iteration_count = 0
        self.run_count = 0
        self.solution_status = False
        self.warmstart_variables = {}
        self._consecutive_failures = 0
        self._last_successful_command_monotonic: Optional[float] = None
        self._last_control_tick_monotonic: Optional[float] = None
        #: Previous tick stamped on the ROS clock (sim time under use_sim_time).
        self._last_control_tick_ros = None
        self._last_solver_log_ms = float('nan')

        self._last_odom_stamp = None

        self.obstacles: list = []
        self._obstacle_topic_name = ''
        self._last_obstacle_msg_time = None
        # None until the first odometry: the ingestion gate cannot know where the ego is,
        # so it ingests everything rather than silently dropping a real obstacle.
        self._ingest_gate_xy: Optional[tuple] = None
        self.n_obstacle_states: int = 3
        self.obstacle_states: Optional[np.ndarray] = None
        # Per-obstacle go-around side memory for the keep-out reference projection.
        # Head-on, the shortest-way arc side is knife-edge and flips tick-to-tick
        # without this, and the vehicle chases an alternating left/right target.
        # Keyed by obstacle id rather than by position in the selected list: the
        # selection order shifts as the vehicle moves, and a positional list would
        # hand one obstacle's committed side to another.
        self._keepout_side_hints: dict = {}

        self.trajectory = Trajectory(
            search_index_number=10,
            goal_tolerance=self.distance_tolerance,
            stop_speed=self.speed_tolerance,
        )

        self.mutex = threading.Lock()
        # Held for a whole control tick and while a new path or speed profile is
        # swapped in, so a tick never runs on a half-replaced route.
        self._route_lock = threading.RLock()
        self._path_stamp_ns = 0
        self._path_accepted_at = -math.inf  # time.monotonic() of the last path swap
        self._pending_speeds: Optional[np.ndarray] = None  # received, not yet paired
        self._speeds_paired = False  # self.speeds is the profile sent for self.path
        self._u_prev_from_echo = False
        self._warned_twist_frame = False
        self._warned_pose_frame = False
        self._warned_reference_fallback = False
        # These are latest-value holders, not history buffers: the control loop
        # (control_rate Hz) pushes one frame per tick and the debug publisher
        # (debug_frequency Hz) consumes the most recent one. With maxsize=1,
        # update_queue() always overwrites with the newest frame and the
        # consumer's get() returns it — so the viz never trails the live state.
        # A larger buffer made get() (FIFO front) return stale frames, which
        # showed up in RViz as the goal point / predicted path lagging the vehicle.
        _q = 1
        self.location_queue = queue.Queue(maxsize=_q)
        self.mpc_reference_states_queue = queue.Queue(maxsize=_q)
        self.mpc_predicted_states_queue = queue.Queue(maxsize=_q)
        self.goal_queue = queue.Queue(maxsize=_q)

        self.add_on_set_parameters_callback(self.parameter_change_callback)

    def _setup_tf(self):
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Detect clock jumps (e.g. ROSBAG loop/seek or sim-time resets). A backward
        # jump invalidates the TF buffer (holds "future" transforms), the stale-odom
        # timestamp comparison, and the trajectory's notion of elapsed time. Trigger on
        # any backward jump or a large forward jump, and on a clock-type change.
        threshold = JumpThreshold(
            min_forward=Duration(seconds=10.0),
            min_backward=Duration(seconds=-0.001),
            on_clock_change=True)
        # Keep the handle alive — it is unregistered when garbage-collected.
        self._jump_handle = self.get_clock().create_jump_callback(
            threshold, pre_callback=None, post_callback=self._on_time_jump)

    def _on_time_jump(self, time_jump: TimeJump):
        """Recover from a clock discontinuity (ROSBAG loop/seek, sim-time reset).

        Clears the TF buffer (its cached transforms are now stamped in the wrong
        epoch) and resets timing-derived state so the stale-odom guard and warm
        starts do not act on pre-jump data. Sensor callbacks re-populate state on
        the next message after the jump.

        On a backward jump (bag replay loop): if looping is enabled, the trajectory
        index is also reset to the start because the bag's odometry is replaying from
        the beginning. This does not count against the loop limit — the bag reset is
        an external event, not a controller-driven lap completion.
        """
        delta_s = time_jump.delta.nanoseconds * 1e-9
        self.get_logger().warn(
            f'Time jump detected (delta={delta_s:.3f}s); clearing TF buffer and resetting timing state.')

        self.tf_buffer.clear()
        with self.mutex:
            self._last_odom_stamp = None
            self.u_prev[:, :] = 0.0
            self._u_prev_from_echo = False
        self._consecutive_failures = 0

        if delta_s < 0 and self.loop != 0 and self.trajectory_initialized:
            self._reset_lap_progress()
            self.get_logger().info(
                'Backward time jump with looping enabled — trajectory index reset to start '
                '(loop count unchanged).')

    def _setup_pub_sub(self):
        self.subscription_group = ReentrantCallbackGroup()
        self.mpc_group = MutuallyExclusiveCallbackGroup()
        self.debug_group = ReentrantCallbackGroup()

        latching_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        if self.path_qos == 'volatile':
            path_sub_qos = QoSProfile(depth=1, durability=DurabilityPolicy.VOLATILE)
            self.get_logger().info(
                f'Path subscription QoS: VOLATILE (Nav2 mode) on {self.path_topic}')
        else:
            path_sub_qos = latching_qos

        self.path_sub = self.create_subscription(
            Path, self.path_topic, self.path_callback,
            qos_profile=path_sub_qos)
        self.speed_sub = self.create_subscription(
            Float32MultiArray, self.speed_topic, self.desired_speed_callback,
            qos_profile=latching_qos)
        self.odom_sub = self.create_subscription(
            Odometry, self.odom_topic, self.odom_callback,
            1, callback_group=self.subscription_group)
        self.accel_sub = self.create_subscription(
            AccelWithCovarianceStamped, self.acceleration_topic, self.acceleration_callback,
            1, callback_group=self.subscription_group)
        self.drive_echo_sub = self.create_subscription(
            AckermannDriveStamped, self.ackermann_cmd_topic, self._drive_echo_callback,
            1, callback_group=self.subscription_group)
        if self.actuator_feedback_topic and self.actuator_feedback_topic != self.ackermann_cmd_topic:
            self.actuator_feedback_sub = self.create_subscription(
                AckermannDriveStamped, self.actuator_feedback_topic, self._drive_echo_callback,
                1, callback_group=self.subscription_group)
            self.get_logger().info(
                f'Actuator feedback u_prev source: {self.actuator_feedback_topic}')

        self.ackermann_cmd_pub = self.create_publisher(
            AckermannDriveStamped, self.ackermann_cmd_topic, 1)
        self.steer_pub = self.create_publisher(Float32, 'mpc/des_steer', 1)
        self.speed_pub = self.create_publisher(Float32, 'mpc/des_speed', 1)
        self.yaw_rate_pub = self.create_publisher(Float32, 'mpc/des_yaw_rate', 1)
        if self.publish_twist_topic:
            self.twist_cmd_pub = self.create_publisher(TwistStamped, self.twist_topic, 1)
        self.mpc_goal_pub = self.create_publisher(PointStamped, 'mpc/goal_point', 1)
        self.mpc_path_pub = self.create_publisher(Path, 'mpc/predicted_path', 1)
        self.mpc_reference_path_pub = self.create_publisher(Path, 'mpc/reference_path', 1)
        self.solve_time_pub = self.create_publisher(Float32, 'mpc/solve_time', 1)

        if self._num_obstacles > 0 and OBSTACLES_AVAILABLE:
            obstacle_topic = self._gp('obstacle_topic')
            self.obstacle_sub = self.create_subscription(
                ObjectArray, obstacle_topic, self._obstacle_callback, 1,
                callback_group=self.subscription_group)
            self.get_logger().info(
                f'Obstacle avoidance enabled: {self._num_obstacles} obstacles on {obstacle_topic}')
            self._obstacle_topic_name = obstacle_topic
            self._last_obstacle_msg_time = None
        elif self._num_obstacles > 0:
            self.get_logger().warn(
                'num_obstacles > 0 but derived_object_msgs not available.')

        self.mpc_timer = self.create_timer(
            self.sample_time, self._control_tick,
            callback_group=self.mpc_group)
        if self.debug_frequency > 0:
            self.debug_timer = self.create_timer(
                1.0 / self.debug_frequency, self.publish_debug_topics,
                callback_group=self.debug_group)

    # ------------------------------------------------------------------
    # Subscriptions callbacks
    # ------------------------------------------------------------------

    async def path_callback(self, data: Path):
        path_frame_id = data.header.frame_id

        # Resolve TF if path is not already in the controller's global frame.
        tf_tx = tf_ty = tf_yaw = 0.0
        if path_frame_id and self.global_frame and path_frame_id != self.global_frame:
            try:
                # wait_for_transform_async blocks this coroutine (non-blocking to executor)
                # until the transform is available. This is critical when path arrives via
                # transient-local QoS before TF is up — lookup_transform_async raises
                # immediately on a missing transform and the callback would return early,
                # never to be called again by the latching publisher.
                self.get_logger().info(
                    f'path_callback: waiting for TF {path_frame_id} → {self.global_frame}')
                await self.tf_buffer.wait_for_transform_async(
                    self.global_frame, path_frame_id, Time())
                tf_stamped = self.tf_buffer.lookup_transform(
                    self.global_frame, path_frame_id, Time())
                t = tf_stamped.transform.translation
                r = tf_stamped.transform.rotation
                tf_tx, tf_ty = t.x, t.y
                _, _, tf_yaw = tf_transformations.euler_from_quaternion(
                    [r.x, r.y, r.z, r.w])
            except Exception as e:
                self.get_logger().error(
                    f'path_callback: cannot transform {path_frame_id} → '
                    f'{self.global_frame}: {e}')
                return
        elif path_frame_id and not self.global_frame:
            self.get_logger().warn(
                f'global_frame is empty; path frame "{path_frame_id}" will be used as-is '
                '(no TF transform applied). Set global_frame to enable frame correction.',
                throttle_duration_sec=10.0)

        # todo: switch to numpy and vectorize since data.poses is just a list of poses
        cos_tf = math.cos(tf_yaw)
        sin_tf = math.sin(tf_yaw)

        coordinate_list, yaw_list = [], []
        for pose_msg in data.poses:
            p = pose_msg.pose.position
            # todo: compare with tf2_geometry_msgs.do_transform_pose()
            coordinate_list.append([
                cos_tf * p.x - sin_tf * p.y + tf_tx,
                sin_tf * p.x + cos_tf * p.y + tf_ty,
            ])
            q = pose_msg.pose.orientation
            _, _, yaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])
            yaw_list.append(yaw + tf_yaw)

        new_path = np.array(coordinate_list)
        new_yaw = np.array(yaw_list)

        if new_path.shape[0] < 2:
            self.get_logger().warn(
                f'path_callback: received path with {new_path.shape[0]} pose(s) '
                '— need ≥ 2 for curvature; ignoring.')
            return

        # Reject malformed paths (NaN/inf coordinates or yaw) at ingestion rather than
        # letting them propagate: a non-finite path otherwise crashes downstream at the
        # curvature filter, the speed/dt timing, or the KD-tree build. Drop it with a
        # warning and retain the previously latched path.
        if not (np.all(np.isfinite(new_path)) and np.all(np.isfinite(new_yaw))):
            self.get_logger().warn(
                'path_callback: received a path with non-finite (NaN/inf) coordinates; '
                'ignoring and retaining the previous path.')
            return

        with self._route_lock:
            self._accept_path(new_path, new_yaw, Time.from_msg(data.header.stamp).nanoseconds)

    def _accept_path(self, new_path: np.ndarray, new_yaw: np.ndarray, stamp_ns: int):
        """Swap in a validated path. The caller holds ``_route_lock``."""
        # Ignore identical re-delivery of the same path: transient-local/latched
        # redelivery, or a planner republishing an unchanged plan. Nothing to rebuild.
        # The exception is a finished run whose latched path is published again with a
        # newer stamp: that is a request to drive it again. Redelivery keeps the old
        # stamp, and a volatile source (a live planner) repeats itself on a timer, so
        # neither may restart a vehicle that is parked at the goal.
        if self.path_received and np.array_equal(new_path, self.path):
            if not (self.final_goal_reached and self.path_qos != 'volatile'
                    and stamp_ns > self._path_stamp_ns):
                return
            self.get_logger().info('Finished path published again; restarting it.')
        self._path_stamp_ns = stamp_ns

        # A different path arriving after one is already active is a replan
        # (e.g. Nav2 publishing a fresh /plan). The trajectory's speed/dt columns,
        # final_goal speed, KD-tree and lap progress are all tied to the previous
        # path, so force a lazy re-init via _init_trajectory. Drop the
        # trajectory_initialized flag first so the control timer stops consuming the
        # old trajectory while we rewrite it, and re-anchor progress to the new start.
        is_replan = self.path_received
        if is_replan:
            self.trajectory_initialized = False
            # Clear the goal latch so a fresh plan resumes tracking even if the
            # previous one had already finished (final_goal_reached) or stacked up
            # solver failures. Laps counted for a finished run do not carry over.
            if self.final_goal_reached:
                self._loop_count = 0
            self.final_goal_reached = False
            self._consecutive_failures = 0
            self._reset_lap_progress()
            if not self.desired_speed_received:
                # Speed was synthesized from desired_speed for the previous length;
                # clear it so _init_trajectory re-synthesizes it for the new path.
                self.speeds = None

        self.path = new_path
        self.des_yaw_list = new_yaw
        self.path_received = True
        self.final_idx = self.path.shape[0] - 1
        self.final_goal = self.path[self.final_idx, :]
        self.target_point = self.path[self.current_idx, :]
        self.update_queue(self.goal_queue, self.target_point[0:2])

        self.trajectory.trajectory = np.zeros(
            (self.path.shape[0], len(self.trajectory.trajectory_keys)))
        tc = self.trajectory.trajectory_key_to_column
        self.trajectory.trajectory[:, tc['x']] = self.path[:, 0]
        self.trajectory.trajectory[:, tc['y']] = self.path[:, 1]
        self.trajectory.trajectory[:, tc['yaw']] = self.des_yaw_list

        cdists = trajectory_utils.cumulative_distance_along_path(
            self.trajectory.trajectory[:, [tc['x'], tc['y']]])
        curvs = trajectory_utils.calculate_curvature_all(
            cdists, self.trajectory.trajectory[:, tc['yaw']], smooth=True)
        self.trajectory.trajectory[:, tc['curvature']] = curvs
        self.trajectory.trajectory[:, tc['cum_dist']] = cdists

        # reset kdtree so it is rebuilt against the new path
        self.trajectory.waypoint_kdtree = None

        # Speeds that arrived ahead of this path belong to it; otherwise they are
        # still on their way and the control tick waits for them.
        self._path_accepted_at = time.monotonic()
        self._speeds_paired = False
        self._pair_pending_speeds()

    def desired_speed_callback(self, data: Float32MultiArray):
        """Store a speed profile and pair it with the path it was sent for.

        A path whose speeds have already been paired keeps them: a message arriving
        well after that is taken as the profile of the next path, not of this one.
        """
        with self._route_lock:
            self._pending_speeds = np.array(list(data.data), dtype=float)
            self.desired_speed_received = True
            if self.path_received and (
                    not self._speeds_paired or self._in_speed_pairing_window()):
                if self._pair_pending_speeds():
                    # Rebuild the timing/speed columns on the next tick. Progress along
                    # the path is kept.
                    self.trajectory_initialized = False

    def _in_speed_pairing_window(self) -> bool:
        return time.monotonic() - self._path_accepted_at <= _SPEED_PAIRING_WINDOW_S

    def _pair_pending_speeds(self) -> bool:
        """Adopt the pending speeds if they fit the current path."""
        if self._pending_speeds is None or len(self._pending_speeds) != len(self.path):
            return False
        self.speeds = self._pending_speeds
        self._pending_speeds = None
        self._speeds_paired = True
        return True

    def _hold_for_speeds(self) -> bool:
        """Whether to hold zero because the current path's speeds are still in flight.

        Starting without them would drive the previous path's profile, or a
        forward-only one, over a path that may contain a reverse leg. Bounded, so a
        source that sends no new speeds still runs, and skipped for a live planner,
        which replans while moving and sends none.
        """
        return (self.path_received and not self.trajectory_initialized
                and self.desired_speed_received and not self._speeds_paired
                and self.path_qos != 'volatile' and self._in_speed_pairing_window())

    def odom_callback(self, data: Odometry):
        self.state_frame_id = data.header.frame_id
        self._last_odom_stamp = self.get_clock().now()

        pose = data.pose.pose
        twist = data.twist.twist
        x = pose.position.x
        y = pose.position.y
        q = pose.orientation
        _, _, yaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

        # Transform pose to global_frame when the localizer publishes in a different frame
        # (e.g. odom frame while global_frame='map'). Uses the latest cached TF entry so
        # this is non-blocking at 50 Hz. Skips silently (with one logged warning) until TF
        # is available — the raw pose is used in the meantime.
        pose_frame = data.header.frame_id
        if pose_frame and self.global_frame and pose_frame != self.global_frame:
            try:
                tf = self.tf_buffer.lookup_transform(self.global_frame, pose_frame, Time())
                t = tf.transform.translation
                r = tf.transform.rotation
                _, _, tf_yaw = tf_transformations.euler_from_quaternion(
                    [r.x, r.y, r.z, r.w])
                c, s = math.cos(tf_yaw), math.sin(tf_yaw)
                x, y = c * x - s * y + t.x, s * x + c * y + t.y
                yaw += tf_yaw
            except Exception:
                if not self._warned_pose_frame:
                    self.get_logger().warn(
                        f'odom frame "{pose_frame}" != global_frame "{self.global_frame}"; '
                        'TF not yet available — using raw odom pose until transform appears.')
                    self._warned_pose_frame = True

        # Project twist to body frame when the localizer publishes it in the world frame.
        # ROS 2 convention: twist is in child_frame_id. If that differs from robot_frame,
        # rotate the planar components into the body frame using the current heading.
        child_frame = data.child_frame_id
        if child_frame and child_frame != self.robot_frame:
            if not self._warned_twist_frame:
                self.get_logger().warn(
                    f'odom child_frame_id "{child_frame}" != robot_frame "{self.robot_frame}"; '
                    'projecting twist.linear to body frame.')
                self._warned_twist_frame = True
            c, s = math.cos(yaw), math.sin(yaw)
            vx = twist.linear.x * c + twist.linear.y * s
            vy = -twist.linear.x * s + twist.linear.y * c
        else:
            vx = twist.linear.x
            vy = twist.linear.y
        vz = twist.linear.z
        omega = twist.angular.z
        try:
            direction = vx / abs(vx)
        except ZeroDivisionError:
            direction = 1.0
        speed = vx
        rear_x = x - (self.WHEELBASE / 2) * math.cos(yaw)
        rear_y = y - (self.WHEELBASE / 2) * math.sin(yaw)

        # Lock-free snapshot for the obstacle callback's ingestion gate. A tuple rebind is
        # atomic under CPython, so the reader can never see a torn (x, y) and the callback
        # stays free of the state mutex — the property that keeps a large feed off the
        # control thread's lock.
        self._ingest_gate_xy = (x, y)

        with self.mutex:
            self.x, self.y = x, y
            self.yaw = yaw
            self.vx, self.vy, self.vz = vx, vy, vz
            self.omega = self.yaw_rate = omega
            self.direction = direction
            self.speed = speed
            self.rear_x, self.rear_y = rear_x, rear_y

        self.update_queue(self.location_queue, [x, y])

        if not self.initial_pose_received:
            self.initial_pose_received = True
            self.get_logger().info(
                f'First odometry received (x={x:.2f}, y={y:.2f}, v={speed:.2f} m/s); '
                'solver initializes on the next control tick.')

    def acceleration_callback(self, data: AccelWithCovarianceStamped):
        self.initial_accel_received = True
        self.acceleration = data.accel.accel.linear.x

    def _drive_echo_callback(self, msg: AckermannDriveStamped):
        with self.mutex:
            self.u_prev[0, 0] = msg.drive.acceleration
            self.u_prev[1, 0] = msg.drive.steering_angle
            if not self._u_prev_from_echo:
                self.get_logger().info('u_prev warm-start: sourcing from drive echo.')
            self._u_prev_from_echo = True

    def _snapshot_state(self):
        """Return a consistent (x, y, speed, yaw, omega) snapshot under the state mutex."""
        with self.mutex:
            return self.x, self.y, self.speed, self.yaw, self.omega

    def _obstacle_callback(self, data: 'ObjectArray'):
        """Parse and cache every reported obstacle; ranking happens at the point of use.

        Deliberately does no ranking: relevance is measured against the reference
        horizon, which only exists inside the control loop, so ``_select_obstacles``
        scores these per tick. Keeping this callback free of ego state also keeps it
        free of the state mutex.
        """
        self._last_obstacle_msg_time = time.monotonic()
        obstacles = []
        # Ingestion gate. Shape->disc conversion is the per-object cost, and on a
        # map-scale feed it is paid for every object on every message: measured at
        # ~115 ms of CPU per message for ~1235 objects, which saturates the GIL and
        # starves the control thread (the reachability cutoff in _select_obstacles
        # runs per tick, far downstream of this, so it cannot help here). Objects
        # beyond the gate cannot reach the horizon, so skipping them before the
        # conversion is free. Disabled at 0.0, which keeps the parse-everything
        # behaviour every existing test and the f1tenth configs rely on.
        gate = self.obstacle_ingest_radius
        gate_xy = self._ingest_gate_xy if gate > 0.0 else None
        gate_sq = gate * gate
        for obj in data.objects:
            pos = [obj.pose.position.x, obj.pose.position.y, obj.pose.position.z]
            if gate_xy is not None:
                dx = pos[0] - gate_xy[0]
                dy = pos[1] - gate_xy[1]
                if dx * dx + dy * dy > gate_sq:
                    continue
            shape = {
                obj.shape.BOX: 'BOX',
                obj.shape.SPHERE: 'SPHERE',
                obj.shape.CYLINDER: 'CYLINDER',
            }.get(obj.shape.type, 'BOX')

            # Planar yaw straight from the quaternion. euler_from_quaternion builds a
            # 4x4 matrix per object, which is pure overhead at feed scale for one angle.
            quat = obj.pose.orientation
            yaw = math.atan2(2.0 * (quat.w * quat.z + quat.x * quat.y),
                             1.0 - 2.0 * (quat.y * quat.y + quat.z * quat.z))
            states, degenerate = obstacle_shape_discs(
                shape, obj.shape.dimensions, pos, yaw=yaw,
                decompose_boxes=self.decompose_obstacle_boxes,
                max_discs=self.obstacle_max_discs,
                min_radius=self.min_obstacle_radius)
            if not states:
                continue
            if degenerate:
                self.get_logger().warn(
                    f'Obstacle {int(obj.id)} reported zero-size geometry; applying '
                    f'min_obstacle_radius={self.min_obstacle_radius:.3f} m.',
                    throttle_duration_sec=10.0)
            for state in states:
                obstacles.append({
                    'id': int(obj.id),
                    'state': state,
                    'velocity': [obj.twist.linear.x, obj.twist.linear.y],
                })

        self.obstacles = obstacles

    def effective_ego_radius(self) -> float:
        """Ego collision radius, resolving the ``<= 0`` sentinel to the default.

        Shared by the solver adapters (which bake it into the OCP) and the keep-out
        reference projection, so the radius the constraint enforces and the radius the
        reference is swept out of can never disagree.
        """
        return trajectory_utils.resolve_ego_radius(self._gp('ego_radius'))

    def effective_ego_disc_offsets(self) -> np.ndarray:
        """Ego collision-disc offsets, resolved to at least the single reference-point disc.

        Shared, like :meth:`effective_ego_radius`, by the adapters that bake the discs
        into the OCP, the relevance ranking, the reference projection and the executed
        clearance diagnostics — one definition, so the enforced, the tracked and the
        reported geometry agree.
        """
        return trajectory_utils.resolve_ego_disc_offsets(self._gp('ego_disc_offsets'))

    def _solver_has_obstacle_constraints(self) -> bool:
        """Whether the active backend actually constrains obstacles.

        ``update_obstacles`` is the adapter-side marker for a backend that feeds
        obstacle states into its OCP (acados, CasADi). do-mpc has no obstacle
        constraints at all, so bending its reference around an obstacle would fake
        avoidance the solver cannot enforce — reference shaping is only sound when a
        constraint backs it.
        """
        return hasattr(self._solver, 'update_obstacles')

    def _keepout_radii(self, obstacles: list) -> np.ndarray:
        """Keep-out radius per obstacle: ``ego_radius + obstacle_radius + safe_distance``.

        The single definition shared by the relevance ranking, the reference projection
        and the OCP constraint, so the three cannot disagree on the geometry.
        """
        radii = np.array([o['state'][2] for o in obstacles], dtype=float)
        return self.effective_ego_radius() + radii + float(self._gp('safe_distance'))

    def _obstacles_are_active(self) -> bool:
        """Whether obstacle handling should run at all this tick."""
        return (self._num_obstacles > 0 and self._solver is not None
                and self._solver_has_obstacle_constraints())

    def _select_obstacles(self, xref: np.ndarray, ego_pose) -> list:
        """Rank detections by relevance to this solve; return at most ``num_obstacles``.

        Relevance is measured against the point set ``{ego} + xref[0..N]`` rather than
        against the vehicle alone, because that is the set the solve can actually act
        on: the OCP constrains stages 0..N and the keep-out projection bends those same
        reference points, so an obstacle far from all of them cannot influence the
        result. Ranking by distance-to-ego instead lets an obstacle behind the vehicle
        evict the one ahead — at ``num_obstacles: 1`` it takes the only slot. The window
        spans ``v * prediction_time``, so it scales with speed for free, and "behind"
        needs no heading test: the horizon only runs forward.

        Ego joins the point set because ``xref[:, 0]`` need not be where the vehicle is:
        it sits on the path (at the vehicle's projection, or ``distance_tolerance`` ahead
        under ``reference_start: anchor``), and during an avoidance swerve the car is
        off-reference by construction, so an obstacle on top of it must not rank as
        irrelevant.

        Obstacles whose keep-out actually bites somewhere on the window sort first, by
        the earliest stage at which it bites; the rest follow by distance to the window.
        Ordering intruders by *when* rather than by how deeply matters when two obstacles
        both sit on the reference: the reference runs through both, so a plain minimum
        distance scores both ~0 and breaks the tie arbitrarily — which can pick the
        farther one and reinstate the very bug this ranking removes.

        Non-intruders only take a slot when they could plausibly *become* relevant within
        this solve: the vehicle can leave the reference by at most ``max_avoidance_offset``
        and the obstacle can travel ``|v| * prediction_time``, so anything clear of the
        window by more than that sum cannot be reached and is dropped. Filling the
        remaining slots with the merely-nearest detections is harmless on a feed of a
        handful of objects and actively destructive on a dense one: on a 1235-object CARLA
        feed every slot was taken by roadside furniture the route clears comfortably, and
        :meth:`_merge_overlapping_keepouts` then fused those bystanders into a single
        multi-metre projection circle that swallowed the lane. The cutoff needs a bound on
        the swerve to prove irrelevance, so an unbounded detour (``max_avoidance_offset``
        of 0.0) keeps the fill-all behaviour.
        """
        # Bind the cached list ONCE. ``_obstacle_callback`` runs on another executor
        # thread and rebinds ``self.obstacles`` to a fresh list; re-reading the
        # attribute below would let the length change mid-ranking, so the per-obstacle
        # arrays built here would be indexed by a different obstacle count (IndexError,
        # which kills the controller and leaves the last command latched). A stale-but-
        # consistent snapshot is the intended contract — that is why the callback needs
        # no mutex. Feeds with a fixed object count never expose this; a live perception
        # feed whose count varies as actors appear and disappear does.
        obstacles = self.obstacles
        if not self._obstacles_are_active() or not obstacles:
            return []

        centres = np.array([o['state'][:2] for o in obstacles], dtype=float)
        keepout = self._keepout_radii(obstacles)
        # One entry per (stage, disc): an obstacle the body reaches must rank as an
        # intruder even when the rear-axle point itself stays clear of the keep-out.
        # Discs stay grouped by stage so a column index still maps back to its stage.
        offsets = self.effective_ego_disc_offsets()
        n_discs = offsets.size
        poses = np.column_stack([np.r_[ego_pose[0], xref[0, :]],
                                 np.r_[ego_pose[1], xref[1, :]],
                                 np.r_[ego_pose[2], xref[3, :]]])  # (N+2, 3)
        points = trajectory_utils.ego_disc_centres(
            poses[:, 0], poses[:, 1], poses[:, 2], offsets).reshape(-1, 2)

        dist = distance.cdist(centres, points)      # (n_detected, (N+2) * n_discs)
        intrudes = dist < keepout[:, None]
        bites = intrudes.any(axis=1)
        # argmax on a boolean row gives the first True — the earliest constraining
        # stage. Ego is column 0, so an obstacle already on the vehicle sorts first.
        first_stage = intrudes.argmax(axis=1) // n_discs
        closest = dist.min(axis=1)

        keys = [(0, int(first_stage[i]), 0.0) if bites[i] else (1, 0, float(closest[i]))
                for i in range(len(obstacles))]
        order = sorted(range(len(obstacles)), key=keys.__getitem__)
        reachable = self._reachable_within_solve(obstacles, closest, keepout)
        return [obstacles[i] for i in order[:self._num_obstacles]
                if bites[i] or reachable[i]]

    def _reachable_within_solve(self, obstacles: list, closest: np.ndarray,
                                keepout: np.ndarray) -> np.ndarray:
        """Whether each non-intruding detection could still bite during this solve.

        The reach is what the vehicle and the obstacle can close between them: the
        vehicle may leave the reference by at most ``max_avoidance_offset``, and the
        obstacle covers ``|v| * prediction_time`` — so a static bystander clear of the
        window by more than the detour bound is unreachable, while a fast crossing actor
        keeps its slot out to its own travel distance. An unbounded detour bound leaves
        no bound to argue from, so everything stays reachable (legacy behaviour).
        """
        if self.max_avoidance_offset <= 0.0:
            return np.ones(len(obstacles), dtype=bool)
        speed = np.array([float(np.hypot(*o.get('velocity', (0.0, 0.0))))
                          for o in obstacles])
        reach = self.max_avoidance_offset + speed * float(self.prediction_time)
        return (closest - keepout) <= reach

    def _warn_if_obstacle_feed_silent(self) -> None:
        """Warn (throttled) when obstacle avoidance is configured but nothing arrives.

        A silent feed is invisible in the control output: with no detections the run
        tracks cleanly, every clearance column logs as ``nan``, and an obstacle test
        that never saw an obstacle reads as a pass. Covers both "never arrived" (wrong
        topic, publisher not started) and "went quiet mid-run" (publisher died).
        """
        if not self._obstacles_are_active():
            return
        if self._last_obstacle_msg_time is None:
            self.get_logger().warn(
                f'num_obstacles={self._num_obstacles} but no obstacle message has '
                f'arrived on {self._obstacle_topic_name}; the vehicle is running with '
                'no keep-out. Check that the obstacle publisher is up and on this '
                'topic.', throttle_duration_sec=5.0)
            return
        silent_for = time.monotonic() - self._last_obstacle_msg_time
        if silent_for > _SILENT_OBSTACLE_FEED_S:
            self.get_logger().warn(
                f'No obstacle message on {self._obstacle_topic_name} for '
                f'{silent_for:.1f} s; still enforcing the last reported obstacles.',
                throttle_duration_sec=5.0)

    def _pack_obstacle_states(self, selected: list) -> None:
        """Fill the ``(3 * num_obstacles, N+1)`` obstacle block and hand it to the solver.

        Slots beyond the selected set are parked far away so their constraint row exists
        but never activates. With ``predict_obstacle_motion`` the keep-out tracks where
        each obstacle will be at stage k rather than where it was reported; a zero twist
        makes that identical to a static fill.
        """
        if not self._obstacles_are_active():
            return

        n_obs = self._num_obstacles
        n_stages = self.horizon + 1
        selected = selected[:n_obs]

        # Unused slots: far-away centre with a nominal radius, so the constraint is
        # structurally present but slack at every stage.
        packed = np.tile(np.array([1000.0, 1000.0, 1.0]), (n_obs, 1))
        velocity = np.zeros((n_obs, 2))
        if selected:
            packed[:len(selected)] = [o['state'] for o in selected]
            if self._predict_obstacle_motion:
                velocity[:len(selected)] = [o['velocity'] for o in selected]

        elapsed = np.arange(n_stages) * self.sample_time            # (n_stages,)
        states = np.empty((n_obs, self.n_obstacle_states, n_stages))
        states[:, 0, :] = packed[:, 0:1] + velocity[:, 0:1] * elapsed
        states[:, 1, :] = packed[:, 1:2] + velocity[:, 1:2] * elapsed
        states[:, 2, :] = packed[:, 2:3]                            # radius is constant
        self.obstacle_states = states.reshape(self.n_obstacle_states * n_obs, n_stages)

        self._solver.update_obstacles(self.obstacle_states)  # type: ignore[attr-defined]

    def _constraint_obstacles(self, selected: list) -> list:
        """Relieve only escape-corridor intruders for constraint packing."""
        if not self._forward_escape_active:
            return selected
        relief = max(
            float(self._gp('safe_distance')) - self._forward_escape.clearance_floor,
            0.0)
        if relief <= 0.0:
            return selected

        relief_ids = getattr(self, '_forward_escape_relief_ids', frozenset())
        adjusted = []
        for obstacle in selected:
            if obstacle.get('id') not in relief_ids:
                adjusted.append(obstacle)
                continue
            packed_obstacle = dict(obstacle)
            state = list(obstacle['state'])
            state[2] = max(0.0, float(state[2]) - relief)
            packed_obstacle['state'] = state
            adjusted.append(packed_obstacle)
        self.get_logger().info(
            f'Forward escape constraint relief: ids={sorted(relief_ids)}, '
            f'radius_reduction={relief:.3f} m',
            throttle_duration_sec=1.0)
        return adjusted

    def _merge_overlapping_keepouts(self, centres: np.ndarray,
                                    keepouts: np.ndarray,
                                    obstacle_ids=None,
                                    sides=None):
        """Group keep-outs whose mutual gap is too narrow to drive through.

        Two keep-out circles separated by less than an ego radius leave a corridor
        the vehicle cannot physically use, yet the per-obstacle reference
        projection would happily thread the reference through it — the solver then
        accelerates into a pinch no constraint set is feasible for. For the
        *projection only* (the OCP keeps the individual circles, so the real
        detour still hugs the true boundaries), such circles are replaced by one
        enclosing circle so the reference is routed around the group.

        The gap must be one the reference actually uses, and that means the pair has to
        straddle it. Proximity alone over-merges: a row of roadside furniture running
        *alongside* the route sits well inside the distance gate, yet the reference
        threads no gap between consecutive posts, and the enclosing circle about that
        chain reaches across the carriageway — an intrusion none of its members had,
        which routes the reference off the road (or, once the detour bound catches it,
        parks the vehicle in a clear lane). Nearness to both is not enough either: a
        kerb chain runs parallel to the route, so every reference point is near several
        posts at once. Pass ``sides`` (the signed side of the reference each obstacle
        lies on, from :meth:`_keepout_sides`) to merge only pairs on *opposite* sides,
        which is what "the reference passes between them" means. Sub-discs of one
        decomposed obstacle are exempt — they are one physical body and must project as
        one whatever side they fall on. Omit ``sides`` for the legacy distance-only
        grouping.

        Returns ``(proj_centres, proj_radii, groups)`` where ``groups`` lists the
        member indices of each projection circle.
        """
        n = len(centres)
        parent = list(range(n))

        def _find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        min_corridor = float(self.effective_ego_radius())
        for i in range(n):
            for j in range(i + 1, n):
                d = float(np.hypot(*(centres[i] - centres[j])))
                if d >= keepouts[i] + keepouts[j] + min_corridor:
                    continue
                same_parent = (obstacle_ids is not None
                               and obstacle_ids[i] == obstacle_ids[j])
                if (sides is not None and not same_parent
                        and sides[i] * sides[j] > 0.0):
                    continue
                parent[_find(i)] = _find(j)

        clusters = {}
        for i in range(n):
            clusters.setdefault(_find(i), []).append(i)

        proj_centres, proj_radii, groups = [], [], []
        for members in clusters.values():
            same_parent = (obstacle_ids is not None
                           and len({obstacle_ids[i] for i in members}) == 1)
            if len(members) == 1:
                i = members[0]
                proj_centres.append(centres[i])
                proj_radii.append(float(keepouts[i]))
            elif same_parent:
                # A decomposed BOX is a longitudinal chain of discs. Enclosing that
                # chain recreates (and can exceed) the oversized single-circle detour
                # decomposition is meant to remove. The OCP still constrains every
                # sub-disc; this projection-only circle shares one side decision at
                # the parent centre and uses the tight lateral sub-disc radius.
                proj_centres.append(centres[members].mean(axis=0))
                proj_radii.append(max(float(keepouts[i]) for i in members))
            else:
                # Enclosing circle about the members' mean centre (exact for two
                # equal circles, conservative otherwise — a slightly generous
                # guide arc is fine, the OCP enforces the true boundaries).
                c = centres[members].mean(axis=0)
                r = max(float(np.hypot(*(centres[i] - c)) + keepouts[i])
                        for i in members)
                proj_centres.append(c)
                proj_radii.append(r)
            groups.append(members)
        return np.array(proj_centres), np.array(proj_radii), groups

    def _keepout_sides(self, xref: np.ndarray, centres: np.ndarray) -> np.ndarray:
        """Which side of the reference each obstacle centre lies on (+1 left, -1 right).

        Measured at the reference stage nearest the centre, so a curving route is
        handled locally rather than against some average heading. A centre sitting
        essentially *on* the line returns 0.0, which callers treat as "either side" —
        it blocks the reference outright, so it can legitimately pair with a neighbour
        on either hand.
        """
        if not centres.size:
            return np.zeros(0)
        dx = centres[:, 0][:, None] - xref[0, :][None, :]
        dy = centres[:, 1][:, None] - xref[1, :][None, :]
        nearest = np.argmin(np.hypot(dx, dy), axis=1)
        rows = np.arange(centres.shape[0])
        yaw = xref[3, :][nearest]
        lateral = -np.sin(yaw) * dx[rows, nearest] + np.cos(yaw) * dy[rows, nearest]
        return np.where(np.abs(lateral) < _ON_REFERENCE_TOLERANCE_M,
                        0.0, np.sign(lateral))

    def _engaged_keepout_radii(self, xref: np.ndarray, selected: list,
                               ego_position) -> np.ndarray:
        """Projection-only keep-out radii with optional distance engagement ramp."""
        full = self._keepout_radii(selected)
        engagement = self.keepout_engagement_distance
        if engagement <= 0.0:
            return full
        centres = np.array([o['state'][:2] for o in selected], dtype=float)
        distance_to_vehicle = np.linalg.norm(
            centres - np.asarray(ego_position, dtype=float), axis=1)
        target_speed = float(np.max(np.abs(xref[2, :]))) if xref.shape[1] else 0.0
        horizon_arc = self.sample_time * self.horizon * target_speed
        d_full = np.maximum(full, horizon_arc)
        ramp = np.zeros_like(full)
        for i, (distance_to_obstacle, full_distance) in enumerate(
                zip(distance_to_vehicle, d_full)):
            if distance_to_obstacle <= full_distance:
                ramp[i] = 1.0
            elif distance_to_obstacle >= engagement:
                ramp[i] = 0.0
            elif engagement > full_distance:
                ramp[i] = ((engagement - distance_to_obstacle)
                           / (engagement - full_distance))
        return full * np.clip(ramp, 0.0, 1.0)

    def _projection_group_offsets(self, xref: np.ndarray, centres: np.ndarray,
                                  radii: np.ndarray, groups: list,
                                  selected: list) -> dict:
        """Required lateral displacement for each merged projection group."""
        required = {}
        offsets = self.effective_ego_disc_offsets()
        for centre, radius, group in zip(centres, radii, groups):
            key = frozenset(selected[i]['id'] for i in group)
            hint_key = min(key)
            candidate, _, _ = trajectory_utils.project_reference_out_of_keepouts(
                xref.copy(), np.asarray([centre]), np.asarray([radius]),
                side_hints=[self._keepout_side_hints.get(hint_key, 0)],
                disc_offsets=offsets)
            displacement = np.hypot(
                candidate[0, :] - xref[0, :], candidate[1, :] - xref[1, :])
            required[key] = max(required.get(key, 0.0), float(displacement.max()))
        return required

    def _first_keepout_intrusion(self, xref: np.ndarray, selected: list) -> int:
        """First raw-reference stage that intrudes any selected full keep-out."""
        inside = np.zeros(xref.shape[1], dtype=bool)
        offsets = self.effective_ego_disc_offsets()
        for obs, keepout in zip(selected, self._keepout_radii(selected)):
            centre = np.asarray(obs['state'][:2], dtype=float)
            dx = xref[0, :] - centre[0]
            dy = xref[1, :] - centre[1]
            radial = np.arctan2(dy, dx)
            stand_off = trajectory_utils.rear_axle_keepout_radius(
                float(keepout) + 0.05, offsets, xref[3, :] - radial)
            inside |= np.hypot(dx, dy) < stand_off
        hits = np.flatnonzero(inside)
        return int(hits[0]) if hits.size else xref.shape[1] - 1

    def _stop_before_keepout_reference(self, xref: np.ndarray,
                                       selected: list) -> np.ndarray:
        """Keep raw geometry and impose a deceleration-feasible speed reference."""
        stopped = xref.copy()
        first = self._first_keepout_intrusion(xref, selected)
        segment_lengths = np.hypot(np.diff(xref[0, :]), np.diff(xref[1, :]))
        distance_to_entry = np.zeros(first + 1)
        if first > 0:
            distance_to_entry[:-1] = np.cumsum(segment_lengths[:first][::-1])[::-1]
        available = np.maximum(
            distance_to_entry - float(self._gp('safe_distance')), 0.0)
        speed = np.maximum(stopped[2, :], 0.0)
        speed[:first + 1] = np.minimum(
            speed[:first + 1],
            np.sqrt(2.0 * max(abs(float(self.MAX_DECEL)), 1e-6) * available))
        speed[first:] = 0.0
        for stage in range(1, speed.size):
            speed[stage] = min(speed[stage], speed[stage - 1])
        stopped[2, :] = speed
        return stopped

    def _projection_candidate(self, xref: np.ndarray, selected: list,
                              ego_pose) -> tuple[np.ndarray, dict]:
        """Return the ordinary projected reference and required group offsets."""
        centres = np.array([o['state'][:2] for o in selected], dtype=float)
        projection_radii = self._engaged_keepout_radii(
            xref, selected, ego_pose[:2])
        offsets = self.effective_ego_disc_offsets()
        proj_centres, proj_radii, groups = self._merge_overlapping_keepouts(
            centres, projection_radii,
            obstacle_ids=[o['id'] for o in selected],
            sides=self._keepout_sides(xref, centres))
        if len(groups) < len(selected):
            self.get_logger().info(
                f'{len(selected)} obstacle keep-outs merged into {len(groups)} '
                'projection circle(s): the corridor between them is narrower than '
                'the vehicle, so the reference is routed around the group.',
                throttle_duration_sec=5.0)
        hint_keys = [min(selected[i]['id'] for i in group) for group in groups]
        hints = [self._keepout_side_hints.get(key, 0) for key in hint_keys]
        projected, _, hints = trajectory_utils.project_reference_out_of_keepouts(
            xref.copy(), proj_centres, proj_radii,
            side_hints=hints, disc_offsets=offsets)
        self._keepout_side_hints = {
            selected[i]['id']: hint
            for group, hint in zip(groups, hints) for i in group}
        required = self._projection_group_offsets(
            xref, proj_centres, proj_radii, groups, selected)
        return projected, required

    def _project_reference_out_of_keepouts(self, xref: np.ndarray,
                                           selected: list,
                                           ego_pose=None) -> np.ndarray:
        """Sweep reference points that fall inside an obstacle keep-out onto its boundary.

        A reference threading a keep-out hands the tracking cost a target the
        constraints forbid; the closest feasible answer is then to park at the bubble
        edge, where at v=0 steering has no yaw authority and the optimizer cannot see
        the detour. Projecting turns that target into a go-around arc.

        Backend-agnostic and applied once per tick here rather than inside a single
        adapter, so every backend with obstacle constraints benefits and the keep-out
        geometry is defined in exactly one place. Takes the same selected set the OCP
        was given, so the reference is only bent around obstacles a constraint backs.
        Returns the caller's array untouched when there is nothing to do; otherwise
        returns a projected copy, leaving ``self.xref`` (and so the reference debug
        topic) as the raw reference.
        """
        self._avoidance_stop_active = False
        self._avoidance_required_offset = float('nan')
        self._avoidance_required_offsets = {}
        if not selected:
            self._avoidance_stop_latch.clear()
            return xref

        if ego_pose is None:
            ego_pose = (self.x, self.y, self.yaw)
        projected, required = self._projection_candidate(xref, selected, ego_pose)
        self._avoidance_required_offsets = required
        bound = self.max_avoidance_offset
        if bound <= 0.0:
            self._avoidance_stop_latch.clear()
            return projected

        # Worst group's required detour, logged so the stop-vs-swerve decision is
        # auditable from the CSV: `avoidance_stop` alone says the bound was crossed
        # but not by how much, and "needs 2.1 m of 2.0" and "needs 9 m of 2.0" call
        # for opposite fixes (raise the bound vs. the corridor is genuinely blocked).
        if required:
            self._avoidance_required_offset = float(max(required.values()))
        active = self._avoidance_stop_latch.update(required, bound)
        if not active:
            return projected
        self._avoidance_stop_active = True
        return self._stop_before_keepout_reference(xref, selected)

    def _signed_route_offset(self, position) -> float:
        """Signed perpendicular offset from the nearby nominal route (+ left)."""
        point = np.asarray(position, dtype=float)
        lo = max(0, int(self.current_idx) - 15)
        hi = min(len(self.path) - 1, int(self.current_idx) + 25)
        if hi <= lo:
            return float('nan')
        starts = np.asarray(self.path[lo:hi, :2], dtype=float)
        ends = np.asarray(self.path[lo + 1:hi + 1, :2], dtype=float)
        segments = ends - starts
        length_sq = np.sum(segments * segments, axis=1)
        valid = length_sq > 1e-12
        if not valid.any():
            return float('nan')
        starts, segments, length_sq = starts[valid], segments[valid], length_sq[valid]
        fraction = np.clip(np.sum((point - starts) * segments, axis=1) / length_sq,
                           0.0, 1.0)
        projection = starts + fraction[:, None] * segments
        nearest = int(np.argmin(np.linalg.norm(point - projection, axis=1)))
        tangent = segments[nearest] / math.sqrt(length_sq[nearest])
        error = point - projection[nearest]
        return float(-tangent[1] * error[0] + tangent[0] * error[1])

    def _forward_escape_group_obstacles(self, obstacles: list) -> list:
        group = self._intersecting_required_group(
            self._forward_escape.anchor_group,
            getattr(self, '_avoidance_required_offsets', {}))
        return [obstacle for obstacle in obstacles if obstacle.get('id') in group]

    def _forward_escape_intrusion_ids(self, xref: np.ndarray,
                                      obstacles: list) -> frozenset:
        """Obstacles whose full slacked keep-out the escape corridor enters."""
        if not obstacles:
            return frozenset()
        offsets = self.effective_ego_disc_offsets()
        intruders = set()
        for obstacle, keepout in zip(obstacles, self._keepout_radii(obstacles)):
            centre = np.asarray(obstacle['state'][:2], dtype=float)
            dx = xref[0, :] - centre[0]
            dy = xref[1, :] - centre[1]
            radial = np.arctan2(dy, dx)
            stand_off = trajectory_utils.rear_axle_keepout_radius(
                float(keepout), offsets, xref[3, :] - radial)
            if np.any(np.hypot(dx, dy) < stand_off):
                intruders.add(obstacle.get('id'))
        return frozenset(intruders)

    def _forward_escape_astern_obstacles(self, obstacles: list) -> list:
        """Stable anchor group plus corridor intruders tracked for escape exit."""
        tracked = set(self._forward_escape.anchor_group)
        tracked.update(getattr(self, '_forward_escape_relief_ids', frozenset()))
        return [obstacle for obstacle in obstacles if obstacle.get('id') in tracked]

    @staticmethod
    def _required_offset_for_group(group, required: dict) -> float:
        """Return the largest current offset for a group sharing any member."""
        return max(
            (float(value) for current, value in required.items()
             if current & group),
            default=0.0)

    @staticmethod
    def _intersecting_required_group(group, required: dict) -> frozenset:
        """Resolve a stable group anchor to its strongest current merge cluster."""
        matches = [
            (frozenset(current), float(value))
            for current, value in required.items() if current & group
        ]
        if not matches:
            return frozenset(group)
        current, _ = max(
            matches,
            key=lambda item: (
                item[1],
                len(item[0] & group),
                -len(item[0]),
                tuple(sorted(item[0])),
            ))
        return current

    def _forward_escape_group_astern(self, pose, group_obstacles: list) -> bool:
        """Whether the resolved escape group is behind the ego footprint."""
        if not group_obstacles:
            return False
        x, y, yaw = map(float, pose)
        tangent = np.array([math.cos(yaw), math.sin(yaw)])
        rear_extent = (float(np.min(self.effective_ego_disc_offsets()))
                       - self.effective_ego_radius())
        for obstacle in group_obstacles:
            relative = np.asarray(obstacle['state'][:2], dtype=float) - [x, y]
            along = float(relative @ tangent)
            if along + float(obstacle['state'][2]) >= rear_extent:
                return False
        return True

    def _forward_escape_taper_start(self, xref: np.ndarray,
                                    group_obstacles: list) -> Optional[int]:
        for stage in range(xref.shape[1]):
            pose = (xref[0, stage], xref[1, stage], xref[3, stage])
            if self._forward_escape_group_astern(pose, group_obstacles):
                return stage
        return None

    def _forward_escape_clearance(self, xref: np.ndarray, obstacles: list) -> float:
        """Minimum physical body clearance along a candidate against the full cache."""
        if not obstacles:
            return float('nan')
        offsets = self.effective_ego_disc_offsets()
        ego_radius = self.effective_ego_radius()
        ego_discs = trajectory_utils.ego_disc_centres(
            xref[0, :], xref[1, :], xref[3, :], offsets)
        segment = np.hypot(np.diff(xref[0, :]), np.diff(xref[1, :]))
        arc = np.r_[0.0, np.cumsum(segment)]
        cruise_speed = max(float(getattr(self, 'forward_escape_speed', 1.0)), 0.1)
        acceleration = max(float(getattr(self, 'MAX_ACCEL', 1.0)), 1e-6)
        acceleration_time = cruise_speed / acceleration
        acceleration_distance = 0.5 * acceleration * acceleration_time**2
        elapsed = np.where(
            arc <= acceleration_distance,
            np.sqrt(2.0 * arc / acceleration),
            acceleration_time + (arc - acceleration_distance) / cruise_speed,
        )
        minimum = float('inf')
        for obstacle in obstacles:
            centre = np.asarray(obstacle['state'][:2], dtype=float)
            velocity = np.asarray(obstacle.get('velocity', [0.0, 0.0]), dtype=float)
            centres = centre[None, :] + elapsed[:, None] * velocity[None, :]
            distance_to_discs = np.linalg.norm(
                ego_discs - centres[:, None, :], axis=2)
            clearance = (float(np.min(distance_to_discs)) - ego_radius
                         - float(obstacle['state'][2]))
            minimum = min(minimum, clearance)
        return minimum

    def _forward_escape_precheck_candidate(self, ego_pose, group_obstacles: list,
                                           signed_offset: float) -> Optional[np.ndarray]:
        """Sample 10 m of the nominal route for the all-obstacle corridor check."""
        lo = max(0, int(self.current_idx) - 15)
        hi = min(len(self.path) - 1, int(self.current_idx) + 200)
        starts = np.asarray(self.path[lo:hi, :2], dtype=float)
        ends = np.asarray(self.path[lo + 1:hi + 1, :2], dtype=float)
        if not len(starts):
            return None
        segments = ends - starts
        length_sq = np.sum(segments * segments, axis=1)
        valid = length_sq > 1e-12
        if not valid.any():
            return None
        point = np.asarray(ego_pose[:2], dtype=float)
        fractions = np.zeros(len(starts))
        fractions[valid] = np.clip(
            np.sum((point - starts[valid]) * segments[valid], axis=1)
            / length_sq[valid], 0.0, 1.0)
        projections = starts + fractions[:, None] * segments
        distance_to_ego = np.linalg.norm(projections - point, axis=1)
        distance_to_ego[~valid] = np.inf
        nearest = int(np.argmin(distance_to_ego))
        polyline = np.vstack([projections[nearest], ends[nearest:]])
        leg = np.hypot(np.diff(polyline[:, 0]), np.diff(polyline[:, 1]))
        cumulative = np.r_[0.0, np.cumsum(leg)]
        if cumulative[-1] < 8.0:
            return None
        span = min(10.0, float(cumulative[-1]))
        samples = np.linspace(0.0, span, max(33, int(math.ceil(span / 0.25)) + 1))
        x = np.interp(samples, cumulative, polyline[:, 0])
        y = np.interp(samples, cumulative, polyline[:, 1])
        yaw = np.empty_like(x)
        yaw[:-1] = np.arctan2(np.diff(y), np.diff(x))
        yaw[-1] = yaw[-2]
        raw = np.vstack([x, y, np.zeros_like(x), yaw])
        return self._forward_escape_candidate(raw, group_obstacles, signed_offset)

    def _forward_escape_candidate(self, xref: np.ndarray,
                                  group_obstacles: list,
                                  signed_offset: float) -> np.ndarray:
        taper_start = self._forward_escape_taper_start(xref, group_obstacles)
        return ForwardEscapeRecovery.displaced_reference(
            xref, signed_offset, taper_start, self.forward_escape_speed,
            self.MAX_ACCEL, self.sample_time)

    def _reference_with_forward_escape(self, xref: np.ndarray, selected: list,
                                       ego_pose, speed: float,
                                       now: float) -> np.ndarray:
        """Apply the normal projection or replace it with an active forward escape."""
        stationary = self._forward_escape.observe_stationary(now, speed)
        self._forward_escape_active = False
        self._forward_escape_relief_ids = frozenset()
        if not self.forward_escape_enabled:
            self._forward_escape.reset()
            return self._project_reference_out_of_keepouts(xref, selected, ego_pose)
        if self.forward_escape_speed <= 0.0:
            self._forward_escape.reset()
            return self._project_reference_out_of_keepouts(xref, selected, ego_pose)

        obstacle_snapshot = self.obstacles
        if self._forward_escape.active:
            if selected:
                _, required = self._projection_candidate(xref, selected, ego_pose)
            else:
                required = {}
            self._avoidance_required_offsets = required
            current_group = self._intersecting_required_group(
                self._forward_escape.anchor_group, required)
            self._forward_escape.group = current_group
            group_obstacles = self._forward_escape_group_obstacles(obstacle_snapshot)
            if self._forward_escape.group_absence_expired(now, bool(group_obstacles)):
                self._forward_escape.reset()
                return self._project_reference_out_of_keepouts(xref, selected, ego_pose)

            relevant_required = [value for group, value in required.items()
                                 if group & self._forward_escape.anchor_group]
            release_ready = (not relevant_required or
                             max(relevant_required) <
                             self._avoidance_stop_latch.release_ratio
                             * self.max_avoidance_offset)
            candidate = self._forward_escape_candidate(
                xref, group_obstacles, self._forward_escape.entry_offset)
            precheck = self._forward_escape_precheck_candidate(
                ego_pose, group_obstacles, self._forward_escape.entry_offset)
            clearance = (self._forward_escape_clearance(precheck, obstacle_snapshot)
                         if precheck is not None else float('-inf'))
            if clearance < self._forward_escape.clearance_floor:
                self._forward_escape.reset()
                return self._project_reference_out_of_keepouts(xref, selected, ego_pose)

            self._forward_escape_relief_ids = self._forward_escape_intrusion_ids(
                candidate, obstacle_snapshot)
            astern_obstacles = self._forward_escape_astern_obstacles(obstacle_snapshot)
            group_astern = self._forward_escape_group_astern(
                ego_pose, astern_obstacles)
            if group_astern and release_ready:
                self._forward_escape_relief_ids = frozenset()
                self._forward_escape.reset()
                return self._project_reference_out_of_keepouts(xref, selected, ego_pose)

            for obstacle_id in current_group:
                self._keepout_side_hints[obstacle_id] = self._forward_escape.side_hint
            self._avoidance_stop_active = True
            self._avoidance_required_offset = (
                float(max(relevant_required)) if relevant_required else float('nan'))
            self._forward_escape_active = True
            return candidate

        projected = self._project_reference_out_of_keepouts(xref, selected, ego_pose)
        stop_groups = self._avoidance_stop_latch.active_groups
        signed_offset = self._signed_route_offset(ego_pose[:2])
        if not (stationary and stop_groups and self.max_avoidance_offset > 0.0
                and np.isfinite(signed_offset)
                and abs(signed_offset) >= self._forward_escape.offset_ratio
                * self.max_avoidance_offset):
            return projected

        required = getattr(self, '_avoidance_required_offsets', {})
        latched_group = max(
            stop_groups,
            key=lambda key: self._required_offset_for_group(key, required))
        current_group = self._intersecting_required_group(latched_group, required)
        anchor_group = frozenset(latched_group & current_group)
        group_obstacles = [obstacle for obstacle in obstacle_snapshot
                           if obstacle.get('id') in current_group]
        if not group_obstacles:
            return projected
        candidate = self._forward_escape_candidate(xref, group_obstacles, signed_offset)
        precheck = self._forward_escape_precheck_candidate(
            ego_pose, group_obstacles, signed_offset)
        clearance = (self._forward_escape_clearance(precheck, obstacle_snapshot)
                     if precheck is not None else float('-inf'))
        if not self._forward_escape.entry_allowed(
                stationary, stop_groups, self.max_avoidance_offset,
                signed_offset, clearance):
            return projected

        side_hint = next((self._keepout_side_hints.get(obstacle_id, 0)
                          for obstacle_id in current_group
                          if self._keepout_side_hints.get(obstacle_id, 0)), 0)
        self._forward_escape.activate(
            current_group, signed_offset, side_hint, anchor_group=anchor_group)
        self._forward_escape_relief_ids = self._forward_escape_intrusion_ids(
            candidate, obstacle_snapshot)
        for obstacle_id in current_group:
            self._keepout_side_hints[obstacle_id] = self._forward_escape.side_hint
        self._forward_escape_active = True
        return candidate

    def _last_command_is_saturated(self, atol: float = 1e-6) -> bool:
        """Return whether the last applied command sits on any configured limit."""
        limits = (
            (self.acc_cmd, self.MAX_DECEL, self.MAX_ACCEL),
            (self.delta_cmd, self.MIN_STEER_ANGLE, self.MAX_STEER_ANGLE),
            (self.velocity_cmd, self.MIN_SPEED, self.MAX_SPEED),
        )
        return any(
            math.isclose(value, lower, rel_tol=0.0, abs_tol=atol)
            or math.isclose(value, upper, rel_tol=0.0, abs_tol=atol)
            for value, lower, upper in limits
        )

    def _failure_hold_decision(self, now: Optional[float] = None) -> tuple[bool, str]:
        """Decide whether a failed solve may re-publish the last good command.

        Count and wall-time gates are independent: a zero value disables that gate;
        when both are enabled, both must pass. An unbounded hold (both gates disabled)
        is deliberately rejected. The return reason is suitable for a throttled log.
        """
        if self.solver_failure_mode == 'zero':
            return False, 'solver_failure_mode=zero'

        count_enabled = self.solver_failure_hold_count > 0
        time_enabled = self.solver_failure_hold_time > 0.0
        if not (count_enabled or time_enabled):
            return False, 'no failure-hold gate is enabled'

        if (self.solver_failure_zero_on_saturation
                and self._last_command_is_saturated()):
            return False, 'last good command is saturated'

        if (count_enabled
                and self._consecutive_failures > self.solver_failure_hold_count):
            return False, 'failure count exceeded the hold limit'

        if time_enabled:
            if self._last_successful_command_monotonic is None:
                return False, 'no successful command has been published'
            if now is None:
                now = time.monotonic()
            age = max(0.0, now - self._last_successful_command_monotonic)
            if age > self.solver_failure_hold_time:
                return False, 'last good command exceeded the hold-time limit'

        return True, 'within configured failure-hold gates'

    def _goal_completion_ready(self, x, y, vel) -> bool:
        """Whether the run may be reported as completed.

        Arc-length projection can reach the tail while the vehicle is still moving or
        while a spatially overlapping route tail remains untraversed. Completion must
        therefore use the ordinary goal distance and stop-speed contract, not a looser
        proximity-only gate.
        """
        past_grace = self.cumulative_distance >= 3.0 * self.distance_tolerance
        # Route-progress gate: a self-near path can put the final waypoint within
        # centimetres of a mid-course corner, so a vehicle shoved off-line there
        # (e.g. by an obstacle standoff) satisfies the proximity + stop contract
        # without having driven the route. Completion additionally requires the
        # tracked index to have actually reached the tail.
        last = len(self.path) - 1
        progressed = last <= 0 or self.current_idx >= 0.9 * last
        return past_grace and progressed and self.trajectory.is_goal_reached(
            x, y, vel, self.final_goal, goal_tolerance=self._goal_radius())

    def _goal_radius(self) -> Optional[float]:
        """Completion radius, or None to reuse the trajectory's GOAL_DIS (the default)."""
        return self.goal_tolerance if self.goal_tolerance > 0.0 else None

    # ------------------------------------------------------------------
    # Main control loop
    # ------------------------------------------------------------------

    def _control_tick(self):
        """Run one control tick with the route (path and speeds) held fixed."""
        with self._route_lock:
            self._control_timer_callback()

    def _control_timer_callback(self):
        """MPC control loop — called at control_rate Hz.
        Non-MPC subclasses (e.g. Pure Pursuit) should override this entirely."""

        tick_started = time.monotonic()
        tick_cpu_started = time.thread_time()
        tick_interval_ms = float('nan')
        if self._last_control_tick_monotonic is not None:
            tick_interval_ms = (
                tick_started - self._last_control_tick_monotonic) * 1e3
        self._last_control_tick_monotonic = tick_started

        # Cadence in the time base the *dynamics* evolve in. Under use_sim_time the
        # ROS clock follows the simulator, so this stays ≈ sample_time even when the
        # wall interval above is stretched by the sim's real-time factor. The wall
        # value remains the CSV/cadence-diagnostic column; only the safety envelope's
        # reaction window uses this one, because reserving stopping distance against
        # a clock the vehicle does not move in over-brakes by exactly 1/RTF.
        control_interval_ms = tick_interval_ms
        try:
            tick_ros = self.get_clock().now()
            if self._last_control_tick_ros is not None:
                delta_ms = (tick_ros - self._last_control_tick_ros).nanoseconds * 1e-6
                # A paused or backward sim clock yields <= 0; fall back to nominal
                # rather than to a wall interval that means something else here.
                control_interval_ms = (delta_ms if delta_ms > 0.0
                                       else self.sample_time * 1e3)
            self._last_control_tick_ros = tick_ros
        except (AttributeError, TypeError, ValueError):
            pass

        # 1. Stale-odometry guard
        if not self._odom_is_fresh():
            if self.initial_pose_received:
                self.get_logger().warn(
                    'Stale odometry, skipping solve', throttle_duration_sec=1.0)
                self._publish_zero_command()
            return

        # 2. Solver initialization — once, after first odom received
        if not self.mpc_initialized and self.initial_pose_received and self._solver is not None:
            _x, _y, _vel, _psi, _ = self._snapshot_state()
            x0 = np.array([_x, _y, _vel, _psi])
            self._solver.initialize(x0)
            self.mpc_initialized = True
            self.get_logger().info('MPC solver initialized.')

        # 3. Lazy trajectory initialization
        # Speed topic is optional: if desired_speed is set directly (e.g. Nav2 mode),
        # proceed without waiting for the speed subscription.
        if self._hold_for_speeds():
            self._publish_zero_command()
            return
        _speeds_ready = self.desired_speed_received or abs(self.desired_speed) > 0.0
        if self.path_received and _speeds_ready and not self.trajectory_initialized:
            self._init_trajectory()

        if not (self.mpc_initialized and self.trajectory_initialized):
            return

        # 4. Final-goal latch: once the run is complete (and not looping), hold zero.
        if self.final_goal_reached:
            self._progress_watchdog.reset()
            self._publish_zero_command()
            return

        # 5. Snapshot state (avoid race with odom callback)
        x, y, vel, psi, omega = self._snapshot_state()

        # 6. Update trajectory state
        self._update_trajectory_state(x, y, vel, psi, omega)

        # 7. Reference trajectory
        target_speed = self._get_target_speed()
        # Projection-start reference inputs (ignored under reference_start 'anchor').
        # The cap is the speed limit, and the desired speed when one is set; the
        # route profile shapes each stage below it. The reference stops just past the
        # terminator only on the run's last lap.
        speed_cap = float(self.MAX_SPEED)
        if abs(self.desired_speed) > 0.0:
            speed_cap = min(speed_cap, abs(float(self.desired_speed)))
        self.trajectory.reference_decel = abs(float(self.MAX_DECEL))
        self.trajectory.stop_at_end = (
            self.loop == 0 or (self.loop > 0 and self._loop_count + 1 >= self.loop))
        x0_predicted = None
        if self.delay_compensation_enabled and self.estimated_delay > 0.0:
            # Predicted before the reference is built, so the reference can start
            # where the solver's delayed initial state will be.
            with self.mutex:
                u_prev_now = self.u_prev.copy()
            x0_predicted = trajectory_utils.predict_state_rk4(
                np.array([x, y, vel, psi]), u_prev_now.flatten(),
                self.estimated_delay, self.WHEELBASE)
        self.current_idx, ref_traj, _, _, _ = self.trajectory.calc_ref_trajectory(
            state=None, trajectory=None, current_index=None,
            dt=self.sample_time, prediction_horizon=self.horizon,
            lookahead_time=1.0, lookahead=30.0,
            num_points_to_interpolate=self.horizon, target_speed=target_speed,
            compute_auxiliary_waypoints=False, speed_cap=speed_cap,
            predicted_position=None if x0_predicted is None else x0_predicted[:2],
            prediction_reach=abs(vel) * self.estimated_delay)
        if (self.reference_start == 'projection' and ref_traj is not None
                and self.trajectory.reference_start_effective == 'anchor'
                and not self._warned_reference_fallback):
            self._warned_reference_fallback = True
            self.get_logger().warn(
                "reference_start is 'projection' but this run uses the anchor start: "
                'it needs arclength_index_advance, use_speed_profile and a speed '
                'target (route speeds or desired_speed).')

        # Terminator (single path): the lap is finished if calc_ref_trajectory found no
        # waypoints ahead (ref_traj is None — the usual case on dense/closed paths,
        # where the stopped-at-goal test never fires) OR the vehicle has come to rest at
        # the final goal (open paths). The grace distance gates the stopped-at-goal test
        # so it cannot fire at the start, where start ≈ goal on a closed loop;
        # cumulative_distance resets to 0 on every lap, so it doubles as a re-anchor
        # cooldown after a reset.
        # A 'lost' projection also yields ref_traj is None, but means the opposite of
        # end-of-path: the vehicle is nowhere near the path (localization jump, large
        # disturbance) rather than done with it. Hold zero and keep trying to
        # re-acquire — latching the final goal here would report the run complete and
        # park. Only the arc-length path can tell them apart (status is None on the
        # legacy gate, which preserves its treat-empty-as-end-of-path behaviour).
        if self.trajectory.projection_status == 'lost':
            self.get_logger().warn(
                'Vehicle is farther than the search radius from every nearby waypoint '
                '(lost the path?); holding zero command until it re-acquires.',
                throttle_duration_sec=2.0)
            self._publish_zero_command()
            return

        end_of_path = ref_traj is None
        at_goal = self._goal_completion_ready(x, y, vel)
        if end_of_path and not at_goal:
            # Reaching the projection tail is necessary but not sufficient. Require
            # the same near-goal + stopped contract as is_goal_reached; otherwise an
            # overlapping/reverse tail can be skipped merely because its endpoint is
            # spatially close. Hold zero until the contract becomes true.
            dist_to_goal = float(np.hypot(x - self.final_goal[0], y - self.final_goal[1]))
            speed_error = abs(vel - self.final_goal[2])
            radius = self._goal_radius()
            radius = self.distance_tolerance if radius is None else radius
            self.get_logger().warn(
                f'Reference reports end-of-path but the completion contract is not met '
                f'(goal distance {dist_to_goal:.2f} m vs tolerance {radius:.2f} m, '
                f'speed error {speed_error:.2f} m/s); '
                'not latching the goal — holding zero command.',
                throttle_duration_sec=2.0)
            self._publish_zero_command()
            return
        if end_of_path or at_goal:
            if self._advance_lap():
                # Another lap: return and let the KD-tree re-anchor on the next tick.
                # Solving now would hand the solver a large position error (vehicle at
                # end of path, reference at start) and risk extreme commands.
                return
            self._publish_zero_command()
            return

        # xref: (4, N+1); self.xref: (N+1, 4)
        xref = np.array([ref_traj['x_ref'], ref_traj['y_ref'],
                         ref_traj['vel_ref'], ref_traj['yaw_ref']])
        self.xref[:, :] = xref.T

        # 8. Update cumulative distance
        yaw_diff = trajectory_utils.normalize_angle(
            psi - self.xref[0, 3], minus_pi_to_pi=True, pi_is_negative=True, degrees=False)
        self._add_route_progress(vel, yaw_diff, self.xref[0, 2])

        # 9. Build state vector
        x0 = np.array([x, y, vel, psi])
        self.zk[:, 0] = x0

        # 10. Solve
        with self.mutex:
            u_prev_snapshot = self.u_prev.copy()

        if self.delay_compensation_enabled and self.estimated_delay > 0.0:
            x0_raw = x0.copy()
            x0 = x0_predicted if x0_predicted is not None else trajectory_utils.predict_state_rk4(
                x0_raw, u_prev_snapshot.flatten(), self.estimated_delay, self.WHEELBASE)
            self.get_logger().info(
                f'Delay compensation ({self.estimated_delay * 1e3:.0f} ms): x0 '
                f'{np.round(x0_raw, 4)} -> {np.round(x0, 4)}',
                throttle_duration_sec=5.0)

        # Obstacles are ranked against this tick's reference and handed to the OCP, then
        # the same selected set is swept out of the reference — one selection feeding
        # both, so the constraint and the target can never disagree about what is there.
        # Each phase is timed on two clocks. thread_time() counts only CPU actually
        # burned by this control thread, so wall >> cpu means the thread was descheduled
        # or blocked rather than computing — the distinction the wall-only numbers
        # could not make.
        reference_ms = (time.monotonic() - tick_started) * 1e3
        reference_cpu_ms = (time.thread_time() - tick_cpu_started) * 1e3
        obstacle_started = time.monotonic()
        obstacle_cpu_started = time.thread_time()
        self._warn_if_obstacle_feed_silent()
        selected = self._select_obstacles(xref, (x, y, psi))
        projected_xref = self._reference_with_forward_escape(
            xref, selected, ego_pose=(x, y, psi), speed=vel,
            now=tick_started)
        self._pack_obstacle_states(self._constraint_obstacles(selected))
        obstacle_ms = (time.monotonic() - obstacle_started) * 1e3
        obstacle_cpu_ms = (time.thread_time() - obstacle_cpu_started) * 1e3

        solve_started = time.monotonic()
        solve_cpu_started = time.thread_time()
        result: SolverResult = self._solver.solve(
            x0, projected_xref, u_prev_snapshot.flatten())
        solver_wall_ms = (time.monotonic() - solve_started) * 1e3
        solver_cpu_ms = (time.thread_time() - solve_cpu_started) * 1e3

        # 11. Track consecutive failures. A failed solve never applies its returned
        #     iterate. The configured failure policy either zeroes immediately or
        #     permits the last good command to bridge bounded count/time windows.
        #     The counter is updated before the stats log so each row carries its own
        #     tick's count (not the previous tick's), and logged before the policy can
        #     return early so the row that trips zero-command fallback is preserved.
        self._consecutive_failures = (
            0 if result.is_optimal else self._consecutive_failures + 1)

        if not result.is_optimal:
            err_suffix = f', error={result.error}' if result.error else ''
            self.get_logger().warn(
                f'Solver suboptimal (status={result.status}, '
                f'consecutive={self._consecutive_failures}{err_suffix})',
                throttle_duration_sec=1.0)

        # Decide the safety action *before* the stats row is written, so the row
        # records what was actually published, not merely what the solver proposed.
        # A last-good-command bridge is unsafe when an obstacle is actively
        # constrained: the previous command can still be driving toward it. The
        # failure that preceded the reproduced collision occurred with 92 mm of
        # physical clearance, then one held 1.5 m/s command crossed the boundary.
        # Brake on every failed obstacle solve; keep the bounded hold policy for
        # ordinary tracking failures where no selected keep-out is involved.
        safety = self._obstacle_safety_check(
            selected, (x, y, psi), vel, control_interval_ms)
        if not self.obstacle_braking_envelope:
            # Advisory mode (A/B): diagnostics still reach the CSV, but the envelope
            # never intervenes and any latched hold is dropped.
            safety['stop'] = False
            self._safety_hold = False
        else:
            # Latch: one envelope fire holds the vehicle until the keep-out margin
            # recovers past a hysteresis threshold. A per-tick stop alone alternated
            # with unchecked creep ticks (the stop zeroes speed, the next tick's
            # low measured speed produced no fire) and ratcheted into contact.
            # While latched, a proposal that does not close on the firing obstacle
            # is let through — that is the recovery path (reverse / step aside).
            if safety['stop']:
                self._safety_hold = True
            elif self._safety_hold:
                margin = safety.get('margin', float('nan'))
                if not selected or (np.isfinite(margin)
                                    and margin > self._SAFETY_HOLD_RELEASE_MARGIN):
                    self._safety_hold = False
                elif not (result.is_optimal and self._hold_admissible_command(
                        result, selected, (x, y, psi))):
                    safety['stop'] = True
        safety_reason = ''
        policy_reason = ''
        if safety['stop']:
            safety_reason = 'braking_envelope'
        elif not result.is_optimal:
            if result.requires_immediate_stop:
                safety_reason = 'unsafe_iterate'
            elif selected:
                safety_reason = 'obstacle_solve_failure'
            else:
                hold_last, policy_reason = self._failure_hold_decision()
                if not hold_last:
                    safety_reason = 'failure_policy'

        if not safety_reason:
            if result.is_optimal:
                # Unpack result (only the optimal solve updates the applied command).
                self.acc_cmd = result.accel_cmd
                self.delta_cmd = result.steering_cmd
                self.velocity_cmd = self._speed_command(
                    result.velocity_cmd, result.accel_cmd,
                    obstacle_active=bool(selected) or self._safety_hold)
                self.jerk_cmd = result.jerk_cmd
                self.delta_rate_cmd = result.steering_rate_cmd

                self.uk[0, 0] = self.acc_cmd
                self.uk[1, 0] = self.delta_cmd

                try:
                    self.mpc_predicted_states[:, :] = result.x_sequence.T  # (N+1, nx)
                    self.mpc_predicted_inputs[:, :] = result.u_sequence.T  # (N, nu)
                except ValueError:
                    pass  # shape mismatch on first call if horizon changed
            else:
                self.get_logger().warn(
                    f'Holding last good command: {policy_reason}.',
                    throttle_duration_sec=1.0)

            # 12. Saturation (applied command is final once this has run)
            if self.saturate_input:
                self._input_saturation()

        # Stop action: the braking envelope sheds speed at max_decel while keeping
        # the solver's steering (geometrically coherent mid-avoidance-arc); every
        # other intervention hard-zeroes, because there the iterate itself is not
        # trusted so its steering must not be applied either.
        brake_cmd = (self._safety_brake_command(result, vel)
                     if safety_reason == 'braking_envelope' else None)
        if brake_cmd is None:
            self._brake_speed_bound = float('inf')
        if safety_reason:
            applied = brake_cmd if brake_cmd is not None else (0.0, 0.0, 0.0)
        else:
            applied = (self.acc_cmd, self.delta_cmd, self.velocity_cmd)

        if self.progress_watchdog_enabled:
            no_progress = self._progress_watchdog.update(
                time.monotonic(), self.current_idx, (x, y), vel,
                applied_speed=applied[2], applied_accel=applied[0],
                max_accel=self.MAX_ACCEL,
                final_goal_reached=self.final_goal_reached,
                forced_stop=bool(safety_reason))
        else:
            self._progress_watchdog.reset()
            no_progress = False
        self._no_progress_active = bool(no_progress)
        if no_progress and not safety_reason:
            safety_reason = 'no_progress'
            applied = (0.0, 0.0, 0.0)
            # Re-arm rather than hold the trip. The watchdog is evaluated against
            # the command the solver *proposed*, because that is the intent to
            # move; but the command this branch goes on to publish is zero, which
            # is an intentional stop by the watchdog's own definition. Left
            # latched the trip is unrecoverable: every release gate (index
            # advance, planar displacement, measured motion) needs the vehicle to
            # move, and this zero is precisely what stops it, while the proposal
            # it keeps re-reading stays non-zero forever. Measured on hardware: a
            # single joystick deadman release past the timeout froze a run for
            # 234 s / 4686 ticks with every solve reporting optimal, and pressing
            # the deadman again could not recover it. Re-arming makes the
            # intervention duty-cycled -- one zeroed tick, then a fresh timeout
            # window in which the real command is published -- so a vehicle that
            # can move does, and one that genuinely cannot is stopped again a
            # timeout later and keeps reporting. Read the `no_progress` CSV
            # column as a pulse train: repeated pulses are a real wedge, a lone
            # pulse is a transient the vehicle drove out of.
            self._progress_watchdog.reset()
        elif no_progress:
            # An intervention already holds the vehicle at zero, so there is no
            # command left to take away -- the watchdog's value here is purely that
            # somebody is told. A wedge under a repeating intervention is otherwise
            # indistinguishable from correctly waiting out a transient obstacle, and
            # has previously gone unreported for minutes.
            self.get_logger().error(
                f'No progress for {self.progress_watchdog_timeout:.1f} s while '
                f'"{safety_reason}" holds the vehicle at index {self.current_idx} '
                f'({x:.2f}, {y:.2f}) -- the intervention is not clearing. Vehicle is '
                'stopped; operator action is required.',
                throttle_duration_sec=5.0)

        # Breakaway floor. Deliberately placed after every intervention has had its
        # say -- it raises a magnitude, so applied before them it could resurrect a
        # command a safety path had zeroed. `safety_reason` covers the braking
        # envelope, the failure policy and the no-progress watchdog alike, and the
        # solver's proposal (which the watchdog reads) is left untouched: the floor
        # changes what the actuator is asked for, not what the controller intended.
        if not safety_reason:
            self.velocity_cmd = self._apply_breakaway_floor(
                self.velocity_cmd, vel)
            applied = (applied[0], applied[1], self.velocity_cmd)
        else:
            self._breakaway_active = False
            self._breakaway_applied = 0.0
            self._breakaway_sign = 0.0

        # A safety intervention must freeze the solver warm-start input. Delay this
        # update until every applied-command decision, including the watchdog, is final.
        if not safety_reason and result.is_optimal and not self._u_prev_from_echo:
            with self.mutex:
                self.u_prev[:, 0] = result.u_prev
        self._log_solver_stats(result, selected, timing={
            'tick_interval_ms': tick_interval_ms,
            'reference_ms': reference_ms,
            'obstacle_ms': obstacle_ms,
            'solver_wall_ms': solver_wall_ms,
            'pre_log_ms': (time.monotonic() - tick_started) * 1e3,
            'reference_cpu_ms': reference_cpu_ms,
            'obstacle_cpu_ms': obstacle_cpu_ms,
            'solver_cpu_ms': solver_cpu_ms,
            'pre_log_cpu_ms': (time.thread_time() - tick_cpu_started) * 1e3,
        }, ego_pose=(x, y, psi), safety=safety, safety_reason=safety_reason,
            applied=applied)

        if safety_reason:
            action = 'Braking' if brake_cmd is not None else 'Zeroing commands'
            detail = ''
            if safety_reason == 'braking_envelope':
                detail = (f", margin={safety.get('margin', float('nan')):.3f} m"
                          f", phys={safety.get('physical_clearance', float('nan')):.3f} m"
                          f", hold={self._safety_hold}")
            self.get_logger().error(
                f'{action} ({safety_reason}'
                f'{": " + policy_reason if policy_reason else ""}{detail}).',
                throttle_duration_sec=1.0)
            if brake_cmd is not None:
                self.acc_cmd, self.delta_cmd, self.velocity_cmd = brake_cmd
                self.jerk_cmd = self.delta_rate_cmd = None
                self._publish_command()
            else:
                self._publish_zero_command()
            return

        self.solution_time = result.solve_time
        self.solution_status = result.is_optimal

        self._publish_command()
        if result.is_optimal:
            self._last_successful_command_monotonic = time.monotonic()

        if self.publish_twist_topic:
            lat_vel = 0.0
            if result.is_optimal and result.x_sequence.shape[1] > 1:
                lat_vel = float(result.x_sequence[1, 1])
            self._publish_twist(lateral_velocity=lat_vel)

        # 13. Update debug state
        self.target_point = self.xref[0, :].tolist()
        self.run_count += 1
        if self.run_count == 1:
            self.get_logger().info(
                f'First control solve complete (solve_time={result.solve_time * 1e3:.1f} ms, '
                f'optimal={result.is_optimal}); controller is live.')
        self.update_queue(self.goal_queue, self.target_point[0:2])
        self.update_queue(self.mpc_reference_states_queue, self.xref.copy())
        self.update_queue(self.mpc_predicted_states_queue, self.mpc_predicted_states.copy())

        # Cross-track error: true perpendicular distance from the rear axle to the
        # reference polyline, found by projecting onto the path segments in a small
        # index window around the tracked index. NOTE: current_idx is the look-ahead
        # target (~distance_tolerance ahead), so the distance to path[current_idx]
        # would carry a ~distance_tolerance baseline offset — projecting onto the
        # nearest segments removes that and reports the real lateral error.
        try:
            _lo = max(0, self.current_idx - 10)
            _hi = min(len(self.path) - 1, self.current_idx + 3)
            _a = self.path[_lo:_hi, 0:2]
            _b = self.path[_lo + 1:_hi + 1, 0:2]
            _ab = _b - _a
            _p = np.array([x, y])
            _t = np.clip(np.sum((_p - _a) * _ab, axis=1)
                         / np.maximum(np.sum(_ab * _ab, axis=1), 1e-12), 0.0, 1.0)
            _proj = _a + _t[:, None] * _ab
            _cte = float(np.min(np.hypot(_proj[:, 0] - x, _proj[:, 1] - y)))
        except (IndexError, AttributeError, TypeError, ValueError):
            _cte = float('nan')
        # Throttled to ~1 Hz: this runs every control tick (e.g. 20 Hz); throttling keeps
        # the log readable while still surfacing live tracking state. cte is the true
        # perpendicular cross-track error (see above), not a look-ahead proxy.
        self.get_logger().info(
            f'acc={self.acc_cmd:.3f} delta={np.degrees(self.delta_cmd):.1f}deg '
            f'vel_cmd={self.velocity_cmd:.2f} status={self.solution_status} '
            f't_solve={self.solution_time * 1e3:.1f}ms idx={self.current_idx} '
            f'cte={_cte:.3f} run={self.run_count}',
            throttle_duration_sec=1.0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _odom_is_fresh(self) -> bool:
        if self._last_odom_stamp is None:
            return False
        age = (self.get_clock().now() - self._last_odom_stamp).nanoseconds * 1e-9
        return age <= _STALE_ODOM_THRESHOLD_S

    def _apply_speed_policy(self):
        """Push the reference-speed policy parameters onto the Trajectory.

        Called once at trajectory init and again on every relevant runtime
        parameter change (hot-reload). max_reference_speed mirrors MAX_SPEED so
        the per-horizon reference is never commanded above the saturation bound.
        """
        self.trajectory.use_speed_profile = self.use_speed_profile
        self.trajectory.a_lat_max = self.max_lateral_accel
        self.trajectory.min_reference_speed = self.min_reference_speed
        self.trajectory.max_reference_speed = self.MAX_SPEED
        if (self.trajectory.reference_start != self.reference_start
                or self.trajectory.arclength_index_advance != self.arclength_index_advance):
            # The stored foot point belongs to the other mode; start it afresh.
            self.trajectory.projection_arc_length = None
        self.trajectory.reference_start = self.reference_start
        self.trajectory.arclength_index_advance = self.arclength_index_advance
        self.trajectory.projection_window = self.projection_window

    def _add_route_progress(self, vel: float, yaw_diff: float, vel_ref: float) -> None:
        """Accumulate distance travelled in the route's own direction of travel.

        Driving a reverse leg is progress too. Summing the signed speed instead lets a
        reverse leg cancel the forward one, and a route that backs out the way it came
        in then never passes the grace distance that goal completion requires.
        """
        step = trajectory_utils.calculate_current_arc_length(vel, yaw_diff, self.sample_time)
        self.cumulative_distance += -step if vel_ref < 0.0 else step

    def _reset_lap_progress(self):
        """Reset trajectory progress to the start of the path.

        Shared by the lap-restart path (looping) and the bag-replay backward time
        jump in _on_time_jump. Resets the node-side progress counters and the
        Trajectory's traversal indices; the stored trajectory data is untouched.
        """
        self.current_idx = 0
        self.cumulative_distance = 0.0
        self.trajectory.reset_progress()
        self._forward_escape.reset()
        self._forward_escape_active = False

    def _advance_lap(self) -> bool:
        """Apply the loop policy on reaching the end of the trajectory.

        `loop`: 0 = stop at the end, -1 = loop forever, N > 0 = run N laps.
        Returns True when another lap should run (caller returns and lets the
        KD-tree re-anchor next tick), False when the run is complete and
        final_goal_reached has been latched (caller publishes a zero command).
        """
        if self.loop == 0:
            self.get_logger().info('Final goal reached.')
            self.final_goal_reached = True
            return False

        self._loop_count += 1
        if self.loop == -1 or self._loop_count < self.loop:
            self.get_logger().info(
                f'Lap {self._loop_count}'
                + (f'/{self.loop}' if self.loop > 0 else '')
                + ' complete, restarting trajectory.')
            self._reset_lap_progress()
            return True

        self.get_logger().info(f'All {self._loop_count} lap(s) complete.')
        self.final_goal_reached = True
        return False

    def _init_trajectory(self):
        tc = self.trajectory.trajectory_key_to_column
        if (self.desired_speed_received and not self._speeds_paired
                and self.speeds is not None and len(self.speeds) == len(self.path)):
            self.get_logger().warn(
                'No speed profile arrived for the current path; reusing the previous '
                "path's speeds, directions included.")
        if self.speeds is None or len(self.speeds) != len(self.path):
            # No speed topic received, or the speeds are stale from a previous path of a
            # different length (e.g. a replan on the latched /trajectory/path topic whose
            # matching speed message was not re-published) — synthesize a constant-speed
            # profile from desired_speed sized to the current path so the assignment below
            # cannot raise a broadcast-shape error.
            v = max(abs(self.desired_speed), 0.1)
            # Taper the tail to zero at the final waypoint. A recorded profile ends
            # stopped, and the completion contract reads the last entry as the goal
            # speed (`final_goal[2]`), so a flat fill demands the vehicle still be
            # doing cruise speed *at* the goal — a run that correctly decelerates
            # then never latches and holds zero short of the goal forever. The ramp
            # is the same braking bound used elsewhere (v <= sqrt(2·a·s_remaining)),
            # so it is feasible rather than an abrupt terminal zero.
            remaining = np.asarray(trajectory_utils.cumulative_distance_along_path(
                self.path[:, :2]), dtype=float)
            remaining = np.maximum(remaining[-1] - remaining, 0.0)
            decel = max(abs(float(self.MAX_DECEL)), 1e-6)
            self.speeds = np.minimum(np.full(len(self.path), v),
                                     np.sqrt(2.0 * decel * remaining))
            self.get_logger().info(
                f'No matching speed profile for the current path ({len(self.path)} pts); '
                f'using constant desired_speed={v:.2f} m/s (braking to 0 at the goal) '
                'for trajectory timing.')
        relative_times, relative_dts = trajectory_utils.calc_path_relative_time(
            self.path, self.speeds, min_dt=1.0)

        interp = interpolate.interp1d(
            range(len(self.path)), relative_times, kind='slinear', fill_value='extrapolate')
        relative_times = interp(range(len(self.path)))

        interp = interpolate.interp1d(
            range(len(self.path)), relative_dts, kind='slinear', fill_value='extrapolate')
        relative_dts = interp(range(len(self.path)))

        self.trajectory.trajectory[:, tc['dt']] = relative_dts
        self.trajectory.trajectory[:, tc['total_time_elapsed']] = relative_times
        self.trajectory.trajectory[:, tc['speed']] = self.speeds
        self._apply_speed_policy()
        self.trajectory_initialized = True

        # Trajectory.is_goal_reached reads goal[2] as the target speed at the endpoint.
        # self.path only has (x, y) columns, so append the final waypoint's speed here
        # once the speeds array is available.
        if self.final_idx is not None:
            self.final_goal = np.append(
                self.path[self.final_idx, :], float(self.speeds[self.final_idx]))

        if self.loop != 0:
            start = self.path[0, :2]
            end = self.path[-1, :2]
            gap = float(np.linalg.norm(end - start))
            if gap > 2.0 * self.distance_tolerance:
                self.get_logger().warn(
                    f'loop != 0 but path is not closed: first-to-last waypoint gap is {gap:.3f} m '
                    f'(distance_tolerance={self.distance_tolerance:.3f} m). '
                    'The KD-tree will jump to an incorrect index at lap transitions.')

        # Goal tolerance vs path scale: if distance_tolerance is large relative to the
        # whole path's spatial extent (bounding-box diagonal), the vehicle starts
        # "within goal tolerance" of the entire path. calc_ref_trajectory then finds no
        # waypoints ahead, the end_of_path terminator latches final_goal_reached, and the
        # controller reports "Final goal reached." on tick 1 without ever moving. This is
        # the classic platform/waypoint scale mismatch (e.g. CARLA's 5 m tolerance on the
        # F1/10 ~3 m path).
        xy = self.path[:, :2]
        extent = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))
        if self.distance_tolerance >= extent:
            self.get_logger().warn(
                f'distance_tolerance ({self.distance_tolerance:.3f} m) is >= the path extent '
                f'({extent:.3f} m, bounding-box diagonal): the vehicle is within goal tolerance '
                'of the entire path from the start, so the controller will report "Final goal '
                'reached" on the first tick without moving. Check that the platform/waypoint '
                'scales match (e.g. do not run a CARLA-scale tolerance against an F1/10 path).')

    def _update_trajectory_state(self, x, y, vel, psi, omega):
        sc = self.trajectory.state_key_to_column
        tc = self.trajectory.trajectory_key_to_column
        self.trajectory.current_index = self.current_idx
        self.trajectory.state[0, sc['x']] = x
        self.trajectory.state[0, sc['y']] = y
        self.trajectory.state[0, sc['speed']] = vel
        self.trajectory.state[0, sc['yaw']] = psi
        self.trajectory.state[0, sc['omega']] = omega
        self.trajectory.state[0, sc['curvature']] = \
            trajectory_utils.calculate_curvature_single(
                self.trajectory.trajectory[:, [tc['x'], tc['y']]],
                goal_index=self.current_idx)
        self.trajectory.state[0, sc['cum_dist']] = self.cumulative_distance

    def _get_target_speed(self) -> Optional[float]:
        if self.desired_speed_received and self.desired_speed == 0.0 and self.speeds is not None:
            idx = min(self.current_idx, len(self.speeds) - 1)
            return float(self.speeds[idx])
        if abs(self.desired_speed) > 0.0:
            return float(self.desired_speed)
        return None

    # Tolerance for saturation warnings: suppress log noise when the solver
    # returns a value infinitesimally outside the constraint boundary due to
    # floating-point arithmetic (common when an NLP constraint is active).
    _SAT_WARN_TOL = 1e-4  # rad / (m/s²) — ~0.006°, well below any real violation. Todo: move to the top

    def _apply_breakaway_floor(self, velocity_cmd, measured_speed):
        """Raise a stalled command to a magnitude the drivetrain responds to.

        Returns the speed to publish. ``velocity_cmd`` is the command the solver
        chose *after* saturation; ``measured_speed`` is the signed wheel speed.

        The published speed is the solver's one-step state, ``v_measured + a*dt``,
        so from rest it cannot exceed ``max_accel*dt`` however large the reference
        is. On gosling1 that ceiling (0.15 m/s) sits below the measured breakaway
        floor (0.18 m/s on stands, median 0.185 on the ground), so a stopped vehicle
        commands a creep the motor ignores, stays stopped, and re-commands the same
        creep next tick. This lifts the magnitude -- never the sign, never a zero --
        while that condition holds.

        Latched rather than per-tick because release is the delicate edge: dropping
        the floor the instant the wheel turns hands the actuator a step back down to
        the creep, which stalls it again and limit-cycles. Release therefore waits
        for the vehicle to be rolling at ``breakaway_release_speed`` (default half
        the floor, which sits at the measured dropout speed -- the drivetrain's own
        hysteresis is 0.06 m/s, dropout 0.12 against breakaway 0.18), by which point
        the solver's one-step command has grown past the floor on its own and the
        handover is continuous.

        **The direction-reversal release is keyed on the commanded sign, not the
        measured one.** A stopped vehicle's measured speed dithers around zero
        (-0.005..+0.005 m/s on this odometry), so testing ``measured*command < 0``
        releases the latch on any negative noise sample and the next tick re-engages
        via ``stalled`` -- the exact fire/release pulse train the latch exists to
        prevent. Measured on the car: 21.6% of the ticks that should have held
        passed through at the un-floored creep, median unbroken hold 2 ticks
        (0.10 s), so the actuator saw 0.25/0.15/0.25/0.15 at ~10 Hz. The commanded
        sign is noise-free and is what "the solver reversed direction" actually
        means. A *measured* reversal still releases, but only once the vehicle is
        genuinely moving the other way (past the stopped deadband) rather than
        merely dithering -- that covers rolling backwards against a forward push.

        The caller must only invoke this on a tick no intervention has claimed: it
        raises a magnitude and would otherwise resurrect a command that a safety
        path deliberately zeroed.
        """
        self._breakaway_applied = 0.0
        floor = self.breakaway_speed
        if floor <= 0.0:
            self._breakaway_active = False
            self._breakaway_sign = 0.0
            return velocity_cmd

        release = self.breakaway_release_speed or 0.5 * floor
        wants_motion = abs(velocity_cmd) > 1e-3
        stalled = abs(measured_speed) < self.breakaway_engage_speed
        cmd_sign = math.copysign(1.0, velocity_cmd)

        if not wants_motion:
            # A commanded stop is a stop; never floor it back into motion.
            self._breakaway_active = False
            self._breakaway_sign = 0.0
            return velocity_cmd
        if self._breakaway_active and (
                abs(measured_speed) >= release
                or cmd_sign != self._breakaway_sign
                or (measured_speed * velocity_cmd < 0.0 and not stalled)):
            # Rolling, or the solver reversed direction while we were pushing the
            # old one -- in both cases the floor has done its job and must let go.
            # Both reversal tests are deadbanded against standstill noise: the
            # commanded sign inherently, the measured one via `not stalled`.
            self._breakaway_active = False
        elif stalled:
            self._breakaway_active = True
            self._breakaway_sign = cmd_sign

        if not self._breakaway_active:
            return velocity_cmd

        floored = math.copysign(max(abs(velocity_cmd), floor), velocity_cmd)
        # The floor is a magnitude, not a licence to leave the speed envelope.
        floored = float(np.clip(floored, self.MIN_SPEED, self.MAX_SPEED))
        if floored == velocity_cmd:
            return velocity_cmd
        self._breakaway_applied = floored
        self.get_logger().warn(
            f'Breakaway floor: publishing {floored:+.3f} m/s for a '
            f'{velocity_cmd:+.3f} m/s command (measured {measured_speed:+.3f} m/s).',
            throttle_duration_sec=2.0)
        return floored

    def _input_saturation(self):
        if self.acc_cmd < self.MAX_DECEL - self._SAT_WARN_TOL \
                or self.acc_cmd > self.MAX_ACCEL + self._SAT_WARN_TOL:
            self.get_logger().info(
                f'Accel cmd {self.acc_cmd:.3f} out of bounds, saturating.')
        self.acc_cmd = float(np.clip(self.acc_cmd, self.MAX_DECEL, self.MAX_ACCEL))

        if self.delta_cmd < self.MIN_STEER_ANGLE - self._SAT_WARN_TOL \
                or self.delta_cmd > self.MAX_STEER_ANGLE + self._SAT_WARN_TOL:
            self.get_logger().info(
                f'Steer cmd {np.degrees(self.delta_cmd):.1f}° out of bounds, saturating.')
        self.delta_cmd = float(np.clip(self.delta_cmd, self.MIN_STEER_ANGLE, self.MAX_STEER_ANGLE))

        if self.velocity_cmd < self.MIN_SPEED - self._SAT_WARN_TOL \
                or self.velocity_cmd > self.MAX_SPEED + self._SAT_WARN_TOL:
            self.get_logger().info(
                f'Vel cmd {self.velocity_cmd:.2f} out of bounds, saturating.')
        self.velocity_cmd = float(np.clip(self.velocity_cmd, self.MIN_SPEED, self.MAX_SPEED))

        if self.jerk_cmd is not None:
            self.jerk_cmd = float(np.clip(self.jerk_cmd, self.MIN_JERK, self.MAX_JERK))
        if self.delta_rate_cmd is not None:
            self.delta_rate_cmd = float(
                np.clip(self.delta_rate_cmd, -self.MAX_STEER_RATE, self.MAX_STEER_RATE))

    def _speed_command(self, state_speed, accel, obstacle_active=False):
        """Speed to publish for an optimal solve, per ``speed_command_mode``.

        ``state_speed`` is the plan's one-step speed (measured speed + a0*dt) and
        ``accel`` the planned a0. In 'integrated' mode the command is the actuator's
        setpoint (the last published speed after its rate limit) advanced by a0*dt, held within ``speed_command_max_lead`` of
        ``state_speed`` so a stalled vehicle cannot wind it up, and set to zero rather
        than crossing zero before the plan does (a stop must not become a reverse
        command while the vehicle is still rolling forward, nor the reverse).

        While an obstacle is selected or the safety hold is latched it returns
        ``state_speed``: the braking envelope and the hold's admissibility test judge
        the proposal and the measured speed, and an integrated setpoint can lead the
        vehicle by up to the lead cap, which a rate-limited actuator then needs
        ``lead / max_decel`` to cancel before any brake takes effect.
        """
        state_speed = float(state_speed)
        if self.speed_command_mode != 'integrated' or obstacle_active:
            return state_speed
        lead = self.speed_command_max_lead
        speed = self._speed_setpoint + float(accel) * self.sample_time
        speed = float(np.clip(speed, state_speed - lead, state_speed + lead))
        if np.sign(speed) != np.sign(state_speed):
            speed = 0.0
        return speed

    #: ackermann_to_vesc skips its rate limit when commands are this far apart (s).
    _ACTUATOR_LIMIT_MAX_GAP_S = 1.0

    def _track_speed_setpoint(self, speed: float):
        """Record the speed setpoint the actuator holds after this command.

        Mirrors a command rate limiter like ackermann_to_vesc's: the change from the
        previous limited setpoint is capped at ``speed_command_rate_limit * dt``, with
        ``dt`` the time since the previous command; the first command, and one after
        a gap of ``_ACTUATOR_LIMIT_MAX_GAP_S`` or more, pass unlimited.
        """
        now = self.get_clock().now().nanoseconds * 1e-9
        rate = self.speed_command_rate_limit
        if rate > 0.0 and self._last_command_time is not None:
            dt = now - self._last_command_time
            if 0.0 < dt < self._ACTUATOR_LIMIT_MAX_GAP_S:
                step = rate * dt
                speed = float(np.clip(speed, self._speed_setpoint - step,
                                      self._speed_setpoint + step))
        self._speed_setpoint = float(speed)
        self._last_command_time = now

    def _publish_command(self):
        self._track_speed_setpoint(float(self.velocity_cmd))
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.robot_frame
        msg.drive.steering_angle = self.delta_cmd
        if self.delta_rate_cmd is not None:
            msg.drive.steering_angle_velocity = self.delta_rate_cmd
        msg.drive.speed = self.velocity_cmd
        msg.drive.acceleration = self.acc_cmd
        if self.jerk_cmd is not None:
            msg.drive.jerk = self.jerk_cmd
        self.ackermann_cmd_pub.publish(msg)

        self.steer_pub.publish(Float32(data=float(self.delta_cmd)))
        self.speed_pub.publish(Float32(data=float(self.velocity_cmd)))
        self.solve_time_pub.publish(Float32(data=float(self.solution_time)))

    def _publish_twist(self, lateral_velocity: float = 0.0):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.robot_frame
        msg.twist.linear.x = self.velocity_cmd
        msg.twist.linear.y = lateral_velocity
        msg.twist.angular.z = (
            (self.velocity_cmd / self.WHEELBASE) * math.tan(self.delta_cmd)
            if self.WHEELBASE > 0 else 0.0)
        self.twist_cmd_pub.publish(msg)

    def _publish_zero_command(self):
        self.acc_cmd = self.delta_cmd = self.velocity_cmd = 0.0
        self.jerk_cmd = self.delta_rate_cmd = None
        self._publish_command()

    def publish_debug_topics(self):
        if not self.mpc_initialized or self.run_count == 0:
            return

        goal_has_subs = self.mpc_goal_pub.get_subscription_count() > 0
        path_has_subs = self.mpc_path_pub.get_subscription_count() > 0
        ref_has_subs = self.mpc_reference_path_pub.get_subscription_count() > 0

        if not (goal_has_subs or path_has_subs or ref_has_subs):
            return

        timestamp = self.get_clock().now().to_msg()

        goal = self.goal_queue.get(block=False) if not self.goal_queue.empty() else None
        mpc_predicted_states = (
            self.mpc_predicted_states_queue.get(block=False)
            if not self.mpc_predicted_states_queue.empty() else None)
        mpc_reference_states = (
            self.mpc_reference_states_queue.get(block=False)
            if not self.mpc_reference_states_queue.empty() else None)

        if goal is not None and goal_has_subs:
            pt = PointStamped()
            pt.header.stamp = timestamp
            pt.header.frame_id = self.global_frame
            pt.point.x, pt.point.y = float(goal[0]), float(goal[1])
            self.mpc_goal_pub.publish(pt)

        # todo: vectorize the loops since they are just lists and use np.tolist()
        if mpc_predicted_states is not None and path_has_subs:
            path_msg = Path()
            path_msg.header.stamp = timestamp
            path_msg.header.frame_id = self.global_frame
            for k in range(mpc_predicted_states.shape[0]):
                pose = PoseStamped()
                pose.header.stamp = timestamp
                pose.header.frame_id = self.global_frame
                pose.pose.position.x = float(mpc_predicted_states[k, 0])
                pose.pose.position.y = float(mpc_predicted_states[k, 1])
                q = tf_transformations.quaternion_from_euler(0, 0, float(mpc_predicted_states[k, 3]))
                pose.pose.orientation.x = q[0]
                pose.pose.orientation.y = q[1]
                pose.pose.orientation.z = q[2]
                pose.pose.orientation.w = q[3]
                path_msg.poses.append(pose)
            self.mpc_path_pub.publish(path_msg)

        if mpc_reference_states is not None and ref_has_subs:
            ref_msg = Path()
            ref_msg.header.stamp = timestamp
            ref_msg.header.frame_id = self.global_frame
            for k in range(mpc_reference_states.shape[0]):
                pose = PoseStamped()
                pose.header.stamp = timestamp
                pose.header.frame_id = self.global_frame
                pose.pose.position.x = float(mpc_reference_states[k, 0])
                pose.pose.position.y = float(mpc_reference_states[k, 1])
                q = tf_transformations.quaternion_from_euler(
                    0, 0, float(mpc_reference_states[k, 3]))
                pose.pose.orientation.x = q[0]
                pose.pose.orientation.y = q[1]
                pose.pose.orientation.z = q[2]
                pose.pose.orientation.w = q[3]
                ref_msg.poses.append(pose)
            self.mpc_reference_path_pub.publish(ref_msg)

    def _recompute_weights(self, overrides=None):
        """Read Q/R/Rd/Qf from current ROS parameters (or Bryson's rule) and update self.

        ``overrides`` maps parameter names to proposed values supplied by an
        in-progress set-parameters callback. Inside such a callback the parameters
        have not been committed yet, so ``get_parameter`` still returns the
        pre-change values; the overrides take precedence so a runtime weight update
        applies the just-set values immediately instead of lagging by one update.
        """
        overrides = overrides or {}

        def _val(name):
            return overrides[name] if name in overrides else self._gp(name)

        if _val('use_bryson_weights'):
            self.Q, self.R, _Rd = bryson_weights(
                max_state_errors={
                    'x':   _val('max_error_x'),
                    'y':   _val('max_error_y'),
                    'v':   _val('max_error_v'),
                    'psi': _val('max_error_psi'),
                },
                max_inputs={
                    'a':     _val('bryson_max_accel'),
                    'delta': _val('bryson_max_steer'),
                },
                max_input_rates={
                    'jerk':       abs(self._gp('max_jerk')),
                    'steer_rate': self.MAX_STEER_RATE,
                },
            )
            self.Rd = _Rd
            self.Qf = self.Q.copy()
        else:
            # At startup, when leaving Bryson mode, or when the projection settings change
            # (they affect every matrix), log all four interpretations; otherwise only
            # the weights being set.
            if not overrides or {'use_bryson_weights', 'weight_psd_projection',
                                 'weight_psd_floor'} & set(overrides):
                log_names = None
            else:
                log_names = set(overrides)
            self.Q, self.R, self.Rd, self.Qf = self._parse_weights(_val, log_names)

    def _parse_weights(self, val, log_names=None):
        """Interpret the Q/R/Rd/Qf parameters as matrices, logging how each was read.

        ``val`` maps a parameter name to its (possibly proposed) value. Raises
        ``ValueError`` for a wrong length or (without projection) an indefinite matrix;
        nothing is assigned, so the caller can reject the change and keep the old weights.
        An empty Qf means "same as Q". ``log_names`` limits the interpretation log to
        those weights (``None`` logs all four).
        """
        projection = bool(val('weight_psd_projection'))
        floor = float(val('weight_psd_floor'))
        out = {}
        for name, n in (('Q', self.NX), ('R', self.NU), ('Rd', self.NU), ('Qf', self.NX)):
            value = val(name)
            if name == 'Qf' and (value is None or len(value) == 0):
                out[name] = out['Q'].copy()
                continue
            out[name], info = weight_matrix(value, n, name, psd_projection=projection,
                                            psd_floor=floor)
            if log_names is None or name in log_names:
                log_weight_info(self.get_logger(), info)
        return out['Q'], out['R'], out['Rd'], out['Qf']

    def parameter_change_callback(self, params):
        result = SetParametersResult(successful=True)
        # Weight params are validated + accumulated across the batch, then applied
        # once after the loop (an atomic set may change several at the same time).
        _weight_names = ('Q', 'R', 'Rd', 'Qf', 'use_bryson_weights',
                         'max_error_x', 'max_error_y', 'max_error_v', 'max_error_psi',
                         'bryson_max_accel', 'bryson_max_steer',
                         'weight_psd_projection', 'weight_psd_floor')
        weight_overrides = {}
        weights_changed = False
        failure_policy_changed = False
        # Speed/accel bounds are pushed into the solver once after the loop, like the
        # weights; the snapshot restores them if the batch is rejected.
        bounds_changed = False
        prev_bounds = (self.MIN_SPEED, self.MAX_SPEED, self.MAX_DECEL, self.MAX_ACCEL)
        # Applied only once the whole batch is accepted: a rejected batch must not
        # leave the controller on a different reference start than ROS reports.
        pending_reference_start = None
        for param in params:
            success = True
            if param.name == 'robot_frame':
                self.robot_frame = param.value
            elif param.name == 'global_frame':
                self.global_frame = param.value
            elif param.name == 'distance_tolerance':
                # Also the reference anchor distance, which the Trajectory holds.
                if not (math.isfinite(param.value) and param.value > 0.0):
                    success = False
                    self.get_logger().error('distance_tolerance must be finite and > 0.')
                else:
                    self.distance_tolerance = param.value
                    self.trajectory.GOAL_DIS = param.value
            elif param.name == 'goal_tolerance':
                self.goal_tolerance = param.value
            elif param.name == 'speed_tolerance':
                if not (math.isfinite(param.value) and param.value >= 0.0):
                    success = False
                    self.get_logger().error('speed_tolerance must be finite and >= 0.')
                else:
                    self.speed_tolerance = param.value
                    self.trajectory.STOP_SPEED = param.value
            elif param.name == 'wheelbase':
                self.WHEELBASE = param.value
            elif param.name == 'max_speed':
                self.MAX_SPEED = param.value
                self._apply_speed_policy()
                bounds_changed = True
            elif param.name == 'use_speed_profile':
                self.use_speed_profile = param.value
                self._apply_speed_policy()
            elif param.name == 'max_lateral_accel':
                self.max_lateral_accel = param.value
                self._apply_speed_policy()
            elif param.name == 'min_reference_speed':
                self.min_reference_speed = param.value
                self._apply_speed_policy()
            elif param.name == 'breakaway_speed':
                # Rejections set success = False rather than returning, so the
                # batch-level restore of bounds/weights below still runs.
                if param.value < 0.0:
                    success = False
                    self.get_logger().error(
                        'breakaway_speed must be >= 0 (0 disables).')
                else:
                    self.breakaway_speed = param.value
                    self._breakaway_active = False
                    self._breakaway_sign = 0.0
            elif param.name == 'breakaway_engage_speed':
                if param.value < 0.0:
                    success = False
                    self.get_logger().error(
                        'breakaway_engage_speed must be >= 0.')
                else:
                    self.breakaway_engage_speed = param.value
            elif param.name == 'breakaway_release_speed':
                if param.value < 0.0:
                    success = False
                    self.get_logger().error(
                        'breakaway_release_speed must be >= 0 (0 derives it).')
                else:
                    self.breakaway_release_speed = param.value
            elif param.name == 'arclength_index_advance':
                self.arclength_index_advance = param.value
                self._apply_speed_policy()
            elif param.name == 'projection_window':
                self.projection_window = param.value
                self._apply_speed_policy()
            elif param.name == 'reference_start':
                if param.value in _REFERENCE_STARTS:
                    pending_reference_start = param.value
                else:
                    success = False
                    self.get_logger().error(
                        f'reference_start must be one of {_REFERENCE_STARTS}.')
            elif param.name == 'min_speed':
                # Same rule as _read_parameters: without allow_reversing the lower speed
                # bound is pinned to 0, or a live set would re-enable reverse.
                if self.allow_reversing:
                    self.MIN_SPEED = param.value
                else:
                    self.MIN_SPEED = 0.0
                    if param.value != 0.0:
                        self.get_logger().warn(
                            f'min_speed={param.value} ignored: allow_reversing is False, '
                            'so the lower speed bound stays 0.')
                bounds_changed = True
            elif param.name == 'max_accel':
                self.MAX_ACCEL = param.value
                bounds_changed = True
            elif param.name == 'max_decel':
                self.MAX_DECEL = param.value
                bounds_changed = True
            elif param.name == 'envelope_decel':
                if float(param.value) < 0.0:
                    success = False
                    self.get_logger().error(
                        'Rejected envelope_decel: expected a magnitude >= 0 '
                        '(0 = follow |max_decel|).')
                else:
                    self.ENVELOPE_DECEL = float(param.value)
            elif param.name == 'obstacle_braking_envelope':
                self.obstacle_braking_envelope = bool(param.value)
                if not self.obstacle_braking_envelope:
                    self._safety_hold = False
            elif param.name == 'progress_watchdog_enabled':
                self.progress_watchdog_enabled = bool(param.value)
                if not self.progress_watchdog_enabled:
                    self._progress_watchdog.reset()
            elif param.name == 'progress_watchdog_timeout':
                if float(param.value) < 0.0:
                    success = False
                    self.get_logger().error(
                        'Rejected progress_watchdog_timeout: expected seconds >= 0.')
                else:
                    self.progress_watchdog_timeout = float(param.value)
                    self._progress_watchdog.timeout = self.progress_watchdog_timeout
                    self._progress_watchdog.reset()
            elif param.name == 'min_obstacle_radius':
                if float(param.value) < 0.0:
                    success = False
                    self.get_logger().error(
                        'Rejected min_obstacle_radius: expected metres >= 0.')
                else:
                    self.min_obstacle_radius = float(param.value)
            elif param.name == 'obstacle_ingest_radius':
                if float(param.value) < 0.0:
                    success = False
                    self.get_logger().error(
                        'Rejected obstacle_ingest_radius: expected metres >= 0.')
                else:
                    self.obstacle_ingest_radius = float(param.value)
            elif param.name == 'max_avoidance_offset':
                if float(param.value) < 0.0:
                    success = False
                    self.get_logger().error(
                        'Rejected max_avoidance_offset: expected metres >= 0.')
                else:
                    self.max_avoidance_offset = float(param.value)
                    if self.max_avoidance_offset == 0.0:
                        self._avoidance_stop_latch.clear()
                        self._forward_escape.reset()
                        self._forward_escape_active = False
            elif param.name == 'keepout_engagement_distance':
                if float(param.value) < 0.0:
                    success = False
                    self.get_logger().error(
                        'Rejected keepout_engagement_distance: expected metres >= 0.')
                else:
                    self.keepout_engagement_distance = float(param.value)
            elif param.name == 'forward_escape_enabled':
                self.forward_escape_enabled = bool(param.value)
                if not self.forward_escape_enabled:
                    self._forward_escape.reset()
                    self._forward_escape_active = False
            elif param.name == 'forward_escape_speed':
                if float(param.value) < 0.0:
                    success = False
                    self.get_logger().error(
                        'Rejected forward_escape_speed: expected m/s >= 0.')
                else:
                    self.forward_escape_speed = float(param.value)
            elif param.name == 'desired_speed':
                self.desired_speed = param.value
            elif param.name == 'loop':
                self.loop = int(param.value)
            elif param.name == 'solver_failure_mode':
                mode = str(param.value).strip().lower()
                if mode not in ('zero', 'hold_last'):
                    success = False
                    self.get_logger().error(
                        f"Rejected solver_failure_mode='{param.value}': "
                        "expected 'zero' or 'hold_last'.")
                else:
                    self.solver_failure_mode = mode
                    failure_policy_changed = True
            elif param.name == 'solver_failure_hold_count':
                if int(param.value) < 0:
                    success = False
                    self.get_logger().error(
                        'Rejected solver_failure_hold_count: expected an integer >= 0.')
                else:
                    self.solver_failure_hold_count = int(param.value)
                    failure_policy_changed = True
            elif param.name == 'solver_failure_hold_time':
                if float(param.value) < 0.0:
                    success = False
                    self.get_logger().error(
                        'Rejected solver_failure_hold_time: expected seconds >= 0.')
                else:
                    self.solver_failure_hold_time = float(param.value)
                    failure_policy_changed = True
            elif param.name == 'solver_failure_zero_on_saturation':
                self.solver_failure_zero_on_saturation = bool(param.value)
                failure_policy_changed = True
            elif param.name in _weight_names:
                # Shape and PSD validation happens once for the whole batch below,
                # and the outcome is logged there.
                weight_overrides[param.name] = param.value
                weights_changed = True
                continue
            else:
                success = False
            if not success:
                result.successful = False
            self.get_logger().info(
                f'Param change: {param.name}={param.value} success={success}')
        # A pre-set callback that returns unsuccessful vetoes the whole atomic set,
        # so only apply the recompute when every param in the batch was accepted.
        # Nothing may escape this callback: rclpy's parameter service catches only
        # ParameterNotDeclaredException, so any other exception ends executor.spin().
        if weights_changed and result.successful:
            prev_weights = (self.Q, self.R, self.Rd, self.Qf)
            try:
                self._recompute_weights(overrides=weight_overrides)
                if self._solver is not None:
                    # A backend may still refuse weights the node accepts (do-mpc
                    # takes only a diagonal Rd); its validation runs before it assigns.
                    self._solver.set_weights(self.Q, self.R, self.Rd, self.Qf)
            except Exception as exc:  # noqa: BLE001 - see above
                self.Q, self.R, self.Rd, self.Qf = prev_weights
                result.successful = False
                result.reason = f'{type(exc).__name__}: {exc}'
                self.get_logger().error(
                    f'Rejected weight change: {result.reason} Retaining previous weights.')
        if weights_changed:
            changes = ', '.join(f'{k}={v}' for k, v in weight_overrides.items())
            self.get_logger().info(
                f'Param change: {changes} success={result.successful}')
        if bounds_changed:
            self._apply_bound_change(result, prev_bounds)
        if pending_reference_start is not None and result.successful:
            self.reference_start = pending_reference_start
            self._apply_speed_policy()
        if (failure_policy_changed and result.successful
                and self.solver_failure_mode == 'hold_last'
                and self.solver_failure_hold_count == 0
                and self.solver_failure_hold_time == 0.0):
            self.get_logger().warn(
                'Both solver failure hold gates are disabled; failures will publish zero.')
        return result

    def _apply_bound_change(self, result, prev_bounds):
        """Validate a live speed/accel bound change and push it into the solver.

        The post-solve saturation reads ``MIN_SPEED``/``MAX_SPEED``/``MAX_DECEL``/
        ``MAX_ACCEL`` directly; the solver was built with the launch values and keeps
        them until ``set_bounds`` replaces them. An inverted box would make every
        solve infeasible, so it is rejected, as is a non-finite value (a NaN passes any
        ordering test, and CasADi refuses it when the box is next written) and an
        acceleration box without a = 0 (the speed could then never be held). On any
        rejection the previous bounds are restored, since a rejected set leaves the ROS
        parameters unchanged.
        """
        bounds = (self.MIN_SPEED, self.MAX_SPEED, self.MAX_DECEL, self.MAX_ACCEL)
        if result.successful and not (
                np.all(np.isfinite(bounds))
                and self.MIN_SPEED <= self.MAX_SPEED
                and self.MAX_DECEL <= 0.0 <= self.MAX_ACCEL):
            result.successful = False
            result.reason = (
                f'Rejected bounds: need finite values, min_speed <= max_speed and '
                f'max_decel <= 0 <= max_accel (got speed [{self.MIN_SPEED}, '
                f'{self.MAX_SPEED}], accel [{self.MAX_DECEL}, {self.MAX_ACCEL}]).')
            self.get_logger().error(result.reason)
        if not result.successful:
            max_speed_before = self.MAX_SPEED
            self.MIN_SPEED, self.MAX_SPEED, self.MAX_DECEL, self.MAX_ACCEL = prev_bounds
            if self.MAX_SPEED != max_speed_before:
                self._apply_speed_policy()
            return
        if self._solver is None:
            return  # built later from the current values
        applied = self._solver.set_bounds(
            (self.MIN_SPEED, self.MAX_SPEED), (self.MAX_DECEL, self.MAX_ACCEL),
            (self.MIN_STEER_ANGLE, self.MAX_STEER_ANGLE))
        if not applied:
            self.get_logger().warn(
                'This solver cannot change its bounds at runtime: it keeps planning '
                'against the launch-time box, and only the post-solve saturation uses '
                'the new values. Restart the node to apply them to the solver.')

    @staticmethod
    def update_queue(data_queue: queue.Queue, data, overwrite_if_full: bool = True):
        """Thread-safe queue update. Drops oldest item if full before inserting."""
        if data_queue.full() and overwrite_if_full:
            try:
                data_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            data_queue.put_nowait(data)
        except queue.Full:
            pass


# ---------------------------------------------------------------------------
# Executor factory — used by every controller node's main()
# ---------------------------------------------------------------------------

_EXECUTOR_THREADS_MIN = 3  # MPC timer + subscriptions + debug timer


def _make_executor(node: BaseTrajectoryTracker) -> MultiThreadedExecutor:
    """Create a ``MultiThreadedExecutor`` sized from *node*'s ``executor_threads`` parameter.

    Reads the parameter after node construction so the value already reflects
    any overrides from the launch file, YAML config, or ``--ros-args``.

    The minimum is ``_EXECUTOR_THREADS_MIN`` (3): one thread each for the MPC
    timer (``MutuallyExclusiveCallbackGroup``), sensor subscriptions
    (``ReentrantCallbackGroup``), and debug publishing
    (``ReentrantCallbackGroup``).  Values below the minimum are clamped with a
    logged warning.  The node is added to the executor before returning.
    """
    # ROS path: base_tracker re-emits solver errors via get_logger().warn() (see the
    # suboptimal branch in _control_timer_callback), so silence the pure-Python module
    # loggers in the CasADi backends to avoid duplicate stderr tracebacks. Standalone
    # pure-Python use never runs this, so those loggers stay active there.
    logging.getLogger('trajectory_following_ros2.casadi').setLevel(logging.CRITICAL + 1)

    requested = node.get_parameter('executor_threads').value
    if requested < _EXECUTOR_THREADS_MIN:
        node.get_logger().warn(
            f'executor_threads={requested} is below the minimum of '
            f'{_EXECUTOR_THREADS_MIN}; clamping. '
            'Needs one thread each for the MPC timer, subscriptions, and debug publishing.')
        requested = _EXECUTOR_THREADS_MIN
    executor = MultiThreadedExecutor(num_threads=requested)
    executor.add_node(node)
    return executor
