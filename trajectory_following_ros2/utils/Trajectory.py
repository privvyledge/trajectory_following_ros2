"""
Steps:
    (optional) order waypoints to make sure they're increasing. This might lead to bad behaviours, especially with loops. I don't think this is necessary
    (optional: run once) Get dt between waypoints (https://gitlab.com/autowarefoundation/autoware.ai/core_planning/-/blob/a056c3908676e3bf8f39daadb1699ab946dd55ca/mpc_follower/src/mpc_utils.cpp#L288)
    (optional) Keep track of indices traversed, e.g check purepursuit waypoint > lookahead. This might disable reversing
    Get current robot position and orientation (rear axle. Convert to rear axle if not). Note this should be done by the robot, not this trajectory class
    (optional) calculate trajectory yaw from xy and compare with actual yaw (https://gitlab.com/autowarefoundation/autoware.ai/core_planning/-/blob/a056c3908676e3bf8f39daadb1699ab946dd55ca/mpc_follower/src/mpc_utils.cpp#L150)
    (optional) calculate curvature
    (optional) setup conversion to and from the frenet frame
    Get current robot velocity and optionally acceleration
    Normalize yaw error, e.g from Pi 2 pi
    Add the following flags
        * traversed threshold: a distance to a waypoint to mark it as a success
        * car radius: a radius (or other metric) used to mark waypoints as traversed. Could be merged with the above. Similar to minimum lookahead distance. Can be used to avoid selecting points behind the car
        * ignore waypoints behind: if we missed waypoints due to bad tracking, do we try to go back to them or do we ignore/skip them and keep moving forward
        * max distance (or index search radius): to prevent searching for points outside of a radius. Similar to minimum lookahead distance.
    (optional) Get robot/car direction from transformation to know waypoints direction (could convert to frenet frame first). Do later as might be unnecessary
    Get closest waypoint to the current robot position and orientation considering a search radius to limit (i.e one around the car to exclude and one defining the maximum radius to search)
        the number of waypoints searched. (might need to do some transformation first).
        Note that the closest waypoint may be behind the robot or due to delay might also be the same as the robots
        position or fall behind.
        * using L2 norm
        * using kdtree
    Calculate reference trajectory with:
        velocity (current/desired),
        acceleration,
        vehicle state/kinematics (optional)
        (horizon) points,
        sample time and
        prediction horizon
    (optional but recommended) Interpolate/resample based on time, position, velocity, acceleration. E.g using moving average or spline. Might be done before xref generation
    Reject points which are too close or duplicates. Should be done in interpolation step.
    Send to MPC

See:
    To get nearest pose: https://gitlab.com/autowarefoundation/autoware.ai/core_planning/-/blob/a056c3908676e3bf8f39daadb1699ab946dd55ca/mpc_follower/src/mpc_utils.cpp#L311
                         https://gitlab.com/autowarefoundation/autoware.ai/core_planning/-/blob/a056c3908676e3bf8f39daadb1699ab946dd55ca/mpc_follower/src/mpc_utils.cpp#L352
                         https://github.com/autowarefoundation/autoware.universe/blob/main/control/mpc_lateral_controller/src/mpc_utils.cpp

                         https://github.com/berlala/genesis_path_follower/blob/master/scripts/gps_utils/ref_gps_traj.py#L120C20-L120C20
    For path smoothing:
        * https://github.com/mlab-upenn/mpcc/blob/master/scripts/acados/Bezier.py
Todo:
    (optional) smooth/interpolate x, y, yaw
    setup curvature from x, y, yaw
    (optional) smooth yaw
    (optional) create speed profile
    add option for different integration methods
"""

from copy import deepcopy
import math

import numpy as np
from scipy import interpolate, signal, fft, ndimage, spatial

import trajectory_following_ros2.utils.filters as filters
import trajectory_following_ros2.utils.trajectory_utils as trajectory_utils


class Trajectory(object):
    """docstring for ClassName"""

    #: Minimum per-tick displacement (m) that counts as the vehicle "travelling"
    #: for the counter-branch escape in :meth:`calc_nearest_index`. At a 20 Hz
    #: control rate this is 0.04 m/s -- below it the vehicle is parked as far as
    #: the escape is concerned, and a parked vehicle must never escape (that is
    #: the standoff the anchor-ratchet guard exists to hold).
    COUNTER_BRANCH_MIN_STEP = 2e-3
    #: How much of that displacement must lie along the local tangent (cosine)
    #: before the vehicle counts as moving *along* the branch it is beside,
    #: rather than drifting across it.
    COUNTER_BRANCH_MIN_COS = 0.7
    #: Recorded-speed magnitude (m/s) below which a waypoint is a stationary sample
    #: carrying no travel direction. Matches ``waypoint_loader``'s
    #: ``reverse_speed_threshold``, which decides the same question upstream.
    REVERSE_SPEED_DEADBAND = 0.05

    def __init__(self, search_index_number=10, goal_tolerance=0.2, stop_speed=0.5 / 3.6):
        """Constructor for Trajectory"""
        self.state_keys = ['x', 'y', 'speed', 'yaw', 'omega',
                           'curvature', 'cum_dist', 'vy', 'acc']
        self.state_key_to_column = {key: i for i, key in enumerate(self.state_keys)}

        self.trajectory_keys = ['x', 'y', 'speed', 'yaw', 'omega',
                                'curvature', 'cum_dist', 'dt', 'total_time_elapsed']
        self.trajectory_key_to_column = {key: i for i, key in enumerate(self.trajectory_keys)}

        # x, y, vel, yaw, curvature, cum_dist, vy, omega, acc
        self.state = np.zeros((1, len(self.state_keys)), dtype=float)
        self.state_error = np.zeros(())  # long_error, lat, psi.

        self.previous_index = 0
        self.current_index = 0
        self.goal_index = 0
        # x, y, vel, yaw, omega, curvature, cum_dist, dt, total_time_elapsed
        self.goal = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0])

        self.trajectory = None  # n, 2. todo: remove duplicates
        self.waypoint_kdtree = None

        self.dt = 0.0

        if self.trajectory is not None:
            self.waypoint_kdtree = trajectory_utils.generate_kd_tree(self.trajectory)

        # self.N_IND_SEARCH = search_index_number  # Search index number
        self.GOAL_DIS = goal_tolerance  # goal distance (stop permitted when dist to goal < dist_stop)
        self.MAXIMUM_SEARCH_RADIUS = 25.0  # maximum search radius (m)
        self.STOP_SPEED = stop_speed  # stop speed (stop permitted when speed < speed_stop)

        # Reference speed policy (forwarded to generate_reference_trajectory_by_interpolation).
        # Defaults preserve the legacy constant-v_target behaviour; the owning node sets
        # these from its ROS parameters. See generate_reference_trajectory_by_interpolation.
        self.a_lat_max = 0.0            # lateral-accel limit (m/s²); 0 disables curvature cap
        self.use_speed_profile = False  # sample the recorded speed column over the horizon
        self.min_reference_speed = 0.0  # forward creep floor (m/s)
        self.max_reference_speed = None  # upper speed cap (m/s); None => use v_target alone

        # Reference-index advance mode (set by the owning node from its ROS param).
        # True  => along-track (arc-length) projection: the index advances with
        #          longitudinal progress even when the vehicle is held laterally off
        #          the line, so it never freezes at an obstacle-avoidance standoff.
        # False => legacy Euclidean distance-gate (find_closest_waypoints).
        # previous_index is the monotonic projection anchor for the arc-length path.
        self.arclength_index_advance = True
        # Forward arc-length span (m) of the projection window. Kept short so the
        # projection cannot leap to end-of-path points that sit physically near the
        # start on a closed loop; must be < loop length and > one tick's travel.
        self.projection_window = 5.0
        # Outcome of the last arc-length projection: 'ok' | 'end_of_path' | 'lost',
        # or None on the legacy distance-gate path (which cannot tell them apart).
        # 'end_of_path' and 'lost' both yield an empty index array but mean opposite
        # things — the owning node must branch on this, not on emptiness, or a
        # vehicle that lost the path will report the run complete. See
        # trajectory_utils.project_index_and_lookahead.
        self.projection_status = None
        # Anchor-ratchet guard state (see project_index_and_lookahead's
        # max_advance note): the per-tick advance of previous_index is gated by a
        # signed along-track progress budget — each call accrues
        # (position delta)·(local path tangent) and consumes the arc actually
        # advanced. Oscillation nets to ~0 accrual, so a vehicle thrashing or
        # parked at an obstacle standoff cannot ratchet the anchor onto a later
        # pass of a path that revisits the same physical neighbourhood (the
        # sliding window alone allows exactly that, and no window SIZE prevents
        # it — the window moves with the anchor).
        self._anchor_advance_budget = 0.0
        self._previous_projection_position = None  # None => ungated first call
        #: How many times the counter-branch escape has fired (see calc_nearest_index).
        #: Expect one per reverse cusp actually driven; anything more wants looking at.
        self.counter_branch_escapes = 0

        # Where the horizon reference starts. 'projection' starts it at the vehicle's
        # own arc length on the path; 'anchor' starts it at the look-ahead target
        # (GOAL_DIS ahead), which makes the position cost pull the vehicle above its
        # speed profile by about GOAL_DIS per horizon and is kept to reproduce earlier
        # results. The projection start is used only on the arc-length path with the
        # speed profile on and a speed target given; anything else uses the anchor
        # (see reference_start_effective).
        self.reference_start = 'projection'
        #: Start actually used by the last calc_ref_trajectory call, and its arc length.
        self.reference_start_effective = None
        self.reference_start_s = float('nan')
        #: Continuous arc length of the vehicle's foot point (arc-length path only).
        self.projection_arc_length = None
        #: Deceleration (m/s², magnitude) of the reference's braking envelope.
        self.reference_decel = 3.0
        #: Stop the reference just past the terminator. The owning node clears it on a
        #: lap that continues, so the vehicle carries its speed through the seam.
        self.stop_at_end = True

    def _is_recorded_direction_reversal(self, speeds, anchor_index, local_index):
        """Does the route's recorded travel direction flip between the two indices?

        True only when one of the two stretches is recorded driving forward and the
        other recorded driving in reverse -- i.e. a reverse cusp lies between them.
        Speeds inside the deadband are stationary samples and carry no direction, so
        they never establish a reversal.

        :param speeds: (N,) signed recorded speed aligned to the waypoints.
        :param anchor_index: the monotonic projection anchor.
        :param local_index: the waypoint the vehicle is currently beside.
        :return: bool.
        """
        thr = self.REVERSE_SPEED_DEADBAND
        lo, hi = sorted((int(anchor_index), int(local_index)))
        span = np.asarray(speeds[lo:hi + 1], dtype=float)
        return bool(np.any(span > thr) and np.any(span < -thr))

    def calc_nearest_index(self, waypoints=None, state=None, current_index=None, num_neighbours=10,
                           min_search_radius=0.0, max_search_radius=30.0, use_euclidean_distance=True, workers=1):
        waypoints_is_self = waypoints is None
        if waypoints is None:
            waypoints = self.trajectory[:, [self.trajectory_key_to_column['x'], self.trajectory_key_to_column['y']]]

        if state is None:
            state = self.state[:, [self.state_key_to_column['x'], self.state_key_to_column['y']]]

        if current_index is None:
            current_index = self.current_index

        if (min_search_radius is None) or (min_search_radius < 0.0):
            min_search_radius = self.GOAL_DIS

        if (max_search_radius is None) or (max_search_radius < 0.0):
            max_search_radius = self.MAXIMUM_SEARCH_RADIUS

        if self.waypoint_kdtree is None:
            self.waypoint_kdtree = trajectory_utils.generate_kd_tree(waypoints)

        # Signed recorded speed, available only when projecting onto this object's own
        # trajectory. It is the one thing that marks a reverse cusp -- the yaw does not
        # flip there, a reversing vehicle does not turn around -- and a bare (N, 2)
        # waypoint array carries no direction at all, so the counter-branch escape below
        # stays off in that case rather than guessing.
        speeds = None
        if waypoints_is_self and self.trajectory is not None:
            speeds = self.trajectory[:, self.trajectory_key_to_column['speed']]

        if self.arclength_index_advance:
            # Along-track projection: advance by arc length off self.previous_index
            # (the monotonic projection anchor), decoupled from lateral offset.
            # min_search_radius doubles as the reference-anchor (look-ahead) distance,
            # exactly as GOAL_DIS does on the legacy path.
            if waypoints_is_self:
                cum_dist = self.trajectory[:, self.trajectory_key_to_column['cum_dist']]
            else:
                cum_dist = trajectory_utils.cumulative_distance_along_path(waypoints[:, :2])

            # Anchor-ratchet guard: gate this tick's anchor advance by the signed
            # along-track progress budget (accrued below, consumed after the
            # projection). First call (or after reset_progress) stays ungated so
            # initial acquisition near the route start is unaffected.
            pos = np.asarray(state, dtype=float).reshape(-1)[:2]
            max_advance = np.inf
            gated = False
            if self._previous_projection_position is not None:
                # Measure progress against the tangent where the vehicle actually IS,
                # not at the anchor it is being gated away from. The two differ
                # wherever the route doubles back on itself -- above all at a reverse
                # cusp, where the outbound and return branches lie centimetres apart
                # and point opposite ways. With the tangent read at the anchor, a
                # vehicle that has crossed the cusp and is reversing away scores
                # disp.tangent NEGATIVE against the outbound branch it is no longer
                # on: the budget drains, max_advance pins to zero, and the anchor can
                # never reach the far side -- where the tangent that would have scored
                # it positive lives. A self-sustaining latch, and silent (status stays
                # 'ok', every solve optimal, no watchdog trips). Reading the tangent at
                # the ungated projection breaks the circularity: the sample point moves
                # with the vehicle even while the anchor is held.
                #
                # This relaxes only the MEASUREMENT, never the gate -- the advance is
                # still capped by the budget below, so the multi-pass ratchet guard is
                # intact. Nor does it weaken that guard's own case: the passes it
                # defends against run roughly parallel, so their tangents agree and the
                # accrual is unchanged there.
                tangent_index = trajectory_utils.nearest_index_in_window(
                    waypoints[:, :2], cum_dist, pos,
                    floor_index=self.previous_index,
                    projection_window=self.projection_window,
                    max_search_radius=max_search_radius)
                tangent = trajectory_utils.local_path_tangent(waypoints[:, :2], tangent_index)
                # A stationary stretch of the route (a parked start or tail) has no local
                # direction, so there is no such thing as along-track progress to measure
                # there and the guard has nothing to judge with. Leave the advance ungated
                # rather than gating on a budget the tick cannot inform: clamping it to
                # zero strands the anchor inside the pile, and the vehicle then drives
                # past a reference that never advances. The projection window still bounds
                # how far an ungated tick may move the anchor.
                # Counter-branch escape. Even with the accrual repaired above, a cusp
                # still strands the anchor: it sits in a local distance MINIMUM on the
                # outbound branch, and every index between it and the return branch is
                # farther from the vehicle, so nearest-in-window will not walk across.
                # Crossing has to happen in one step, and it cannot be afforded --
                # where a route doubles back, arc length accrues about twice as fast as
                # displacement, so 0.4 m of reversing has to buy ~1.05 m of arc against
                # a budget capped at 0.5. No cap that leaves the ratchet guard meaningful
                # can fund it.
                #
                # So detect the condition instead of trying to pay for it, on all three
                # of these together:
                #   - the anchor's tangent runs counter to the tangent where the vehicle
                #     actually is, so the two describe opposed stretches of route;
                #   - the vehicle is measurably moving, not parked; and
                #   - it is moving ALONG the stretch it is now beside.
                # Then the anchor is not merely lagging, it is on the wrong branch of a
                # route that doubles back, and no budget should hold it there --
                # re-project ungated (the projection window and the monotonic floor
                # still bound the result).
                #
                # and it does so on a stretch where the ROUTE ITSELF reverses.
                #
                # That last condition is what makes the escape safe, and it is not
                # optional. The out-and-back pass pair the ratchet guard exists to
                # defend is also counter-running, and half of an oscillation also looks
                # like travelling along the captured pass -- both were measured to
                # escape on the motion test alone. What no forward-driving geometry can
                # produce is a sign change in the recorded speed: a U-turn, a lap, and
                # two parallel passes all keep one travel direction throughout, so only
                # a genuine reverse cusp puts a recorded forward stretch and a recorded
                # reverse stretch on opposite sides of the anchor. The route declares
                # the cusp; the vehicle's motion says it has crossed it.
                anchor_tangent = trajectory_utils.local_path_tangent(
                    waypoints[:, :2], self.previous_index)
                if (tangent is not None and anchor_tangent is not None
                        and speeds is not None
                        and self._is_recorded_direction_reversal(
                            speeds, self.previous_index, tangent_index)
                        and float(anchor_tangent @ tangent) < 0.0):
                    step = pos - self._previous_projection_position
                    step_len = float(np.linalg.norm(step))
                    if (step_len >= self.COUNTER_BRANCH_MIN_STEP
                            and float(step @ tangent) >= self.COUNTER_BRANCH_MIN_COS * step_len):
                        # Fall through ungated; the budget restarts at the new anchor.
                        tangent = None
                        # Counted, not silent. The failure this escape exists for gave no
                        # sign of itself -- status 'ok', every solve optimal, no watchdog
                        # -- so leaving its remedy equally invisible would just move the
                        # blind spot. A run that fires this far from a cusp, or fires
                        # repeatedly, is reporting that the escape is being abused.
                        self.counter_branch_escapes += 1

                if tangent is not None:
                    disp = pos - self._previous_projection_position
                    # The 1.5 gain on the ACCRUAL gives persistent catch-up
                    # headroom (closes an anchor lag at ~0.5x vehicle speed) and
                    # absorbs the chord-vs-arc under-measurement on curves. It
                    # must sit on the accrual, not on the gate: a gate-side gain
                    # is eaten by waypoint quantization (advance rounds down to
                    # the spacing) and a lag then never closes. The small
                    # positive cap bounds the surplus a normally-driving vehicle
                    # can bank, so arriving at a standoff never carries more
                    # than ~0.5 m of spendable ratchet allowance.
                    self._anchor_advance_budget += 1.5 * float(disp @ tangent)
                    self._anchor_advance_budget = float(np.clip(
                        self._anchor_advance_budget, -self.projection_window, 0.5))
                    max_advance = max(0.0, self._anchor_advance_budget)
                    gated = True

            prev_floor = self.previous_index
            indices, distances, proj_index, status = trajectory_utils.project_index_and_lookahead(
                waypoints[:, :2], cum_dist, state,
                floor_index=self.previous_index,
                lookahead_distance=min_search_radius,
                projection_window=self.projection_window,
                max_search_radius=max_search_radius,
                max_advance=max_advance)

            advance = float(cum_dist[proj_index] - cum_dist[prev_floor])
            if not gated or advance > max_advance + 1e-9:
                # Either the helper's re-acquisition escape fired (vehicle genuinely far
                # off its local arc) or this tick was ungated: start the budget fresh at
                # the new anchor instead of booking the advance as consumption, which
                # would freeze the anchor for metres of travel afterwards — on the
                # ungated path it would hand gating back a budget already drained by
                # every metre crossed while the direction was undefined.
                self._anchor_advance_budget = 0.0
            else:
                self._anchor_advance_budget -= advance
            self._previous_projection_position = pos.copy()

            # Continuous foot-point arc length for a projection-start reference. It
            # may walk at most 0.5 m (the budget's banked-allowance cap) past the next
            # waypoint while the gated index lags the vehicle; past that it trails the
            # vehicle until the index catches up, as the anchor does by more. It never
            # moves backwards except where the index anchor itself restarted.
            s_proj = trajectory_utils.projected_arc_length(
                waypoints[:, :2], cum_dist, pos, proj_index,
                s_limit=cum_dist[min(proj_index + 1, len(cum_dist) - 1)] + 0.5)
            restarted = not gated or advance > max_advance + 1e-9
            if self.projection_arc_length is not None and not restarted:
                s_proj = max(s_proj, self.projection_arc_length)
            self.projection_arc_length = s_proj

            self.previous_index = proj_index  # feed back as next tick's floor
            self.projection_status = status
            return indices, distances

        self.projection_status = None  # legacy gate cannot distinguish lost from end-of-path
        self.projection_arc_length = None

        indices, distances = trajectory_utils.find_closest_waypoints(waypoints[:, :2], state,
                                                                     current_index=current_index,
                                                                     num_neighbours=num_neighbours,
                                                                     min_search_radius=min_search_radius,
                                                                     max_search_radius=max_search_radius,
                                                                     use_euclidean_distance=use_euclidean_distance,
                                                                     workers=workers)

        return indices, distances

    def get_next_waypoint(self, position=None, target_point=None, lookahead=10.0, full_line=True):
        if position is None:
            position = self.state[:, [self.state_key_to_column['x'], self.state_key_to_column['y']]]

        if target_point is None:
            # todo: test this
            target_point = self.goal[:, [self.trajectory_key_to_column['x'], self.trajectory_key_to_column['y']]]

        # center the point around the robot
        center = position[:, :2] - position[:, :2]
        target = target_point[:, :2] - position[:, :2]

        # intersections = trajectory_utils.circle_line_segment_intersection(
        #         (0, 0), lookahead,
        #         center.flatten().tolist(), target.flatten().tolist(),
        #         full_line=full_line)
        # intersections = trajectory_utils.circle_line_segment_intersection2((0, 0), lookahead,
        #                                                                    center.flatten().tolist(),
        #                                                                    target.flatten().tolist(),
        #                                                                    full_line=full_line)
        intersections = trajectory_utils.circleSegmentIntersection(center.flatten().tolist(),
                                                                   target.flatten().tolist(), lookahead)
        if len(intersections) == 0:
            intersections = trajectory_utils.closestPointOnLine(center.flatten().tolist(), target.flatten().tolist())

        # restore the point to the global frame
        if len(intersections) > 0:
            intersections = np.array(intersections) + position[:, :2]
        return intersections

    def _projection_reference_args(self, trajectory, target_speed, speed_cap,
                                   predicted_position, prediction_reach):
        """Generator arguments for a projection-start reference, or {} for the anchor.

        Also records which start was used and where (reference_start_effective,
        reference_start_s).
        """
        active = (self.reference_start == 'projection' and self.arclength_index_advance
                  and self.projection_arc_length is not None and self.use_speed_profile
                  and target_speed is not None and trajectory is self.trajectory)
        self.reference_start_effective = 'projection' if active else 'anchor'
        if not active:
            return {}
        tc = self.trajectory_key_to_column
        cum_dist = trajectory[:, tc['cum_dist']]
        legs = trajectory_utils.directed_legs(cum_dist, trajectory[:, tc['speed']],
                                              deadband=self.REVERSE_SPEED_DEADBAND)
        start = self.projection_arc_length
        if predicted_position is not None:
            # Delay compensation: the solver starts from the state predicted at the end
            # of the delay, so the reference starts where that state projects onto the
            # path -- searched only a short way ahead of the measured projection and
            # never across a cusp.
            segment = int(np.clip(np.searchsorted(cum_dist, start, side='right') - 1,
                                  0, len(cum_dist) - 1))
            predicted = trajectory_utils.projected_arc_length(
                trajectory[:, [tc['x'], tc['y']]], cum_dist, predicted_position, segment,
                s_limit=start + abs(prediction_reach) + 0.5)
            leg = int(min(np.searchsorted(legs[1], start, side='right'), len(legs[1]) - 1))
            start = min(max(start, predicted), float(legs[1][leg]))
        stop = None
        if self.stop_at_end:
            # The terminator is the first waypoint less than GOAL_DIS from the end
            # (where the projection reports end_of_path). Stop the reference just past
            # it, so the vehicle reaches it at a crawl and it stays reachable.
            terminal = np.flatnonzero(cum_dist[-1] - cum_dist < self.GOAL_DIS)
            t_idx = int(terminal[0]) if len(terminal) else len(cum_dist) - 1
            gap = cum_dist[t_idx + 1] - cum_dist[t_idx] if t_idx + 1 < len(cum_dist) else 0.0
            stop = min(cum_dist[t_idx] + max(0.05, gap), cum_dist[-1])
        self.reference_start_s = float(start)
        return {'start_arc_length': start, 'speed_cap': speed_cap,
                'stop_arc_length': stop, 'decel_limit': self.reference_decel, 'legs': legs}

    def calc_ref_trajectory(self, state, trajectory, current_index, dt, prediction_horizon, lookahead_time=1.0, lookahead=15.0,
                            num_points_to_interpolate=0, target_speed=None,
                            compute_auxiliary_waypoints=True, speed_cap=None,
                            predicted_position=None, prediction_reach=0.0):
        """Reference over the horizon from the current state.

        ``speed_cap`` (projection start only) caps every stage; without it the cap is
        ``max_reference_speed``. ``predicted_position`` is the delay-compensated
        position the solver will start from, ``prediction_reach`` how far (m) it may
        lie ahead along the path.
        """
        if state is None:
            state = self.state

        if trajectory is None:
            # todo: set as self.trajectory[current_index:, :]
            trajectory = self.trajectory

        if current_index is None:
            current_index = self.current_index

        if num_points_to_interpolate == 0 or num_points_to_interpolate is None:
            num_points_to_interpolate = prediction_horizon

        # todo: interpolate the trajectory (path, speed, yaw, dt, curvature)
        # notes
        # * the current index/goal point should only be updated once we reach a threshold

        # find the closest waypoint to the robot based on conditions
        # ind, distances = self.calc_nearest_index(waypoints=trajectory, state=state, current_index=self.current_index,
        #                                  num_neighbours=10, min_search_radius=self.GOAL_DIS, max_search_radius=self.MAXIMUM_SEARCH_RADIUS,
        #                                  use_euclidean_distance=True, workers=1)

        ind, distances = self.calc_nearest_index(waypoints=None, state=None, current_index=current_index,
                                                 num_neighbours=10, min_search_radius=self.GOAL_DIS,
                                                 max_search_radius=self.MAXIMUM_SEARCH_RADIUS,
                                                 use_euclidean_distance=True, workers=1)

        try:
            target_index = ind[0]  # returns None if at the end of the trajectory
        except IndexError:
            return current_index, None, None, None, None

        start_args = self._projection_reference_args(
            trajectory, target_speed, speed_cap, predicted_position, prediction_reach)
        if not start_args:
            self.reference_start_s = float(
                trajectory[target_index, self.trajectory_key_to_column['cum_dist']])

        # The controller paths consume only target_index and reference_trajectory.
        # Preserve the legacy auxiliary outputs for external callers, but let the
        # real-time control loop skip three full-path geometry scans plus a B-spline
        # whose result is not used to construct the MPC reference.
        if not compute_auxiliary_waypoints:
            reference_trajectory = trajectory_utils.generate_reference_trajectory_by_interpolation(
                    trajectory, state,
                    target_index,
                    self.trajectory_key_to_column,
                    horizon=prediction_horizon,
                    v_target=target_speed, dt=dt,
                    a_lat_max=self.a_lat_max,
                    use_speed_profile=self.use_speed_profile,
                    v_min=self.min_reference_speed,
                    v_max=self.max_reference_speed,
                    **start_args)
            return target_index, reference_trajectory, None, None, None

        # find the next waypoint using the line intersection formula and compare to the above then pick one
        goal_waypoint0 = trajectory[target_index, [self.trajectory_key_to_column['x'], self.trajectory_key_to_column['y']]]  # trajectory[target_index, :]
        goal_waypoint1 = self.get_next_waypoint(position=state, target_point=trajectory[target_index, :].reshape(1, -1),
                                                lookahead=lookahead,
                                                full_line=True)

        goal_waypoint2 = trajectory_utils.get_target_point(
                lookahead=lookahead, circle_center=state[:, :2].flatten().tolist(),
                polyline=trajectory[:, [self.trajectory_key_to_column['x'], self.trajectory_key_to_column['y']]],
                method=2, full_line=True)

        # shift the waypoints to the rear axle
        temp_waypoints = trajectory[:, [self.trajectory_key_to_column['x'], self.trajectory_key_to_column['y']]] - state[:, [self.state_key_to_column['x'], self.state_key_to_column['y']]]
        intersection_temp = trajectory_utils.get_target_point(lookahead=lookahead, circle_center=(0, 0),
                                                           polyline=temp_waypoints[:, [self.trajectory_key_to_column['x'],
                                                                                   self.trajectory_key_to_column['y']]],
                                                           method=1, full_line=False)
        goal_waypoint3 = None
        if intersection_temp is not None:
            goal_waypoint3 = np.array(intersection_temp) + state[:,
                                                           [self.state_key_to_column['x'],
                                                            self.state_key_to_column['y']]]

        # get errors (x, y, psi). todo: do in mpc/purepursuit node
        psi_desired = trajectory[target_index, self.trajectory_key_to_column['yaw']]
        psi_current = state[:, self.state_key_to_column['yaw']]
        crosstrack_err, psi_error, lat_error, long_error = trajectory_utils.get_errors(
                state[:, [self.state_key_to_column['x'], self.state_key_to_column['y']]],
                trajectory[ind, :2].reshape(1, -1),
                psi_current,
                psi_desired
        )

        # get curvature. todo: do in mpc/purepursuit node

        # optionally convert to another reference frame, e.g Frenet, curvilinear or could do after smoothing/interpolation
        # https://github.com/berlala/genesis_path_follower/blob/master/scripts/gps_utils/ref_gps_traj.py#L125
        # the equation in the above link is the same as Rotation.from_euler('z', psi).inv().as_matrix()

        # find the reference 'horizon' points from the next waypoint based on distance, velocity, time, open loop prediction
        # e.g have a lookahead time (or prediction horizon) temp and find waypoints by adding the dt b/w waypoints
        # algorithm
        # step 1 (could be done once upon initialization or in each time step): compute 'dt' between waypoints using speed and distance
        # step 1 extra: could also have a lookahead distance and get dts based on speed so the prediction time is dynamic and scales based on current speed
        # step 1 extra extra: could also generate a velocity profile if the waypoints do not container dt, timestamps or velocities
        # step 2: accumulate next waypoints up to the prediction time
        # step 3: interpolate to get 'horizon' points

        # optionally, interpolate the distances
        # return the next idx, openloop prediction, (x, y, psi, vel, acc, etc) x horizon

        # interpolate the path around the current state
        interpolation_min = current_index
        interpolation_max = min(target_index + 10, len(trajectory) - 1)
        try:
            smooth_path = filters.smooth_and_interpolate_coordinates(
                    coordinates=trajectory[interpolation_min:interpolation_max,
                                [self.trajectory_key_to_column['x'], self.trajectory_key_to_column['y']]],
                    method='bspline', polynomial_order=3,
                    weight_smooth=0.1)
        except TypeError:
            # sometimes the interpolation fails if there are only <= 3 points due to duplicates
            pass

        # # todo: use this to add extra points for the reference trajectory
        # smooth_path = trajectory_utils.interpolate_trajectory(trajectory[interpolation_min:interpolation_max,
        #                     [self.trajectory_key_to_column['x'], self.trajectory_key_to_column['y']]],
        #                                                       num_points=prediction_horizon,
        #                                                       weight_smooth=0.5, polynomial_order=3)

        # below modifies the original trajectory if None was passed
        # trajectory[interpolation_min:interpolation_max, [self.trajectory_key_to_column['x'],
        #                                                  self.trajectory_key_to_column['y']]] = smooth_path

        # generate the reference trajectory
        reference_trajectory = trajectory_utils.generate_reference_trajectory_by_interpolation(
                trajectory, state,
                target_index,
                self.trajectory_key_to_column,
                horizon=prediction_horizon,
                v_target=target_speed, dt=dt,
                a_lat_max=self.a_lat_max,
                use_speed_profile=self.use_speed_profile,
                v_min=self.min_reference_speed,
                v_max=self.max_reference_speed,
                **start_args)

        return target_index, reference_trajectory, goal_waypoint1, goal_waypoint2, goal_waypoint3

    def reset_progress(self):
        """Reset traversal progress to the start of the trajectory.

        Called on a lap restart (looping) or a bag-replay backward time jump.
        Only the traversal indices are reset; the stored trajectory data is left
        intact. The owning node resets its own progress counters (current_idx,
        cumulative_distance) alongside this call.
        """
        self.previous_index = 0
        self.current_index = 0
        self.goal_index = 0
        # anchor-ratchet guard: forget progress accounting so the next
        # projection re-acquires ungated at the new start
        self._anchor_advance_budget = 0.0
        self._previous_projection_position = None
        self.projection_arc_length = None

    def is_goal_reached(self, x, y, vel, goal=None, goal_tolerance=None):
        """True when the vehicle is at the final goal: within goal_tolerance of
        the goal point AND nearly stopped (speed within STOP_SPEED of the goal
        speed).

        Replaces the old check_goal(): drops the abs(tind - nind) >= 5 guard,
        which was unsatisfiable on dense paths — the target index tops out well
        below the waypoint count there, so the guard forced the result to False
        on every tick — along with the count-vs-max-index off-by-one it relied
        on. End-of-path detection now lives in calc_ref_trajectory (ref_traj is
        None); this method only answers "stopped at the goal?".
        """
        if goal is None:
            goal = self.goal
        # GOAL_DIS is also the reference anchor distance (min_search_radius), so the
        # vehicle systematically runs out of reference and stops about that far short
        # of the final waypoint -- making completion knife-edge against the very same
        # number. `goal_tolerance` lets the caller decouple the two; None keeps the
        # historical behaviour of using GOAL_DIS for both.
        radius = self.GOAL_DIS if goal_tolerance is None else goal_tolerance
        d = trajectory_utils.get_distance(np.array([x, y]).reshape((1, -1)),
                                          goal[0:2].reshape(1, -1)).item()
        near_goal = (d <= radius)
        stopped = (abs(vel - goal[2]) <= self.STOP_SPEED)
        return near_goal and stopped
