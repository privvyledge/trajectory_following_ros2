"""
Load path from waypoints and set QoS profile to transient.

Todo:
    Switch to the new trajectory class and add other columns
    Make the marker type configurable and choose what to display
    add a flag to replace zero speeds with a default value
    Add flag to publish initialpose as the first data row
    Pass data into ROS arrays at once instead of appending
    Publish as a list of poses for NavigateThroughPoses action servers
    Limit the number of nodes/states published
    Switch to custom message or actions to specify Path + speeds, i.e trajectory
    Smooth/interpolate (in a separate replanner node)
    Move to a separate package
"""
import sys

import pandas as pd
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, QoSDurabilityPolicy

from tf2_ros import TransformException
from tf2_ros.transform_listener import TransformListener
from tf2_ros.buffer import Buffer
import tf_transformations
import tf2_geometry_msgs

from rcl_interfaces.msg import ParameterDescriptor
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import PoseStamped, Pose
from nav_msgs.msg import Path
from std_msgs.msg import Float32MultiArray

import trajectory_following_ros2.utils.filters as filters
import trajectory_following_ros2.utils.trajectory_utils as trajectory_utils


def leg_speed_profile(xy, speed, vx, smooth, start_vel, accel_limit, time_constant,
                      deadband):
    """Signed speed profile of a route and its travel direction per waypoint.

    The direction comes from the route's directed legs (``directed_legs``): one sign
    per stretch between reversals, so stationary samples and the sign dithering of a
    recorded stop take the direction of the leg they sit in.

    With ``smooth``, the unsigned ``speed`` is smoothed one leg at a time. One filter
    over the whole route lags by arc length: it carried the forward leg's speed
    through every reversal onto the reverse leg (0.8 m/s onto a leg recorded at
    0.27 m/s) and never reached the recorded final stop (a CARLA route ended at
    7.3 m/s, which no stopped vehicle can match at the goal). So each leg starts from
    rest after a reversal (``start_vel`` on the first) and is braked to rest at its
    end at ``accel_limit``. Without ``smooth`` the recorded ``vx`` is returned
    unchanged.

    :return: ``(signed_speed, signs)``, both (N,).
    """
    xy = np.asarray(xy, dtype=float)
    cum_dist = np.asarray(trajectory_utils.cumulative_distance_along_path(xy), dtype=float)
    _, leg_ends, leg_signs, _ = trajectory_utils.directed_legs(
        cum_dist, vx, deadband=deadband)
    leg_index = np.minimum(np.searchsorted(leg_ends, cum_dist, side='left'),
                           len(leg_ends) - 1)
    signs = leg_signs[leg_index]
    if not smooth:
        return np.asarray(vx, dtype=float), signs

    data = np.column_stack([xy, np.asarray(speed, dtype=float)])
    magnitude = np.zeros(len(data))
    for leg in range(len(leg_ends)):
        rows = np.flatnonzero(leg_index == leg)
        if len(rows) == 0:
            continue
        mag, _ = trajectory_utils.dynamic_smoothing_velocity(
                0, start_vel if leg == 0 else 0.0, accel_limit, time_constant, data[rows])
        to_end = np.maximum(leg_ends[leg] - cum_dist[rows], 0.0)
        magnitude[rows] = np.minimum(np.abs(mag), np.sqrt(2.0 * accel_limit * to_end))
    return magnitude * signs, signs


class WaypointLoaderNode(Node):
    """Load waypoints from a CSV file and publish as Path, speed, and MarkerArray."""

    def __init__(self, ):
        """Constructor for WaypointLoaderNode"""
        super(WaypointLoaderNode, self).__init__('waypoint_loader')

        # declare parameters
        self.declare_parameter('file_path', '')
        self.declare_parameter('path_topic', 'waypoint_loader/path')
        self.declare_parameter('speed_topic', 'waypoint_loader/speed')
        self.declare_parameter('marker_topic', 'waypoint_loader/markers')
        self.declare_parameter('target_frame_id', 'map',
                               ParameterDescriptor(description='The static frame to publish waypoints in.'))
        self.declare_parameter('publish_if_transform_fails', False,
                               ParameterDescriptor(description='Should a poses be published in the default frame '
                                                               'if there is no valid '
                                                               'transformation to the target frame.'))
        self.declare_parameter('remove_duplicates', True)
        # Uniform arc-length resampling of the loaded route. `smooth_path` does NOT
        # do this despite its helper being called "smooth_and_interpolate": a spline
        # smoother evaluated at its own input parameters returns one point per input
        # point, so it moves waypoints but never changes their spacing. A route
        # recorded in time inherits the driver's speed as its spacing, and a dropout
        # in the source data leaves a hole that survives every stage of loading.
        # 0.0 = off (publish the recorded sampling unchanged).
        self.declare_parameter('resample_spacing', 0.0,
                               ParameterDescriptor(description='Resample the route at this uniform '
                                                               'arc-length spacing (m) before smoothing. '
                                                               '0.0 disables resampling. Endpoints are '
                                                               'preserved exactly.'))
        self.declare_parameter('smooth_path', True)
        self.declare_parameter('smooth_speed', True)
        self.declare_parameter('smooth_yaw', True)
        # Vehicle-specific starting points for the three smoothing parameters.
        # start_vel is the filter's initial condition at waypoint 0 — use 0.0 when the
        # recorded trajectory begins from rest; match the entry speed for highway segments.
        # accel_limit and time_constant are comfort/capability constraints, not hard vehicle limits.
        #
        #   Platform                       start_vel    accel_limit   time_constant
        #   F1/10 — indoor/campus          3.0 m/s      2.0 m/s²      0.15 s
        #   F1/10 — outdoor, aggressive    5.0 m/s      3.0 m/s²      0.10 s
        #   Chrysler Pacifica — urban      4.0 m/s      1.5 m/s²      0.50 s
        #   Chrysler Pacifica — highway   10.0 m/s      1.0 m/s²      0.60 s
        #   CARLA Tesla Model 3 — urban    5.0 m/s      2.5 m/s²      0.30 s
        #   CARLA Tesla Model 3 — highway 15.0 m/s      2.0 m/s²      0.40 s
        self.declare_parameter('smooth_speed_start_vel', 0.0,
                               ParameterDescriptor(description='Initial velocity seed (m/s) for the speed '
                                                               'smoothing profile. Use 0.0 for trajectories '
                                                               'starting from rest.'))
        self.declare_parameter('smooth_speed_accel_limit', 3.0,
                               ParameterDescriptor(description='Acceleration limit (m/s^2) for speed smoothing. '
                                                               'Comfort range: ~2.0 (full-size AV) to ~3.0 '
                                                               '(F1/10 / CARLA sim).'))
        self.declare_parameter('smooth_speed_time_constant', 0.3,
                               ParameterDescriptor(description='Velocity filter time constant (s). Larger = '
                                                               'smoother but slower speed transitions. Typical: '
                                                               '0.1-0.2 (F1/10), 0.3-0.4 (CARLA), '
                                                               '0.5-0.6 (Pacifica).'))
        self.declare_parameter('reverse_speed_threshold', 0.05,
                               ParameterDescriptor(description='Speed magnitude (m/s) below which vx is treated '
                                                               'as forward when restoring sign. Deadbands the '
                                                               'sign-flip dithering of a noisy near-stationary '
                                                               'start; a waypoint counts as reverse only when '
                                                               'vx < -threshold.'))

        # get parameters
        self.file_path = str(self.get_parameter('file_path').value)
        self.path_topic = self.get_parameter('path_topic').value
        self.speed_topic = self.get_parameter('speed_topic').value
        self.marker_topic = self.get_parameter('marker_topic').value
        self.target_frame_id = self.get_parameter('target_frame_id').value
        self.publish_if_transform_fails = self.get_parameter('publish_if_transform_fails').value

        self.remove_duplicates = self.get_parameter('remove_duplicates').value
        self.resample_spacing = self.get_parameter('resample_spacing').value
        self.smooth_path = self.get_parameter('smooth_path').value
        self.smooth_speed = self.get_parameter('smooth_speed').value
        self.smooth_yaw = self.get_parameter('smooth_yaw').value
        self.smooth_speed_start_vel = self.get_parameter('smooth_speed_start_vel').value
        self.smooth_speed_accel_limit = self.get_parameter('smooth_speed_accel_limit').value
        self.smooth_speed_time_constant = self.get_parameter('smooth_speed_time_constant').value
        self.reverse_speed_threshold = self.get_parameter('reverse_speed_threshold').value

        # Setup transformations to transform pose from one frame to another.
        # Created before parsing so transform_waypoints() can use it on the loaded data.
        # node=self shares the node's clock — critical when use_sim_time=True.
        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Load waypoints (csv_data: frame_id, total_time_elapsed, dt, x, y, z, yaw, qx, qy, qz, qw,
        #                           vx, vy, speed, omega)
        # Load immediately to fail fast on invalid CSV paths
        self.csv_data = self.get_waypoints_from_csv(self.file_path)
        # Normalize frame_id values (CSV is read with skipinitialspace, but guard against
        # trailing whitespace) so frame comparisons are reliable.
        self.csv_data["frame_id"] = self.csv_data["frame_id"].astype(str).str.strip()
        # Cache once — frame_id column doesn't change until transform_waypoints() runs (after which the timer is cancelled).
        self._source_frames = set(self.csv_data["frame_id"])
        # Cache zero-time sentinel and initial warn timestamp; both need the clock to be ready.
        self._time_zero = rclpy.time.Time(clock_type=self.get_clock().clock_type)
        self._last_warn_time = self.get_clock().now()

        # Setup empty messages
        self.path_msg = Path()
        self.marker_array_msg = MarkerArray()
        self.speed_msg = Float32MultiArray()

        # Setup publishers (transient-local = latching: late subscribers still receive the message)
        latching_qos = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub = self.create_publisher(Path, self.path_topic, qos_profile=latching_qos)
        self.speed_pub = self.create_publisher(Float32MultiArray, self.speed_topic, qos_profile=latching_qos)
        self.marker_pub = self.create_publisher(MarkerArray, self.marker_topic, qos_profile=latching_qos)

        # Create a timer to attempt transforms and publishing once TF is ready
        self.init_timer = self.create_timer(0.5, self.init_callback)

        self.get_logger().info('waypoint_loader started. Waiting for transforms...')

    def get_waypoints_from_csv(self, path_to_csv):
        return pd.read_csv(path_to_csv, skipinitialspace=True, encoding='utf-8-sig')

    def _remove_repeated_waypoints(self):
        """Drop rows that repeat the position of the row before them.

        Only consecutive repeats are redundant (a parked vehicle). A position visited
        again later is real route: the closing point of a loop, or a reverse leg that
        retraces its way in.
        """
        step = self.csv_data[["x", "y"]].diff()
        self.csv_data = self.csv_data[~((step["x"] == 0.0) & (step["y"] == 0.0))]

    def _resample_waypoints(self, spacing):
        """Resample the loaded route at uniform arc length, in place.

        Every column is carried across the same resampling: x/y/z and the scalar
        columns by linear interpolation, yaw through sin/cos so the +/-pi branch
        cannot produce a spurious half-turn between two adjacent headings, the
        quaternion rebuilt from the resampled yaw (a component-wise interpolation
        of a quaternion is not a rotation), and frame_id taken from the nearest
        source row since it is categorical.
        """
        columns = self.csv_data.columns
        xy = self.csv_data[["x", "y"]].to_numpy(dtype=float)
        positions = trajectory_utils.resample_positions_by_arclength(xy, spacing)
        if positions is None:
            self.get_logger().warning(
                f'resample_spacing={spacing} requested but the route is degenerate '
                f'({len(xy)} points, zero length); publishing it unchanged.')
            return

        source = np.arange(len(xy), dtype=float)
        resampled = {}
        for name in columns:
            column = self.csv_data[name]
            if name == 'frame_id' or column.dtype == object:
                resampled[name] = column.to_numpy()[np.rint(positions).astype(int)]
            elif name == 'yaw':
                s = np.interp(positions, source, np.sin(column.to_numpy(dtype=float)))
                c = np.interp(positions, source, np.cos(column.to_numpy(dtype=float)))
                resampled[name] = np.arctan2(s, c)
            else:
                resampled[name] = np.interp(positions, source, column.to_numpy(dtype=float))

        if {'qx', 'qy', 'qz', 'qw'}.issubset(columns):
            half = resampled['yaw'] / 2.0
            zeros = np.zeros_like(half)
            resampled['qx'], resampled['qy'] = zeros, zeros
            resampled['qz'], resampled['qw'] = np.sin(half), np.cos(half)

        before = len(xy)
        self.csv_data = pd.DataFrame(resampled, columns=columns)
        self.get_logger().info(
            f'Resampled route at {spacing:.3f} m: {before} -> {len(self.csv_data)} waypoints.')

    def _report_waypoint_spacing(self):
        """Log the route's waypoint spacing, loudly when it is uneven.

        A hole in a recorded route is invisible everywhere else: it survives
        smoothing untouched, the published Path looks normal, and downstream the
        only symptom is a reference index that silently stops advancing. Report it
        here, where the route is still identifiable by file name.
        """
        xy = self.csv_data[["x", "y"]].to_numpy(dtype=float)
        if len(xy) < 3:
            return
        gaps = np.hypot(*np.diff(xy, axis=0).T)
        median, largest = float(np.median(gaps)), float(gaps.max())
        # A recorded route's spacing tracks the driver's speed, so a few times the
        # median is ordinary; an order of magnitude is a dropout, not driving.
        if median > 0.0 and largest > 10.0 * median:
            self.get_logger().warning(
                f'Uneven waypoint spacing in {self.file_path}: largest gap {largest:.3f} m vs '
                f'{median:.3f} m median, at index {int(np.argmax(gaps))}. This looks like a '
                f'dropout in the recording rather than driving. Set resample_spacing to even it out.')
        else:
            self.get_logger().info(
                f'Waypoint spacing: {median:.3f} m median, {largest:.3f} m largest '
                f'({len(xy)} waypoints).')

    def waypoint_parser(self):
        """Build Path, speed, and MarkerArray messages from loaded waypoints. Runs once."""
        self._parse_stamp = self.get_clock().now().to_msg()
        for row in range(len(self.xs)):
            self.parse_trajectory(index=row)
            self.parse_marker(index=row, display_type='orientation')  # orientation, speed, position
        # Set Path header once; target_frame_id if transforms ran, else first row's frame.
        self.path_msg.header.stamp = self._parse_stamp
        self.path_msg.header.frame_id = self.target_frame_id if self.target_frame_id else self.frame_ids[0]

    def init_callback(self):
        """Timer callback to check for transforms, process waypoints, and publish once."""
        now = self.get_clock().now()
        missing_frame = None

        if self.target_frame_id:
            for source_frame in self._source_frames:
                if source_frame == self.target_frame_id:
                    continue
                if not self.tf_buffer.can_transform(self.target_frame_id, source_frame, self._time_zero):
                    missing_frame = source_frame
                    break

            if missing_frame is not None:
                if (now - self._last_warn_time).nanoseconds > 5_000_000_000:
                    self._last_warn_time = now
                    self.get_logger().warning(
                        f'Waiting for transform "{missing_frame}" → "{self.target_frame_id}" in TF buffer...')
                if not self.publish_if_transform_fails:
                    return
                self.get_logger().warning(
                    f'Transform "{missing_frame}" → "{self.target_frame_id}" unavailable; '
                    f'publishing in source frame (publish_if_transform_fails=True).')

        # Transform coordinates
        try:
            self.transform_waypoints()
        except Exception as e:
            self.get_logger().error(f'Failed during waypoint transform: {e}')
            self.init_timer.cancel()
            return

        if self.remove_duplicates:
            self._remove_repeated_waypoints()

        if self.resample_spacing > 0.0:
            self._resample_waypoints(self.resample_spacing)

        self._report_waypoint_spacing()

        # optional smoothing
        if self.smooth_path:
            self.csv_data[["x", "y"]] = filters.smooth_and_interpolate_coordinates(
                    coordinates=self.csv_data[["x", "y"]].to_numpy(), method='bspline',
                    polynomial_order=3, weight_smooth=0.3)
            # Yaw recomputation deferred until after smooth_speed (below) so that the
            # vx signs used to determine forward/reverse are from the final speed profile.

        xy = self.csv_data[["x", "y"]].to_numpy(dtype=float)
        vx, signs = leg_speed_profile(
            xy, self.csv_data["speed"].to_numpy(dtype=float),
            self.csv_data["vx"].to_numpy(dtype=float),
            smooth=self.smooth_speed, start_vel=self.smooth_speed_start_vel,
            accel_limit=self.smooth_speed_accel_limit,
            time_constant=self.smooth_speed_time_constant,
            deadband=self.reverse_speed_threshold)
        self.csv_data["vx"] = vx

        if self.smooth_path:
            # Recompute yaw from the smoothed (x, y) using the sign of vx to determine
            # whether the robot is moving forward or backward at each waypoint:
            #   forward  (vx > 0): heading = path tangent      arctan2( dy,  dx)
            #   reverse  (vx < 0): heading = opposite tangent  arctan2(-dy, -dx)
            # At the turnaround (vx → 0) the two expressions agree, so there is no
            # discontinuity — the heading stays constant through the stop-and-reverse.
            xs = self.csv_data["x"].to_numpy()
            ys = self.csv_data["y"].to_numpy()
            dx = np.diff(xs)
            dy = np.diff(ys)
            # One sign per segment from the directed legs, so a leg braked to rest at a
            # reversal keeps its heading instead of flipping on the near-zero samples.
            seg_signs = signs[:-1]
            yaws = np.arctan2(dy * seg_signs, dx * seg_signs)
            yaws = np.append(yaws, yaws[-1])  # repeat terminal heading for last waypoint
            self.csv_data["yaw"] = yaws
            self.csv_data["qx"] = 0.0
            self.csv_data["qy"] = 0.0
            self.csv_data["qz"] = np.sin(yaws / 2.0)
            self.csv_data["qw"] = np.cos(yaws / 2.0)

        if self.smooth_yaw:
            # Unwrap the yaw values to prevent wrap-around issues during filtering
            yaws = np.unwrap(self.csv_data["yaw"].to_numpy())
            # Smooth the unwrapped yaw values using moving average
            yaws_smoothed = filters.moving_average(yaws[:, np.newaxis], window_length=9, kernel_type='gaussian').squeeze()
            # Normalize the smoothed yaw values back to [-pi, pi]
            yaws_smoothed = np.arctan2(np.sin(yaws_smoothed), np.cos(yaws_smoothed))
            self.csv_data["yaw"] = yaws_smoothed

            # Recalculate quaternions from the smoothed yaw (vectorized; avoids label-vs-position index mismatch)
            self.csv_data["qx"] = 0.0
            self.csv_data["qy"] = 0.0
            self.csv_data["qz"] = np.sin(yaws_smoothed / 2.0)
            self.csv_data["qw"] = np.cos(yaws_smoothed / 2.0)

        self.frame_ids = self.csv_data["frame_id"].tolist()
        self.xs = self.csv_data["x"].tolist()
        self.ys = self.csv_data["y"].tolist()
        self.zs = self.csv_data["z"].tolist()
        self.yaws = self.csv_data["yaw"].tolist()
        self.qxs = self.csv_data["qx"].tolist()
        self.qys = self.csv_data["qy"].tolist()
        self.qzs = self.csv_data["qz"].tolist()
        self.qws = self.csv_data["qw"].tolist()
        self.vxs = self.csv_data["vx"].tolist()
        self.vys = self.csv_data["vy"].tolist()
        # Always use signed vx: the MPC state uses vx (base_tracker.py: speed = vx),
        # so the reference must be signed too. The unsigned "speed" column is only
        # equivalent for forward-only paths and breaks reversal tracking.
        self.speeds = self.csv_data["vx"].tolist()
        self.yaw_rates = self.csv_data["omega"].tolist()

        # Parse waypoints
        self.marker_id = 0
        self.waypoint_parser()

        # Publish once
        self.publisher_callback()

        self.get_logger().info('Successfully loaded, transformed, and published waypoints. Stopping initialization timer.')
        self.init_timer.cancel()

    def transform_waypoints(self):
        """Transform each loaded waypoint into target_frame_id, in place on csv_data.

        Each pose is transformed from its own recorded ``frame_id`` to ``target_frame_id``.
        The recorder can emit mixed frames, so the transform is looked up once
        per unique source frame and applied to every row in that frame.

        Behaviour is gated on ``target_frame_id``: when unset this only warns about
        multi-frame data and returns without modifying coordinates.
        """
        source_frames = set(self.csv_data["frame_id"])
        if len(source_frames) > 1:
            self.get_logger().warning(
                f'CSV contains multiple frames {sorted(source_frames)} — the recorder '
                f'likely wrote some rows in their source frame after TF failures. '
                f'Coordinates across frames are NOT directly comparable.')

        if not self.target_frame_id:
            if len(source_frames) > 1:
                self.get_logger().warning(
                    'target_frame_id is unset — waypoints are published in their original '
                    'mixed frames without transformation. Set target_frame_id to unify them.')
            return

        # One lookup per unique source frame; reused across all rows in that frame.
        transforms = {}
        for source_frame in source_frames:
            if source_frame == self.target_frame_id:
                continue
            if self.tf_buffer.can_transform(self.target_frame_id, source_frame, self._time_zero):
                transforms[source_frame] = self.tf_buffer.lookup_transform(
                        self.target_frame_id, source_frame, self._time_zero)
            else:
                msg = f'No transform {source_frame} → {self.target_frame_id} available.'
                if self.publish_if_transform_fails:
                    self.get_logger().warning(
                        msg + f' Publishing {source_frame} rows in their source frame.')
                else:
                    raise TransformException(
                        msg + ' Set publish_if_transform_fails=True to publish anyway.')

        if not transforms:
            return  # all rows already in target frame (or unavailable + publish anyway)

        for i in self.csv_data.index:
            source_frame = self.csv_data.at[i, "frame_id"]
            trans = transforms.get(source_frame)
            if trans is None:
                continue  # already in target frame, or unavailable + publish_if_transform_fails

            pose = Pose()
            pose.position.x = float(self.csv_data.at[i, "x"])
            pose.position.y = float(self.csv_data.at[i, "y"])
            pose.position.z = float(self.csv_data.at[i, "z"])
            pose.orientation.x = float(self.csv_data.at[i, "qx"])
            pose.orientation.y = float(self.csv_data.at[i, "qy"])
            pose.orientation.z = float(self.csv_data.at[i, "qz"])
            pose.orientation.w = float(self.csv_data.at[i, "qw"])

            new_pose = tf2_geometry_msgs.do_transform_pose(pose, trans)

            self.csv_data.at[i, "x"] = new_pose.position.x
            self.csv_data.at[i, "y"] = new_pose.position.y
            self.csv_data.at[i, "z"] = new_pose.position.z
            self.csv_data.at[i, "qx"] = new_pose.orientation.x
            self.csv_data.at[i, "qy"] = new_pose.orientation.y
            self.csv_data.at[i, "qz"] = new_pose.orientation.z
            self.csv_data.at[i, "qw"] = new_pose.orientation.w
            _, _, yaw = tf_transformations.euler_from_quaternion(
                    [new_pose.orientation.x, new_pose.orientation.y,
                     new_pose.orientation.z, new_pose.orientation.w])
            self.csv_data.at[i, "yaw"] = yaw
            self.csv_data.at[i, "frame_id"] = self.target_frame_id

        self.get_logger().info(
            f'Transformed waypoints from {sorted(transforms.keys())} into '
            f'"{self.target_frame_id}".')

    def publisher_callback(self):
        """Publish all waypoint messages. Transient-local QoS handles late subscribers."""
        # Speeds first: a controller that takes the path must not start it on the
        # previous route's speeds.
        self.speed_pub.publish(self.speed_msg)
        self.path_pub.publish(self.path_msg)
        self.marker_pub.publish(self.marker_array_msg)

    def parse_path(self, index):
        frame_id = self.frame_ids[index]

        pose_msg = PoseStamped()
        pose_msg.header.stamp = self._parse_stamp
        pose_msg.header.frame_id = frame_id

        pose_msg.pose.position.x = self.xs[index]
        pose_msg.pose.position.y = self.ys[index]
        pose_msg.pose.position.z = self.zs[index]
        pose_msg.pose.orientation.x = self.qxs[index]
        pose_msg.pose.orientation.y = self.qys[index]
        pose_msg.pose.orientation.z = self.qzs[index]
        pose_msg.pose.orientation.w = self.qws[index]

        self.path_msg.poses.append(pose_msg)

    def parse_speed(self, index):
        """todo: switch to custom message instead"""
        self.speed_msg.data.append(float(self.speeds[index]))

    def parse_trajectory(self, index):
        self.parse_path(index)
        self.parse_speed(index)

    def parse_marker(self, index, scale=None, rgb=None, display_type='orientation'):
        """
        :param index:
        :param scale:
        :param rgb:
        :param display_type: orientation (arrow), speed (text), position (sphere)
        :return:
        """
        if rgb is None:
            rgb = [0., 1., 0.]
        if scale is None:
            scale = [0.2, 0.1, 0.05]

        marker = Marker()
        marker.header.frame_id = self.frame_ids[index]
        marker.header.stamp = self._parse_stamp
        marker.ns = 'waypoint_loader'
        marker.id = self.marker_id
        self.marker_id += 1

        # set shape, Arrow: 0; Cube: 1 ; Sphere: 2 ; Cylinder: 3
        # See: http://wiki.ros.org/rviz/DisplayTypes/Marker |
        if display_type == 'orientation':
            marker_type = marker.ARROW
        elif display_type == 'speed':
            marker_type = marker.TEXT_VIEW_FACING
        elif display_type == 'position':
            marker_type = marker.SPHERE
        else:
            self.get_logger().warning(f'Unknown marker display_type "{display_type}", defaulting to orientation.')
            marker_type = marker.ARROW

        marker.type = marker_type  # SPHERE, ARROW, TEXT_VIEW_FACING
        marker.action = marker.ADD

        # Set the scale of the marker
        marker.scale.x = scale[0]
        marker.scale.y = scale[1]
        marker.scale.z = scale[2]

        # Set the color
        marker.color.r = rgb[0]
        marker.color.g = rgb[1]
        marker.color.b = rgb[2]
        marker.color.a = 1.0

        # Set the pose of the marker
        marker.pose.position.x = self.xs[index]
        marker.pose.position.y = self.ys[index]
        marker.pose.position.z = self.zs[index]
        marker.pose.orientation.x = self.qxs[index]
        marker.pose.orientation.y = self.qys[index]
        marker.pose.orientation.z = self.qzs[index]
        marker.pose.orientation.w = self.qws[index]

        # Set text (shown when display_type='speed')
        marker.text = f"{self.speeds[index]:.2f}"

        # to automatically delete old markers
        marker.lifetime = Duration(seconds=0).to_msg()  # 0 means forever.

        self.marker_array_msg.markers.append(marker)


def main(args=None):
    rclpy.init(args=args)
    try:
        wl_node = WaypointLoaderNode()
        try:
            rclpy.spin(wl_node)
        finally:
            wl_node.destroy_node()
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        sys.exit(1)
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
