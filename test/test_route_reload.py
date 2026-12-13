"""Loading a new route, or the same one again, into a running controller.

A path and its speeds are separate latched messages with no shared id, and either may
arrive first. These tests pin which speeds a path is driven with, when a finished run
may start again, and that a live tolerance change reaches the reference generator.
"""
import asyncio
import math
import threading
from types import SimpleNamespace
from unittest import mock

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
import numpy as np
import pandas as pd
import pytest
from std_msgs.msg import Float32MultiArray

from trajectory_following_ros2 import base_tracker
from trajectory_following_ros2.base_tracker import BaseTrajectoryTracker
from trajectory_following_ros2.utils.Trajectory import Trajectory
from trajectory_following_ros2.waypoint_loader import WaypointLoaderNode


class _Tracker(BaseTrajectoryTracker):
    def _init_solver(self):
        return None


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(t=100.0)
    monkeypatch.setattr(base_tracker.time, 'monotonic', lambda: now.t)
    return now


def _tracker(path_qos='transient_local', desired_speed=0.0, loop=0):
    t = _Tracker.__new__(_Tracker)
    logger = mock.MagicMock()
    t.get_logger = lambda: logger
    t._route_lock = threading.RLock()
    t._path_stamp_ns = 0
    t._path_accepted_at = -math.inf
    t._pending_speeds = None
    t._speeds_paired = False
    t.global_frame = 'map'
    t.path_qos = path_qos
    t.path_received = t.desired_speed_received = False
    t.trajectory_initialized = t.final_goal_reached = False
    t.path = t.speeds = None
    t.desired_speed = desired_speed
    t.loop, t._loop_count = loop, 0
    t.current_idx, t.cumulative_distance = 0, 0.0
    t._consecutive_failures = 0
    t.MAX_DECEL = -3.0
    t.distance_tolerance, t.speed_tolerance = 0.2, 0.5
    t.trajectory = Trajectory(goal_tolerance=0.2, stop_speed=0.5)
    t._forward_escape = mock.MagicMock()
    t.goal_queue = mock.MagicMock()
    t.update_queue = mock.MagicMock()
    t._apply_speed_policy = mock.MagicMock()
    t._publish_zero_command = mock.MagicMock()
    # What the control tick needs to get as far as the trajectory initialization.
    t._last_control_tick_monotonic = t._last_control_tick_ros = None
    t.sample_time = 0.05
    t.get_clock = mock.MagicMock()
    t._odom_is_fresh = lambda: True
    t.mpc_initialized = False
    t.initial_pose_received = False
    t._solver = None
    return t


def _send_path(t, n, y=0.0, stamp=1):
    msg = Path()
    msg.header.frame_id = 'map'
    msg.header.stamp.sec = stamp
    for i in range(n):
        pose = PoseStamped()
        pose.pose.position.x, pose.pose.position.y = 0.05 * i, float(y)
        pose.pose.orientation.w = 1.0
        msg.poses.append(pose)
    asyncio.run(t.path_callback(msg))


def _send_speeds(t, n, value):
    t.desired_speed_callback(Float32MultiArray(data=[float(value)] * n))


def _speed_column(t):
    return t.trajectory.trajectory[:, t.trajectory.trajectory_key_to_column['speed']]


def _finished_run(clock, **kwargs):
    """Return a tracker that drove a 100-point path at 0.5 m/s and latched the goal."""
    t = _tracker(**kwargs)
    _send_path(t, 100)
    _send_speeds(t, 100, 0.5)
    t._control_tick()
    assert t.trajectory_initialized
    np.testing.assert_allclose(_speed_column(t), 0.5)
    t.current_idx, t.final_goal_reached = 99, True
    clock.t += 10.0
    return t


# ------------------------------------------------------------------- speed pairing

@pytest.mark.parametrize('n', [100, 120])
def test_speeds_trailing_the_path_are_waited_for(clock, n):
    t = _finished_run(clock)
    _send_path(t, n, y=1.0, stamp=2)
    clock.t += 0.05
    t._control_tick()
    assert not t.trajectory_initialized
    t._publish_zero_command.assert_called_once()

    _send_speeds(t, n, -0.3)
    t._control_tick()
    assert t.trajectory_initialized
    np.testing.assert_allclose(_speed_column(t), -0.3, atol=1e-6)


def test_speeds_ahead_of_the_path_start_it_at_once(clock):
    t = _finished_run(clock)
    _send_speeds(t, 100, -0.3)
    np.testing.assert_allclose(t.speeds, 0.5)  # the finished path keeps its own
    clock.t += 5.0
    _send_path(t, 100, y=1.0, stamp=2)
    t._control_tick()
    assert t.trajectory_initialized
    np.testing.assert_allclose(_speed_column(t), -0.3, atol=1e-6)


def test_speeds_later_than_the_window_are_still_applied(clock):
    t = _finished_run(clock)
    _send_path(t, 100, y=1.0, stamp=2)
    clock.t += base_tracker._SPEED_PAIRING_WINDOW_S + 0.1
    t._control_tick()
    assert t.trajectory_initialized  # bounded wait: the run is not blocked forever
    t.get_logger().warn.assert_called()
    t.current_idx = 7
    _send_speeds(t, 100, -0.3)
    t._control_tick()
    np.testing.assert_allclose(_speed_column(t), -0.3, atol=1e-6)
    assert t.current_idx == 7  # progress is kept


def test_next_paths_speeds_do_not_touch_a_running_path(clock):
    t = _finished_run(clock)
    t.final_goal_reached = False
    _send_speeds(t, 100, -0.3)
    t._control_tick()
    np.testing.assert_allclose(_speed_column(t), 0.5)
    np.testing.assert_allclose(t.speeds, 0.5)


def test_recorded_speeds_replace_the_synthesized_profile(clock):
    t = _tracker(desired_speed=1.0)
    _send_path(t, 100)
    t._control_tick()
    assert t.trajectory_initialized
    _send_speeds(t, 100, 0.4)
    t._control_tick()
    np.testing.assert_allclose(_speed_column(t), 0.4, atol=1e-6)


def test_live_planner_replans_are_never_held(clock):
    t = _finished_run(clock, path_qos='volatile')
    _send_path(t, 80, y=1.0, stamp=2)
    t._control_tick()
    assert t.trajectory_initialized
    t._publish_zero_command.assert_not_called()


# ------------------------------------------------------------- driving a path again

def test_finished_path_published_again_restarts(clock):
    t = _finished_run(clock, loop=2)
    t._loop_count = 2
    _send_path(t, 100, stamp=2)
    _send_speeds(t, 100, 0.5)
    t._control_tick()
    assert not t.final_goal_reached
    assert t.trajectory_initialized
    assert t.current_idx == 0
    assert t._loop_count == 0


@pytest.mark.parametrize('stamp, path_qos', [(1, 'transient_local'), (2, 'volatile')])
def test_redelivery_does_not_restart_a_parked_vehicle(clock, stamp, path_qos):
    t = _finished_run(clock, path_qos=path_qos)
    _send_path(t, 100, stamp=stamp)
    assert t.final_goal_reached
    assert t.current_idx == 99


def test_same_path_does_not_restart_a_run_in_progress(clock):
    t = _finished_run(clock)
    t.final_goal_reached = False
    _send_path(t, 100, stamp=2)
    assert t.trajectory_initialized
    assert t.current_idx == 99


def test_path_swap_waits_for_the_running_tick(clock):
    t = _finished_run(clock)
    in_tick, finish = threading.Event(), threading.Event()

    def tick():
        in_tick.set()
        assert finish.wait(5.0)

    t._control_timer_callback = tick
    ticking = threading.Thread(target=t._control_tick)
    ticking.start()
    assert in_tick.wait(5.0)
    swapping = threading.Thread(target=_send_path, args=(t, 80, 1.0, 2))
    swapping.start()
    swapping.join(0.3)
    assert swapping.is_alive() and len(t.path) == 100
    finish.set()
    ticking.join(5.0)
    swapping.join(5.0)
    assert len(t.path) == 80


def test_reverse_leg_counts_as_progress():
    """Backing out the way it came in must still pass the goal's grace distance."""
    t = _tracker()
    for vel in [0.5] * 40 + [-0.5] * 40:
        t._add_route_progress(vel, 0.0, vel_ref=vel)
    assert t.cumulative_distance == pytest.approx(2.0)


# ---------------------------------------------------------------- live tolerances

def _set(t, name, value):
    t.MIN_SPEED, t.MAX_SPEED, t.MAX_ACCEL = -1.5, 1.5, 3.0
    return t.parameter_change_callback([SimpleNamespace(name=name, value=value)]).successful


def test_live_tolerances_reach_the_reference_generator():
    t = _tracker()
    assert _set(t, 'distance_tolerance', 0.1)
    assert _set(t, 'speed_tolerance', 0.05)
    assert (t.distance_tolerance, t.trajectory.GOAL_DIS) == (0.1, 0.1)
    assert (t.speed_tolerance, t.trajectory.STOP_SPEED) == (0.05, 0.05)


@pytest.mark.parametrize('name, value', [
    ('distance_tolerance', 0.0), ('distance_tolerance', math.nan),
    ('speed_tolerance', -0.1), ('speed_tolerance', math.inf)])
def test_unusable_tolerances_are_rejected(name, value):
    t = _tracker()
    assert not _set(t, name, value)
    assert (t.trajectory.GOAL_DIS, t.trajectory.STOP_SPEED) == (0.2, 0.5)


# ---------------------------------------------------------------- waypoint_loader

def test_loader_publishes_speeds_before_the_path():
    sent = mock.MagicMock()
    WaypointLoaderNode.publisher_callback(sent)
    names = [c[0] for c in sent.mock_calls]
    assert names.index('speed_pub.publish') < names.index('path_pub.publish')


def test_loader_keeps_a_retraced_leg_and_a_closing_point():
    out_and_back = [0.0, 0.0, 1.0, 2.0, 2.0, 1.0, 0.0]
    loader = SimpleNamespace(csv_data=pd.DataFrame({'x': out_and_back, 'y': 0.0}))
    WaypointLoaderNode._remove_repeated_waypoints(loader)
    assert loader.csv_data['x'].tolist() == [0.0, 1.0, 2.0, 1.0, 0.0]
