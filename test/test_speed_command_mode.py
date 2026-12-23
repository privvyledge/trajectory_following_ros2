"""speed_command_mode: how the published speed is formed from a solve.

'state' publishes the plan's one-step speed (measured + a0*dt); 'integrated' advances
the last published speed by a0*dt, so a vehicle with its own speed loop sees a ramp at
the planned acceleration. Exercised on stand-ins carrying only what the helper reads.
"""
from unittest import mock

from builtin_interfaces.msg import Time
import numpy as np
import pytest

from trajectory_following_ros2.base_tracker import BaseTrajectoryTracker

DT = 0.05
A = 2.5


def _tracker(mode='integrated', lead=0.5, last=0.0):
    t = mock.MagicMock()
    t.speed_command_mode, t.speed_command_max_lead = mode, lead
    t.sample_time, t._speed_setpoint = DT, last
    return t


def _command(t, state_speed, accel):
    """One tick: form the command, then 'publish' it as the base of the next."""
    v = BaseTrajectoryTracker._speed_command(t, state_speed, accel)
    t._speed_setpoint = v
    return v


def test_state_mode_publishes_the_plan_speed():
    t = _tracker(mode='state', last=0.7)
    assert BaseTrajectoryTracker._speed_command(t, 0.3, A) == pytest.approx(0.3)


def test_integrated_command_ramps_from_rest_until_the_lead_cap():
    """A car that has not moved yet still sees a rising command, up to state + lead."""
    t = _tracker()
    state = A * DT                       # measured speed stays 0: state = 0 + a*dt
    cmds = [_command(t, state, A) for _ in range(8)]
    expected = np.minimum(A * DT * np.arange(1, 9), state + 0.5)
    assert cmds == pytest.approx(expected)


def test_integrated_steps_never_exceed_the_planned_acceleration():
    """Within the band every change is |a0|*dt, so a 2.5 m/s^2 limiter leaves it alone."""
    t = _tracker(lead=1.0)
    rng = np.random.default_rng(0)
    prev = 0.0
    for _ in range(200):
        a = rng.uniform(-A, A)
        state = prev + rng.uniform(-0.2, 0.2) + a * DT   # noisy odometry
        v = _command(t, state, a)
        if abs(v - prev) > A * DT + 1e-12:
            # Only the lead clamp or the zero guard may move it further.
            assert (abs(v - state) == pytest.approx(1.0) or v == 0.0)
        prev = v


def test_stop_does_not_turn_into_a_reverse_command():
    """Braking while the car still rolls forward: the command stops at zero."""
    t = _tracker(last=0.1)
    cmds = [_command(t, 0.3, -A) for _ in range(4)]
    assert cmds[0] == pytest.approx(0.0)   # 0.1 - 0.125 would cross zero
    assert all(c == 0.0 for c in cmds)


def test_zero_plan_speed_holds_zero():
    t = _tracker(last=0.0)
    assert _command(t, 0.0, -A) == 0.0


def test_reverse_follows_once_the_plan_goes_negative():
    t = _tracker(last=0.0)
    cmds = [_command(t, -A * DT, -A) for _ in range(3)]
    assert cmds == pytest.approx([-0.125, -0.25, -0.375])


def test_command_is_pulled_up_when_the_car_runs_ahead_of_it():
    """Lead clamp from below: a car pushed faster than the command is not braked hard."""
    t = _tracker(last=0.2)
    assert _command(t, 1.0, 0.0) == pytest.approx(0.5)


def test_obstacles_or_a_latched_hold_fall_back_to_the_state_speed():
    """The safety envelope judges the proposal; the published speed must match it."""
    t = _tracker(last=0.6)
    v = BaseTrajectoryTracker._speed_command(t, 0.3, A, obstacle_active=True)
    assert v == pytest.approx(0.3)
    assert BaseTrajectoryTracker._speed_command(t, 0.3, A) == pytest.approx(0.6 + A * DT)


def _publisher(rate=0.0, setpoint=0.0, last_time=None):
    """A stand-in that runs the real publish and setpoint tracking."""
    t = mock.MagicMock()
    t.speed_command_rate_limit = rate
    t._speed_setpoint, t._last_command_time = setpoint, last_time
    t._ACTUATOR_LIMIT_MAX_GAP_S = BaseTrajectoryTracker._ACTUATOR_LIMIT_MAX_GAP_S
    t.delta_cmd, t.acc_cmd = 0.0, 0.0
    t.delta_rate_cmd = t.jerk_cmd = None
    t.solution_time, t.robot_frame = 0.0, 'base_link'
    now = t.get_clock.return_value.now.return_value
    now.to_msg.return_value = Time()
    now.nanoseconds = 0
    t._track_speed_setpoint = (
        lambda v: BaseTrajectoryTracker._track_speed_setpoint(t, v))
    t._publish_command = lambda: BaseTrajectoryTracker._publish_command(t)
    return t, now


def _publish(t, now, seconds, speed):
    now.nanoseconds = int(round(seconds * 1e9))
    t.velocity_cmd = speed
    BaseTrajectoryTracker._publish_command(t)


def test_without_an_actuator_limit_the_base_is_what_was_published():
    t, now = _publisher(setpoint=0.66, last_time=0.0)
    _publish(t, now, 0.05, 0.42)
    assert t._speed_setpoint == pytest.approx(0.42)
    now.nanoseconds = int(0.1e9)
    BaseTrajectoryTracker._publish_zero_command(t)
    assert t._speed_setpoint == 0.0


def test_a_zero_command_only_drops_the_limited_setpoint_by_rate_times_dt():
    """ackermann_to_vesc ramps a zero command; so must the integration base."""
    t, now = _publisher(rate=2.5, setpoint=0.66, last_time=0.0)
    now.nanoseconds = int(0.05e9)
    BaseTrajectoryTracker._publish_zero_command(t)
    assert t._speed_setpoint == pytest.approx(0.66 - 2.5 * 0.05)
    # The next integrated command continues from the car's setpoint, not from 0.
    t.speed_command_mode, t.speed_command_max_lead, t.sample_time = 'integrated', 0.5, DT
    v = BaseTrajectoryTracker._speed_command(t, 0.6, A)
    assert v == pytest.approx(0.66 - 2.5 * 0.05 + A * DT)


def test_first_command_and_one_after_a_long_gap_pass_unlimited():
    t, now = _publisher(rate=2.5, setpoint=0.0, last_time=None)
    _publish(t, now, 0.0, 1.0)
    assert t._speed_setpoint == pytest.approx(1.0)
    _publish(t, now, 0.2, 0.0)                 # limited: 1.0 - 2.5 * 0.2
    assert t._speed_setpoint == pytest.approx(0.5)
    _publish(t, now, 1.2, -1.0)                # 1.0 s gap: unlimited
    assert t._speed_setpoint == pytest.approx(-1.0)
