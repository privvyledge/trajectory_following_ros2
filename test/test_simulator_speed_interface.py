"""Simulator speed interface: the plant follows drive.speed the way a VESC stack does.

Exercised through mock stand-ins carrying only the attributes the simulator reads,
without ROS, like test_simulator_steering_slew.py.
"""
import collections
import math
from unittest import mock

import numpy as np
import pytest

from trajectory_following_ros2.simulator.base_simulator import BaseSimulator

DT = 0.05


def _speed_sim(v0=0.0, rate_limit=0.0, delay=0.0, tau=0.0, step_on_command=True):
    sim = mock.MagicMock()
    sim.step_on_command = step_on_command
    sim.sample_time, sim._tau_steer, sim._tau_accel = DT, 0.0, 0.0
    sim._command_interface = 'speed'
    sim._speed_rate_limit, sim._tau_speed = rate_limit, tau
    # A previous command at v0 arrived at t = 0, so the limiter is armed.
    sim._speed_cmd_limited, sim._last_speed_cmd_time = v0, 0.0
    sim._SPEED_LIMIT_MAX_GAP = BaseSimulator._SPEED_LIMIT_MAX_GAP
    n_delay = int(round(delay / DT))
    sim._speed_delay_line = collections.deque([v0] * (n_delay + 1), maxlen=n_delay + 1)
    sim._accel_actual = sim._delta_actual = 0.0
    sim.uk, sim.u_prev = np.zeros((2, 1)), np.zeros((2, 1))
    sim.zk = np.array([[0.0], [0.0], [v0], [0.0]])
    sim.speed, sim.WHEELBASE = v0, 0.256
    sim._slew_steering = lambda delta: delta
    sim._step = lambda x, u: x + np.array([0.0, 0.0, u[0] * DT, 0.0])
    # Bind the helpers under test so the callbacks reach the real implementations.
    sim._rate_limit_speed_command = lambda v: BaseSimulator._rate_limit_speed_command(sim, v)
    sim._speed_loop_acceleration = lambda: BaseSimulator._speed_loop_acceleration(sim)
    sim.get_clock.return_value.now.return_value.nanoseconds = 0
    return sim


def _command(sim, speed, accel=0.0):
    msg = mock.MagicMock()
    msg.drive.speed, msg.drive.acceleration, msg.drive.steering_angle = speed, accel, 0.0
    BaseSimulator.ackermann_cmd_callback(sim, msg)


def _run(sim, commands):
    """Send each command and step once; return the speed after every step."""
    speeds = []
    for c in commands:
        _command(sim, c)
        BaseSimulator.update_timer_callback(sim)
        speeds.append(sim.speed)
    return np.array(speeds)


def test_speed_interface_ignores_the_acceleration_field():
    """A VESC stack forwards the speed only; a non-zero acceleration must not drive it."""
    sim = _speed_sim()
    _command(sim, 0.5, accel=3.0)
    BaseSimulator.update_timer_callback(sim)
    assert sim.speed == pytest.approx(0.5)
    _command(sim, 0.5, accel=3.0)
    BaseSimulator.update_timer_callback(sim)
    assert sim.speed == pytest.approx(0.5)  # held, not integrated at 3 m/s^2


def test_rate_limit_ramps_a_step_command():
    speeds = _run(_speed_sim(rate_limit=2.5), [1.0] * 10)
    assert speeds == pytest.approx(np.minimum(2.5 * DT * np.arange(1, 11), 1.0))


def test_rate_limit_is_symmetric_and_passes_through_zero():
    sim = _speed_sim(v0=0.25, rate_limit=2.5)
    speeds = _run(sim, [-0.25] * 5)
    assert speeds == pytest.approx([0.125, 0.0, -0.125, -0.25, -0.25])


def test_rate_limit_uses_elapsed_time_between_commands_when_free_running():
    sim = _speed_sim(rate_limit=2.5, step_on_command=False)
    clock = sim.get_clock.return_value.now.return_value
    clock.nanoseconds = int(0.05e9)          # 50 ms after the previous command
    _command(sim, 1.0)
    assert sim.velocity_cmd == pytest.approx(0.125)
    clock.nanoseconds = int(0.25e9)          # next command 0.2 s later
    _command(sim, 1.0)
    assert sim.velocity_cmd == pytest.approx(0.125 + 2.5 * 0.2)


def test_first_command_passes_unlimited_like_the_driver():
    sim = _speed_sim(rate_limit=2.5)
    sim._last_speed_cmd_time = None
    _command(sim, 1.0)
    assert sim.velocity_cmd == pytest.approx(1.0)


def test_command_after_a_one_second_gap_passes_unlimited():
    sim = _speed_sim(rate_limit=2.5, step_on_command=False)
    clock = sim.get_clock.return_value.now.return_value
    clock.nanoseconds = int(0.2e9)
    _command(sim, 1.0)
    assert sim.velocity_cmd == pytest.approx(2.5 * 0.2)
    clock.nanoseconds = int(1.21e9)          # 1.01 s later: limiter skipped
    _command(sim, -1.0)
    assert sim.velocity_cmd == pytest.approx(-1.0)


def test_transport_delay_holds_the_old_command_for_whole_steps():
    speeds = _run(_speed_sim(delay=0.1), [0.8] * 5)
    assert speeds == pytest.approx([0.0, 0.0, 0.8, 0.8, 0.8])


@pytest.mark.parametrize('tau', [0.05, 0.11, 0.3])
def test_speed_loop_follows_the_first_order_response(tau):
    speeds = _run(_speed_sim(tau=tau), [1.0] * 8)
    expected = 1.0 - np.exp(-DT * np.arange(1, 9) / tau)
    assert speeds == pytest.approx(expected)


def test_delay_and_lag_combine():
    tau = 0.11
    speeds = _run(_speed_sim(delay=0.05, tau=tau), [1.0] * 6)
    expected = [0.0] + list(1.0 - np.exp(-DT * np.arange(1, 6) / tau))
    assert speeds == pytest.approx(expected)


def test_acceleration_interface_is_unchanged():
    """The default interface still applies a non-zero acceleration as sent."""
    sim = _speed_sim(step_on_command=False)  # free-running: the command is held
    sim._command_interface = 'acceleration'
    _command(sim, 0.1, accel=1.0)
    for _ in range(3):
        BaseSimulator.update_timer_callback(sim)
    assert sim.speed == pytest.approx(3 * DT * 1.0)


def test_invalid_interface_is_rejected():
    sim = mock.MagicMock()
    values = {'command_interface': 'torque', 'update_rate': 20.0, 'max_steer': 30.0,
              'min_steer': -30.0, 'max_steer_rate': 180.0, 'speed_rate_limit': 0.0,
              'speed_loop_delay': 0.0, 'speed_loop_time_constant': 0.0}
    sim.get_parameter.side_effect = lambda name: mock.MagicMock(value=values.get(name, 0.0))
    with pytest.raises(ValueError, match='command_interface'):
        BaseSimulator._read_parameters(sim)


def test_first_order_lag_reaches_ninety_percent_at_the_expected_time():
    """t90 = delay + tau * ln(10): the quantity fitted to the car's step data."""
    delay, tau = 0.05, 0.11
    speeds = _run(_speed_sim(delay=delay, tau=tau), [1.0] * 20)
    k90 = int(np.argmax(speeds >= 0.9)) + 1
    assert k90 * DT == pytest.approx(delay + tau * math.log(10.0), abs=DT)
