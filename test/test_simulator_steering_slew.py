"""Simulator actuation: the steering slew limit, the first-order lag and held commands.

The slew limit is measured from the applied steering, not the last command. All are
exercised through stand-ins carrying only the attributes they read, without ROS.
"""
import math
from unittest import mock

import numpy as np
import pytest

from trajectory_following_ros2.simulator.base_simulator import BaseSimulator

RATE = 3.2   # rad/s
DT = 0.05    # s
STEP = RATE * DT


class _Stub:
    def __init__(self, rate=RATE, dt=DT):
        self.MAX_STEER_RATE = rate
        self.sample_time = dt
        self._delta_slewed = 0.0

    slew = BaseSimulator._slew_steering


def test_held_command_slews_one_step_per_call_without_a_jump():
    """Commands 0, 1, 1, ... must ramp; the old clamp jumped to 1.0 on the third."""
    s = _Stub()
    applied = [s.slew(c) for c in (0.0, 1.0, 1.0, 1.0)]
    assert applied[0] == 0.0
    assert applied[1:] == pytest.approx([STEP, 2 * STEP, 3 * STEP])


def test_several_sim_steps_per_command_keep_converging():
    """With the simulator stepping 4x per command, the steering never stalls."""
    s = _Stub()
    applied = [s.slew(0.5) for _ in range(4)]
    assert applied == pytest.approx([STEP, 2 * STEP, 3 * STEP, 0.5])
    assert s.slew(0.5) == pytest.approx(0.5)


def test_reverse_direction_is_limited_too():
    s = _Stub()
    s._delta_slewed = 0.3
    assert s.slew(-0.3) == pytest.approx(0.3 - STEP)
    assert s.slew(-0.3) == pytest.approx(0.3 - 2 * STEP)


def test_command_within_one_step_is_reached_exactly():
    s = _Stub()
    assert s.slew(0.1) == 0.1
    assert s.slew(0.1) == 0.1


@pytest.mark.parametrize('tau', [0.01, 0.05, 0.2])
def test_simulator_lag_matches_the_continuous_response(tau):
    """A held step must follow 1 - exp(-t/tau) at every sample, for any tau."""
    sim = mock.MagicMock()
    sim.step_on_command = False
    sim.sample_time, sim._tau_steer, sim._tau_accel = 0.05, tau, tau
    sim._delta_actual = sim._accel_actual = 0.0
    sim._track_speed_cmd = False
    sim.uk = np.array([[2.0], [0.3]])
    sim.zk = np.zeros((4, 1))
    sim.WHEELBASE = 0.256
    sim._slew_steering = lambda delta: delta
    sim._step = lambda x, u: np.zeros(4)
    for k in range(1, 6):
        BaseSimulator.update_timer_callback(sim)
        expected = 1.0 - math.exp(-k * 0.05 / tau)
        assert sim._delta_actual == pytest.approx(0.3 * expected)
        assert sim._accel_actual == pytest.approx(2.0 * expected)


def _drive_speed_command(sim_steps_per_command, v0, v_cmd, tau=0.0, accel=0.0, commands=12):
    """Speeds after each simulator step when every command is held for several steps."""
    sim = mock.MagicMock()
    sim.step_on_command = False
    sim.sample_time, sim._tau_steer, sim._tau_accel = DT, 0.0, tau
    sim._accel_actual = sim._delta_actual = 0.0
    sim.uk, sim.u_prev = np.zeros((2, 1)), np.zeros((2, 1))
    sim.zk = np.array([[0.0], [0.0], [v0], [0.0]])
    sim.speed, sim.WHEELBASE = v0, 0.256
    sim._slew_steering = lambda delta: delta
    sim._step = lambda x, u: x + np.array([0.0, 0.0, u[0] * DT, 0.0])
    msg = mock.MagicMock()
    msg.drive.speed, msg.drive.acceleration, msg.drive.steering_angle = v_cmd, accel, 0.0
    speeds = []
    for _ in range(commands):
        BaseSimulator.ackermann_cmd_callback(sim, msg)
        for _ in range(sim_steps_per_command):
            BaseSimulator.update_timer_callback(sim)
            speeds.append(sim.speed)
    return np.array(speeds)


@pytest.mark.parametrize('steps', [1, 2, 3, 4])
@pytest.mark.parametrize('v0, v_cmd', [(0.66, 0.0), (-0.66, 0.0), (0.0, 1.0)])
def test_speed_command_held_over_several_steps_does_not_overshoot(steps, v0, v_cmd):
    """Late commands must not turn a stop into a reversal or a runaway."""
    speeds = _drive_speed_command(steps, v0, v_cmd)
    assert speeds == pytest.approx(v_cmd, abs=1e-9)


@pytest.mark.parametrize('steps', [1, 3])
@pytest.mark.parametrize('tau', [0.05, 0.2])
def test_speed_command_settles_with_acceleration_lag(steps, tau):
    speeds = _drive_speed_command(steps, 0.66, 0.0, tau=tau, commands=60)
    assert np.abs(speeds).max() <= 0.66
    assert speeds[-1] == pytest.approx(0.0, abs=1e-3)


def test_acceleration_command_is_held_between_commands():
    """A nonzero acceleration is applied as sent; only speed-only commands track speed."""
    speeds = _drive_speed_command(3, 0.0, 0.1, accel=1.0, commands=2)
    assert speeds == pytest.approx(DT * np.arange(1, 7))
