"""Simulator actuation: the steering slew limit and the first-order lag.

The slew limit is measured from the applied steering, not the last command. Both are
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
