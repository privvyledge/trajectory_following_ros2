"""Pure Pursuit speed loop: the PID output is an acceleration, not the speed to send.

Publishing the PID output itself as the speed has loop gain -Kp on a vehicle that
reaches the commanded speed within a tick, so the default Kp of 2 oscillated between
the speed limits. Exercised through a stand-in carrying only the attributes it reads.
"""
import numpy as np
import pytest

from trajectory_following_ros2.ackermann_purepursuit import AckermannPurePursuit

DT = 0.05


class _Stub:
    def __init__(self, kp=2.0, ki=0.2, kd=0.0, max_accel=3.0, max_decel=-3.0, max_speed=1.5):
        self.speed_Kp, self.speed_Ki, self.speed_Kd = kp, ki, kd
        self._speed_Pterm = self._speed_Iterm = self._speed_Dterm = 0.0
        self._speed_last_error = None
        self.sample_time = DT
        self.MAX_ACCEL, self.MAX_DECEL = max_accel, max_decel
        self.MIN_SPEED, self.MAX_SPEED = -max_speed, max_speed

    _pid_speed = AckermannPurePursuit._pid_speed
    speed_command = AckermannPurePursuit._speed_command


def _track(target, v0=0.0, ticks=200, **kw):
    """Close the loop on a vehicle that reaches the commanded speed by the next tick."""
    s, v, out = _Stub(**kw), v0, []
    for _ in range(ticks):
        accel, v_cmd = s.speed_command(target, v)
        out.append((accel, v_cmd))
        v = v_cmd
    return np.array(out)


@pytest.mark.parametrize('target, v0', [(0.5, 0.0), (-0.5, 0.0), (1.2, 0.0), (0.0, 0.8)])
@pytest.mark.parametrize('kp', [0.5, 2.0, 10.0, 1.0 / DT])
def test_proportional_loop_converges_without_overshoot(target, v0, kp):
    """The old loop oscillated between the speed limits for any Kp > 1; now up to Kp = 1/dt."""
    v = _track(target, v0=v0, kp=kp, ki=0.0)[:, 1]
    assert v[-1] == pytest.approx(target, abs=0.01)
    assert np.max(np.sign(target - v0) * (v - target)) <= 1e-9


@pytest.mark.parametrize('target, v0', [(0.5, 0.0), (-0.5, 0.0), (1.2, 0.0), (0.0, 0.8)])
def test_default_gains_overshoot_little_and_settle(target, v0):
    """The integral term adds a small overshoot that decays at Ki/Kp; nothing rings."""
    v = _track(target, v0=v0)[:, 1]
    step = abs(target - v0)
    assert np.max(np.sign(target - v0) * (v - target)) <= 0.05 * step
    assert abs(v[-1] - target) <= 0.03 * step


def test_acceleration_and_speed_limits_hold():
    out = _track(1.2, v0=-1.0, max_accel=1.0, kp=50.0)
    assert out[:, 0].max() <= 1.0 + 1e-12 and out[:, 0].min() >= -3.0 - 1e-12
    assert np.all(np.diff(out[:, 1]) <= 1.0 * DT + 1e-12)
    assert np.abs(out[:, 1]).max() <= 1.5


def test_published_speed_is_one_acceleration_step_from_the_measurement():
    s = _Stub()
    accel, v_cmd = s.speed_command(0.5, 0.2)
    assert accel > 0.0
    assert v_cmd == pytest.approx(0.2 + accel * DT)
