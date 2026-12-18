"""Where the horizon reference starts, and the speed rules that come with it.

Under ``reference_start: anchor`` stage 0 of the reference sits ``distance_tolerance``
ahead of the vehicle, so the position cost pulls the vehicle above its speed profile.
Under ``projection`` it starts at the vehicle's own arc length on the path. Without the
anchor's pull the generator needs its own rules to leave a near-zero start, to stop at
and cross each reversal, and to stop at the route end; these tests pin them, together
with the loader's per-leg speed smoothing that feeds them.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from trajectory_following_ros2.utils import filters
from trajectory_following_ros2.utils import trajectory_utils
from trajectory_following_ros2.utils.Trajectory import Trajectory
from trajectory_following_ros2.waypoint_loader import leg_speed_profile

DATA = Path(__file__).resolve().parent.parent / 'data'
CUSP_ROUTES = ['waypoints.csv', 'gosling1_figure8.csv', 'gosling1_loop_laps.csv']
DT, HORIZON, DECEL = 0.05, 25, 3.0


def make_trajectory(xy, speed, start='projection', profile=True):
    t = Trajectory(goal_tolerance=0.2, stop_speed=0.5)
    t.use_speed_profile = profile
    t.min_reference_speed, t.max_reference_speed = 0.3, 1.5
    t.reference_start = start
    t.reference_decel = DECEL
    tc = t.trajectory_key_to_column
    xy = np.asarray(xy, dtype=float)
    t.trajectory = np.zeros((len(xy), len(t.trajectory_keys)))
    t.trajectory[:, tc['x']], t.trajectory[:, tc['y']] = xy[:, 0], xy[:, 1]
    t.trajectory[:, tc['speed']] = speed
    t.trajectory[:, tc['cum_dist']] = trajectory_utils.cumulative_distance_along_path(xy)
    return t


def reference(t, position, target_speed=0.5, **kwargs):
    t.state[0, 0], t.state[0, 1] = position
    _, ref, *_ = t.calc_ref_trajectory(
        state=None, trajectory=None, current_index=None, dt=DT,
        prediction_horizon=HORIZON, target_speed=target_speed,
        compute_auxiliary_waypoints=False, speed_cap=1.5, **kwargs)
    return ref


def straight(step=0.05, length=3.0):
    xs = np.arange(0.0, length + 1e-9, step)
    return np.stack([xs, np.zeros_like(xs)], axis=1)


def out_and_back():
    """+x to 2.0 m at 0.8 m/s, then back 1 m at -0.3 m/s; the cusp is at s = 1.975."""
    xs = np.concatenate([np.arange(0.0, 2.0, 0.05), np.arange(2.0, 0.95, -0.05)])
    speed = np.where(np.arange(len(xs)) < 40, 0.8, -0.3)
    return np.stack([xs, np.zeros_like(xs)], axis=1), speed


def raw_route(name):
    df = pd.read_csv(DATA / name, skipinitialspace=True, encoding='utf-8-sig')
    step = df[['x', 'y']].diff()
    return df[~((step['x'] == 0.0) & (step['y'] == 0.0))].reset_index(drop=True)


def processed_route(name):
    """The route as waypoint_loader publishes it with its default smoothing."""
    df = raw_route(name)
    xy = filters.smooth_and_interpolate_coordinates(
        coordinates=df[['x', 'y']].to_numpy(), method='bspline',
        polynomial_order=3, weight_smooth=0.3)
    vx, _ = leg_speed_profile(xy, df['speed'].to_numpy(), df['vx'].to_numpy(), smooth=True,
                              start_vel=0.0, accel_limit=3.0, time_constant=0.3,
                              deadband=0.05)
    return np.asarray(xy, dtype=float), vx


# ------------------------------------------------------------------- start point

def test_projection_starts_at_the_foot_point_and_anchor_is_unchanged():
    xy = straight()
    t = make_trajectory(xy, 0.5)
    ref = reference(t, (1.23, 0.0))
    assert t.reference_start_effective == 'projection'
    assert ref['cum_dist_ref'][0] == pytest.approx(1.23, abs=1e-9)
    np.testing.assert_allclose(np.diff(ref['cum_dist_ref']), DT * np.abs(ref['vel_ref'][:-1]))

    a = make_trajectory(xy, 0.5, start='anchor')
    target = a.calc_ref_trajectory(
        state=None, trajectory=None, current_index=None, dt=DT,
        prediction_horizon=HORIZON, target_speed=0.5, compute_auxiliary_waypoints=False)
    assert a.reference_start_effective == 'anchor'
    assert a.reference_start_s == pytest.approx(
        a.trajectory[target[0], a.trajectory_key_to_column['cum_dist']])


@pytest.mark.parametrize('lateral', [0.0, 0.3])
def test_start_between_sparse_waypoints_is_the_true_foot_point(lateral):
    xs = np.arange(0.0, 4.0, 0.57)
    t = make_trajectory(np.stack([xs, np.zeros_like(xs)], axis=1), 0.5)
    reference(t, (0.855, lateral))
    assert t.reference_start_s == pytest.approx(0.855, abs=1e-3)


def test_without_a_speed_target_both_settings_give_the_same_reference():
    """Pure pursuit and other callers without target_speed never see the new start."""
    xy = straight()
    refs = {}
    for setting in ('projection', 'anchor'):
        t = make_trajectory(xy, 0.5, start=setting)
        refs[setting] = reference(t, (1.23, 0.0), target_speed=None)
        assert t.reference_start_effective == 'anchor'
    for key in refs['anchor']:
        assert np.array_equal(refs['anchor'][key], refs['projection'][key])


def test_profile_off_falls_back_to_the_anchor():
    xy, speed = out_and_back()
    refs = {}
    for setting in ('projection', 'anchor'):
        t = make_trajectory(xy, speed, start=setting, profile=False)
        refs[setting] = reference(t, (1.5, 0.0), target_speed=0.8)
        assert t.reference_start_effective == 'anchor'
    for key in refs['anchor']:
        assert np.array_equal(refs['anchor'][key], refs['projection'][key])


def test_delay_prediction_moves_the_start_along_track_only():
    xy, speed = out_and_back()
    t = make_trajectory(xy, speed)
    reference(t, (1.0, 0.0), target_speed=0.8)
    base = t.reference_start_s
    reference(t, (1.0, 0.0), target_speed=0.8, predicted_position=np.array([1.05, 0.0]),
              prediction_reach=0.1)
    assert t.reference_start_s == pytest.approx(base + 0.05, abs=1e-9)
    reference(t, (1.0, 0.0), target_speed=0.8, predicted_position=np.array([1.0, 0.2]),
              prediction_reach=0.1)
    assert t.reference_start_s == pytest.approx(base, abs=1e-9)
    # A prediction past the reversal clamps at the cusp. The vehicle approaches from
    # 1.8 m: x = 1.9 lies on both legs, and a first fix there may take either.
    t = make_trajectory(xy, speed)
    reference(t, (1.8, 0.0), target_speed=0.8)
    reference(t, (1.9, 0.0), target_speed=0.8, predicted_position=np.array([2.05, 0.0]),
              prediction_reach=0.2)
    assert t.reference_start_s == pytest.approx(1.975, abs=1e-9)


def test_start_pile_is_lifted_to_creep_speed():
    """The recorded start of waypoints.csv creeps ~0.2 m at ~0.01 m/s."""
    df = raw_route('waypoints.csv')
    xy, vx = df[['x', 'y']].to_numpy(), df['vx'].to_numpy()
    t = make_trajectory(xy, vx)
    ref = reference(t, xy[0], target_speed=float(vx[0]))
    assert np.all(np.abs(ref['vel_ref']) >= 0.3 - 1e-9)
    assert ref['cum_dist_ref'][-1] > 0.3, 'the horizon must leave the pile'
    # Control: the anchor start reproduces the stall this fixes.
    a = make_trajectory(xy, vx, start='anchor')
    assert np.max(np.abs(reference(a, xy[0], target_speed=float(vx[0]))['vel_ref'])) < 0.05


# ------------------------------------------------------------------ directed legs

@pytest.mark.parametrize('name', CUSP_ROUTES)
def test_each_processed_route_has_one_reversal_where_it_was_recorded(name):
    def cusp_xy(xy, vx):
        cum = trajectory_utils.cumulative_distance_along_path(xy)
        starts, _, signs, _ = trajectory_utils.directed_legs(cum, vx)
        assert list(signs) == [1.0, -1.0]
        return np.array([np.interp(starts[1], cum, xy[:, k]) for k in (0, 1)])

    raw = raw_route(name)
    # Smoothing shortens the arc, so the two cusps are compared by position.
    raw_cusp = cusp_xy(raw[['x', 'y']].to_numpy(), raw['vx'].to_numpy())
    assert np.linalg.norm(cusp_xy(*processed_route(name)) - raw_cusp) < 0.2


def test_a_short_reverse_blip_is_not_a_leg():
    s = np.arange(0.0, 3.0, 0.01)
    v = np.where((s > 1.5) & (s < 1.55), -0.3, 0.5)
    _, ends, signs, _ = trajectory_utils.directed_legs(s, v)
    assert list(signs) == [1.0] and ends[0] == s[-1]


@pytest.mark.parametrize('name', CUSP_ROUTES + ['carla_waypoints_town01_07072026.csv'])
def test_loader_profile_stops_each_leg_and_keeps_reverse_below_its_recording(name):
    raw = raw_route(name)
    xy, vx = processed_route(name)
    assert vx[-1] == 0.0
    if name in CUSP_ROUTES:
        raw_peak = np.max(np.abs(raw['vx'].to_numpy()[raw['vx'].to_numpy() < -0.05]))
        assert np.max(-vx[vx < 0.0]) <= raw_peak + 1e-9
        cum = trajectory_utils.cumulative_distance_along_path(xy)
        _, ends, _, _ = trajectory_utils.directed_legs(cum, vx)
        at_cusp = np.argmin(np.abs(cum - ends[0]))
        assert abs(vx[at_cusp]) < 0.15


# ----------------------------------------------------------------- crossing a cusp

def cusp_fixtures():
    xy, speed = out_and_back()
    yield 'synthetic', xy, speed
    for name in CUSP_ROUTES:
        yield name, *processed_route(name)
    df = raw_route('waypoints.csv')
    yield 'waypoints.csv (raw)', df[['x', 'y']].to_numpy(), df['vx'].to_numpy()


@pytest.mark.parametrize('short_by', [0.2, 0.01])
@pytest.mark.parametrize('label, xy, speed', list(cusp_fixtures()),
                         ids=lambda v: v if isinstance(v, str) else '')
def test_reference_stops_at_and_crosses_the_cusp(label, xy, speed, short_by):
    cum = np.asarray(trajectory_utils.cumulative_distance_along_path(xy))
    legs = trajectory_utils.directed_legs(cum, speed)
    cusp, sign_in, sign_out = legs[1][0], legs[2][0], legs[2][1]
    t = make_trajectory(xy, speed)
    tc = t.trajectory_key_to_column
    ref = trajectory_utils.generate_reference_trajectory_by_interpolation(
        t.trajectory, np.array([[0.0, 0.0, 0.0, 0.0]]), 0, tc, horizon=HORIZON,
        v_target=float(speed[0]), dt=DT, a_lat_max=3.0, use_speed_profile=True,
        v_min=0.3, v_max=1.5, start_arc_length=cusp - short_by, speed_cap=1.5,
        decel_limit=DECEL, legs=legs)
    s, v = ref['cum_dist_ref'][:-1], ref['vel_ref'][:-1]
    before = s < cusp
    assert ref['cum_dist_ref'][-1] > cusp, 'the reference stalled short of the cusp'
    assert np.all(np.sign(v[before]) == sign_in) and np.all(np.sign(v[~before]) == sign_out)
    envelope = np.sqrt(2.0 * DECEL * (cusp - s[before]))
    assert np.all(np.abs(v[before]) <= envelope + 1e-9)
    if label.endswith('(raw)'):
        assert np.max(np.abs(v[~before])) <= 0.24 + 1e-3  # raw reverse-leg peak


def test_no_start_arc_length_is_the_previous_generator():
    xy, speed = out_and_back()
    t = make_trajectory(xy, speed)
    args = (t.trajectory, np.array([[1.0, 0.0, 0.0, 0.0]]), 20, t.trajectory_key_to_column)
    kw = dict(horizon=8, v_target=0.8, dt=DT, a_lat_max=3.0, use_speed_profile=True,
              v_min=0.3, v_max=1.0)
    old = trajectory_utils.generate_reference_trajectory_by_interpolation(*args, **kw)
    new = trajectory_utils.generate_reference_trajectory_by_interpolation(
        *args, start_arc_length=None, speed_cap=1.5, decel_limit=DECEL, **kw)
    for key in old:
        assert np.array_equal(old[key], new[key])


# --------------------------------------------------------------------- route end

def drive_to_end(t, target_speed, ticks=600):
    """Ideal kinematic rollout along +x at the reference's stage-0 speed.

    Returns the speed the vehicle had when end_of_path fired, or None if it never did.
    """
    x, speed = 0.0, 0.0
    for _ in range(ticks):
        ref = reference(t, (x, 0.0), target_speed=target_speed)
        if ref is None:
            return speed if t.projection_status == 'end_of_path' else None
        speed = float(ref['vel_ref'][0])
        x += speed * DT
    return None


def test_last_lap_brakes_into_the_terminator_and_a_continuing_lap_does_not():
    xy = straight()
    last = make_trajectory(xy, 1.5)
    arrival = drive_to_end(last, 1.5)
    assert arrival is not None
    margin = 0.05 + 0.05  # m = max(0.05, gap), plus up to one gap of trigger offset
    assert arrival <= np.sqrt(2.0 * DECEL * margin) + 1e-9
    continuing = make_trajectory(xy, 1.5)
    continuing.stop_at_end = False
    assert drive_to_end(continuing, 1.5) == pytest.approx(1.5)


@pytest.mark.parametrize('stop_at_end', [True, False])
def test_a_stationary_tail_cannot_strand_the_vehicle(stop_at_end):
    xy = straight(length=3.0)
    speed = np.where(xy[:, 0] < 2.2, 0.5, 0.0)  # last 0.8 m recorded at rest
    t = make_trajectory(xy, speed)
    t.stop_at_end = stop_at_end
    assert drive_to_end(t, 0.5) is not None


def test_reset_progress_clears_the_foot_point():
    t = make_trajectory(straight(), 0.5)
    reference(t, (1.23, 0.0))
    assert t.projection_arc_length is not None
    t.reset_progress()
    assert t.projection_arc_length is None
    reference(t, (0.4, 0.0))
    assert t.reference_start_s == pytest.approx(0.4, abs=1e-9)


# ------------------------------------------------------------- live parameter

def _tracker():
    from trajectory_following_ros2.base_tracker import BaseTrajectoryTracker

    class _Tracker(BaseTrajectoryTracker):
        def _init_solver(self):
            return None

    t = _Tracker.__new__(_Tracker)
    logger = mock.MagicMock()
    t.get_logger = lambda: logger
    t.trajectory = make_trajectory(straight(), 0.5)
    t.trajectory.projection_arc_length = 1.0
    t.reference_start = 'projection'
    t.use_speed_profile, t.max_lateral_accel, t.min_reference_speed = True, 3.0, 0.3
    t.arclength_index_advance, t.projection_window = True, 5.0
    t.MIN_SPEED, t.MAX_SPEED, t.MAX_ACCEL, t.MAX_DECEL = -1.5, 1.5, 3.0, -3.0
    t.distance_tolerance, t.speed_tolerance = 0.2, 0.5
    return t


def _set(t, *pairs):
    params = [SimpleNamespace(name=n, value=v) for n, v in pairs]
    return t.parameter_change_callback(params).successful


def test_live_reference_start_change_applies_and_clears_the_foot_point():
    t = _tracker()
    assert _set(t, ('reference_start', 'anchor'))
    assert t.reference_start == t.trajectory.reference_start == 'anchor'
    assert t.trajectory.projection_arc_length is None


def test_rejected_batch_or_value_leaves_the_reference_start_alone():
    t = _tracker()
    assert not _set(t, ('reference_start', 'anchor'), ('distance_tolerance', 0.0))
    assert not _set(t, ('reference_start', 'nearest'))
    assert t.reference_start == t.trajectory.reference_start == 'projection'
    assert t.trajectory.projection_arc_length == 1.0
