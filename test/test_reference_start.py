"""The loader's per-leg speed smoothing and the directed legs it is built on.

A recorded route that drives forward and then backs up is one path with two directed legs.
Its speed profile must be smoothed one leg at a time, from rest after each reversal and
braked to rest at each leg end, or the forward speed is carried onto the reverse leg.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trajectory_following_ros2.utils import filters
from trajectory_following_ros2.utils import trajectory_utils
from trajectory_following_ros2.waypoint_loader import leg_speed_profile

DATA = Path(__file__).resolve().parent.parent / 'data'
CUSP_ROUTES = ['waypoints.csv', 'gosling1_figure8.csv', 'gosling1_loop_laps.csv']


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
