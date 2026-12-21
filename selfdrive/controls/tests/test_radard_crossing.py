"""radard's low speed override leaves out traffic crossing ahead that is out of the way before the car can get there
(FrogPilot; see CROSSING_LATERAL_SPEED in selfdrive/controls/radard.py)"""
from types import SimpleNamespace

import numpy as np
import pytest

from cereal import log
from openpilot.selfdrive.controls import radard
from openpilot.selfdrive.controls.radard import KalmanParams, Track, get_lead

RADAR_TS = 0.05
KALMAN = KalmanParams(RADAR_TS)


def drive(points, v_ego=1.0):
  """points: (dRel, yRel, vRel) per radar frame for one track. Returns potential_low_speed_lead per frame."""
  track = None
  out = []
  for d_rel, y_rel, v_rel in points:
    if track is None:
      track = Track(1, v_rel + v_ego, KALMAN)
    track.update(d_rel, y_rel, v_rel, v_rel + v_ego, True)
    out.append(track.potential_low_speed_lead(v_ego))
  return np.array(out), track


def crossing(lateral_speed, d_rel, v_rel, y_start=None, seconds=3.0):
  # by default seen from far enough to the side to have LOW_SPEED_LEAD_HISTORY before it gets to the corridor, as the radar
  # sees crossing traffic (route 00000138's track 6010 had it); a track that appears closer is taken as stock
  if y_start is None:
    y_start = max(4.0, radard.LOW_SPEED_LEAD_HALF_WIDTH + abs(lateral_speed) * (radard.LOW_SPEED_LEAD_HISTORY + 0.1))
  n = int(seconds / RADAR_TS)
  ys = y_start - np.sign(y_start) * abs(lateral_speed) * RADAR_TS * np.arange(n)
  return [(d_rel, float(y), v_rel) for y in ys]


def in_corridor(points):
  return np.array([abs(y) < radard.LOW_SPEED_LEAD_HALF_WIDTH for _, y, _ in points])


class TestCrossingTraffic:
  def test_history_length(self):
    track = Track(1, 0., KALMAN)
    assert track.y_rel_history.maxlen == 11  # 0.5 s at 20 Hz
    for _ in range(10):
      track.update(10., 0., -1., 0., True)
      assert track.lateral_speed() is None
    track.update(10., 0., -1., 0., True)
    assert track.lateral_speed() == pytest.approx(0.)

  @pytest.mark.parametrize("speed", [-7.0, -3.0, 2.5, 5.0])
  def test_lateral_speed(self, speed):
    _, track = drive([(10., 2. + speed * RADAR_TS * i, -1.) for i in range(20)])
    assert track.lateral_speed() == pytest.approx(speed)

  def test_stationary_in_path_kept(self):
    # a parked car or a wall ahead: the lead, as stock
    rng = np.random.default_rng(0)
    points = [(8. - 0.05 * i, 0.2 + rng.normal(0., 0.1), -1.0) for i in range(100)]
    out, _ = drive(points)
    assert out.all()

  @pytest.mark.parametrize("seed", range(5))
  def test_noisy_lead_in_lane_kept(self, seed):
    # radar noise on a lead in the lane (route 00000138: up to ~1.7 m/s lateral speed over 0.5 s) never reads as crossing
    rng = np.random.default_rng(seed)
    y = np.clip(np.cumsum(rng.normal(0., 0.03, 400)) + rng.normal(0., 0.15, 400), -0.9, 0.9)
    out, _ = drive([(6., float(yy), -0.5) for yy in y])
    assert out.all()

  @pytest.mark.parametrize("lateral_speed", [3.0, 5.0, 7.0, 10.0])
  def test_crossing_traffic_left_out(self, lateral_speed):
    # a car or cyclist crossing 10 m ahead while the car creeps at 1 m/s: out of the corridor long before the car gets there
    points = crossing(lateral_speed, 10., -1.6)
    out, _ = drive(points, v_ego=1.0)
    assert in_corridor(points).any()
    assert not out.any()

  def test_route_138_crossing(self):
    # radar track 6010 on route 00000138--39899b579c (t=651 s): ~7 m/s across, 10 m ahead, while creeping at ~1 m/s;
    # it was the lead for 0.5 s and the car stopped at -3.5 m/s^2. Logged at 10 Hz, resampled to the radar's 20 Hz
    t = np.array([650.53, 650.93, 651.03, 651.13, 651.24, 651.34, 651.44, 651.55, 651.65, 651.76, 651.87, 651.98, 652.08, 652.19])
    y = np.array([4.6, 2.8, 2.2, 1.6, 1.0, 0.3, 0.0, -0.6, -0.6, -0.8, -1.1, -1.5, -1.8, -2.2])  # first two: extrapolated
    d = np.array([11.3, 10.8, 10.6, 10.4, 10.3, 10.1, 9.9, 9.6, 9.5, 9.4, 9.3, 9.2, 9.1, 9.2])
    ts = np.arange(t[0], t[-1], RADAR_TS)
    points = [(float(np.interp(tt, t, d)), float(np.interp(tt, t, y)), -1.6) for tt in ts]
    out, _ = drive(points, v_ego=1.1)
    assert in_corridor(points).sum() >= 8
    assert not out.any()

  @pytest.mark.parametrize("lateral_speed", [0.5, 1.0, 1.4, 1.9])
  def test_walking_pace_kept(self, lateral_speed):
    # a pedestrian walking across ahead: the lead for as long as it is in the corridor, as stock
    points = crossing(lateral_speed, 6., -1.0, seconds=8.)
    out, _ = drive(points)
    np.testing.assert_array_equal(out, in_corridor(points))

  def test_crossing_the_car_would_reach_first_kept(self):
    # crossing fast but right in front: the car would get there before it is out of the way
    for d_rel, v_rel in ((1.5, 0.0), (3.0, -3.0), (3.5, -3.5)):
      points = crossing(3.0, d_rel, v_rel)
      out, _ = drive(points, v_ego=min(-v_rel, 3.9))
      np.testing.assert_array_equal(out, in_corridor(points), err_msg=f"{d_rel=} {v_rel=}")

  def test_new_track_kept(self):
    # a track that appears already in the corridor has no lateral speed yet: taken as stock
    points = crossing(7.0, 10., -1.6, y_start=0.9, seconds=0.25)
    out, _ = drive(points)
    np.testing.assert_array_equal(out, in_corridor(points))

  def test_only_below_stationary_speed(self):
    points = [(8., 0.0, -5.0)] * 40
    out, _ = drive(points, v_ego=radard.V_EGO_STATIONARY + 0.1)
    assert not out.any()


class TestGetLead:
  @staticmethod
  def model():
    md = log.ModelDataV2.new_message()
    xs = [float(x) for x in np.linspace(0., 100., 33)]
    md.init('laneLines', 4)
    for line, y in zip(md.laneLines, (-5.4, -1.8, 1.8, 5.4), strict=True):
      line.x = xs
      line.y = [y] * 33
    md.position.x = xs
    return md

  def lead(self, tracks, v_ego=1.0):
    lead_msg = log.ModelDataV2.LeadDataV3.new_message()  # no vision lead
    plan = SimpleNamespace(increasedStoppedDistance=0.)
    toggles = SimpleNamespace(lead_detection_probability=0.5)
    return get_lead(v_ego, True, tracks, lead_msg, v_ego, self.model(), plan, toggles, low_speed_override=True)

  def test_crossing_closer_than_stopped_car(self):
    # traffic crossing at 8 m in front of a stopped car at 12 m: the stopped car is the lead (the crossing track is seen
    # from 5 m to the side, so it has its lateral speed before it gets to the corridor)
    stopped, cross = Track(1, 0., KALMAN), Track(2, -0.6, KALMAN)
    in_front = 0
    for i in range(40):
      stopped.update(12. - 0.05 * i, 0.1, -1.0, 0.0, True)
      cross.update(8. - 0.05 * i, 5.0 - 6.0 * RADAR_TS * i, -1.6, -0.6, True)
      in_front += abs(cross.yRel) < radard.LOW_SPEED_LEAD_HALF_WIDTH
      lead = self.lead({1: stopped, 2: cross})
      assert lead['status'] and lead['radarTrackId'] == 1
    assert in_front >= 5

  def test_crossing_alone_is_no_lead(self):
    cross = Track(2, -0.6, KALMAN)
    for i in range(40):
      cross.update(8., 5.0 - 6.0 * RADAR_TS * i, -1.6, -0.6, True)
      assert not self.lead({2: cross})['status']

  def test_stopped_object_alone_is_lead(self):
    stopped = Track(1, 0., KALMAN)
    for i in range(40):
      stopped.update(10. - 0.05 * i, 0.0, -1.0, 0.0, True)
      lead = self.lead({1: stopped})
      assert lead['status'] and lead['radarTrackId'] == 1 and lead['modelProb'] == 0.
