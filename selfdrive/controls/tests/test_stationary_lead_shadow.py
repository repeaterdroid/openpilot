"""
Tests for selfdrive/controls/lib/stationary_lead_shadow.py (log-only stationary lead detection) and its radard hook.

The detector tests drive the core with a small kinematic world: radar points of objects along a straight or curved road,
the model's predicted path, and a scripted leadOne. The radard tests run the real RadarD with and without the hook over
the same synthetic sequence and compare every published message byte for byte.
"""
import importlib
import math
import random
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from cereal import car, log, custom
from openpilot.frogpilot.common import frogpilot_variables
from openpilot.selfdrive.controls import radard
from openpilot.selfdrive.controls.lib import stationary_lead_shadow as sls
from openpilot.selfdrive.controls.lib.stationary_lead_shadow import NO_LEAD, Lead, Point, RadardShadowHook, StationaryLeadShadow

T_IDXS = [10.0 * (i / 32) ** 2 for i in range(33)]
DT = 0.05


# ------------------------------------------------------------------------------------------------------- a small world

@dataclass
class Obj:
  s: float                   # position along the road, m (ego starts at 0)
  lat: float = 0.2           # lateral offset from our lane's centre, + left
  v: float = 0.0
  a: float = 0.0
  v_stop: float = 0.0        # with a < 0 the object slows to this speed
  v_max: float = 60.0        # with a > 0 it speeds up to this
  follows_road: bool = True  # False: a fixed point straight ahead of the ego, off the curve
  max_range: float = 150.0
  min_range: float = 0.0
  tid: int = 10
  id_period: float = 0.0     # the radar slot (trackId) changes every id_period s
  lead_below: float = -1.0   # radard takes it as leadOne (radar) when closer than this
  t_on: float = 0.0          # visible from
  t_off: float = 1e9         # visible until
  drop: float = 0.0          # fraction of cycles the radar misses it
  y_jitter: float = 0.0
  const_range: float = -1.0  # a ghost at this constant range, Doppler-stationary

  def track_id(self, t):
    return self.tid + (int(t / self.id_period) * 1000 if self.id_period > 0 else 0)


class World:
  def __init__(self, v_ego=15.0, curvature=0.0, objects=(), seed=0):
    self.t = 1000.0
    self.x = 0.0
    self.v = v_ego
    self.a = 0.0
    self.k = curvature        # + left
    self.objects = list(objects)
    self.rng = random.Random(seed)
    self.path_shift = lambda t: 0.0  # model path y offset (+ right), e.g. a lane change
    self.ego_accel = lambda w: 0.0
    self.lead_fn = None
    self.model_prob = 0.1
    self.model_d = math.nan
    self.model_v = math.nan
    self.extra_points = lambda w: []
    self.path_fn = None   # (px, py) of the model plan instead of a constant-speed one
    self.lanes_fn = None  # laneLines[1]/[2] for the detector: (x, left y, right y, left prob, right prob)

  def rel_t(self):
    return self.t - 1000.0

  def points(self):
    pts = []
    for o in self.objects:
      t = self.rel_t()
      if not o.t_on <= t <= o.t_off:
        continue
      d = o.const_range if o.const_range > 0 else o.s - self.x
      if not o.min_range <= d <= o.max_range:
        continue
      if o.drop and self.rng.random() < o.drop:
        continue
      xm = d + sls.RADAR_TO_CAMERA  # the road at the radar's distance, in the model frame
      y = o.lat + (self.k * xm * xm / 2.0 if o.follows_road else 0.0) + self.rng.uniform(-o.y_jitter, o.y_jitter)
      v_lead = o.v if o.const_range <= 0 else 0.0
      pts.append(Point(o.track_id(t), d, y, v_lead - self.v, v_lead, True))
    return pts + list(self.extra_points(self))

  def path(self):
    if self.path_fn is not None:
      return self.path_fn(self)
    px = [max(self.v, 0.0) * tt for tt in T_IDXS]
    shift = self.path_shift(self.rel_t())
    return px, [-self.k * x * x / 2.0 + shift for x in px]

  def lead(self, pts):
    if self.lead_fn is not None:
      return self.lead_fn(self, pts)
    for o in self.objects:
      d = o.s - self.x
      if 0 < d < o.lead_below:
        tid = o.track_id(self.rel_t())
        p = next((p for p in pts if p.track_id == tid), None)
        if p is not None:
          return Lead(True, p.d_rel - 0.5, p.d_rel, p.v_lead, True, tid, 0.8)
    return NO_LEAD

  def step_world(self):
    self.a = self.ego_accel(self)
    self.v = max(self.v + self.a * DT, 0.0)
    self.x += self.v * DT
    for o in self.objects:
      if o.a < 0:
        o.v = max(o.v + o.a * DT, o.v_stop)
      elif o.a > 0:
        o.v = min(o.v + o.a * DT, o.v_max)
      o.s += o.v * DT
    self.t += DT

  def run(self, det, duration):
    events = []
    for _ in range(int(round(duration / DT))):
      pts = self.points()
      px, py = self.path()
      lanes = self.lanes_fn(self) if self.lanes_fn is not None else None
      for ev in det.step(self.t, self.v, self.a, pts, px, py, self.model_prob, self.model_d, self.lead(pts), self.model_v, lanes):
        events.append(ev)
      self.step_world()
    return events


def decel_plan(v, a, nudge_from=None, nudge=0.0, noise=0.0, rng=None, k=0.0):
  """a model plan at speed v and constant accel a (it stops within its horizon when a < 0), lateral y (+ right) on a
  curve of curvature k, shifted by nudge from x >= nudge_from, with y noise growing with the plan's time"""
  xs = []
  for tt in T_IDXS:
    xs.append(v * v / (2 * -a) if (a < 0 and tt >= v / -a) else v * tt + 0.5 * a * tt * tt)
  ys = []
  for i, x in enumerate(xs):
    y = -k * x * x / 2.0 + (nudge if nudge_from is not None and x >= nudge_from else 0.0)
    if noise and rng is not None:
      y += rng.gauss(0.0, noise * (T_IDXS[i] / 10.0) ** 2)
    ys.append(y)
  return xs, ys


LANE_X = [192.0 * (i / 32) ** 2 for i in range(33)]  # modelV2.laneLines x (distance-indexed)


def lanes_on_curve(k, prob=0.9, width=3.6):
  return (LANE_X, [-k * x * x / 2.0 - width / 2 for x in LANE_X], [-k * x * x / 2.0 + width / 2 for x in LANE_X], prob, prob)


def run_world(world, duration):
  det = StationaryLeadShadow()
  return world.run(det, duration), det


def starts(events):
  return [e for e in events if e["state"] == "start"]


def ends(events):
  return [e for e in events if e["state"] == "end"]


# ------------------------------------------------------------------------------------------------------- detection

class TestDetection:
  def test_stopped_car_in_path(self):
    # the synthetic route's case: radar sees the stopped car from 150 m, openpilot takes it as leadOne at 70 m
    w = World(15.0, objects=[Obj(160.0, lead_below=70.0)])
    ev, _ = run_world(w, 8.0)
    st, en = starts(ev), ends(ev)
    assert len(st) == 1 and len(en) == 1
    s = st[0]
    assert 135.0 <= s["dRel"] <= 150.0 and s["age"] >= 0.75
    assert s["vEgo"] == 15.0 and s["vLead"] == 0.0 and abs(s["off"]) < 0.3
    assert s["decel"] == pytest.approx(15.0 ** 2 / (2 * (s["dRel"] - 6.0)), abs=0.01)
    assert s["ttc"] == pytest.approx(s["dRel"] / 15.0, abs=0.01)
    assert not s["leadStatus"] and s["ids"] == [10]
    e = en[0]
    assert e["reason"] == "acquired" and e["leadSrc"] == "radar" and 65.0 <= e["dRel"] <= 70.0
    assert e["ep"] == s["ep"] and e["d0"] == s["dRel"] and e["dur"] == pytest.approx((s["dRel"] - e["dRel"]) / 15.0, abs=0.06)
    act = [x for x in ev if x["state"] == "active"]
    assert len(act) == int(e["dur"])  # 1 Hz while active

  def test_confidence_with_model_agreement(self):
    scores = []
    for prob, model_err, model_v in ((0.05, 0.0, 0.0), (0.2, 8.0, 0.5), (0.2, 60.0, 0.5), (0.2, 8.0, 12.0), (0.2, 8.0, math.nan)):
      w = World(15.0, objects=[Obj(140.0)])
      w.model_prob = prob
      ev, det = [], StationaryLeadShadow()
      for _ in range(40):
        w.model_d = w.objects[0].s - w.x + model_err
        pts = w.points()
        ev += det.step(w.t, w.v, 0.0, pts, *w.path(), w.model_prob, w.model_d, NO_LEAD, model_v)
        w.step_world()
      scores.append(starts(ev)[0]["score"])
    # +2 when the model sees a slow lead about there (within 25 %), even with a probability below FrogPilot's threshold;
    # nothing for a moving model lead at that distance (a car about to drive over the spot) or an unknown speed
    assert scores[1] == scores[0] + 2 and scores[2] == scores[0] and scores[3] == scores[0] and scores[4] == scores[0]

  def test_range_limit(self):
    w = World(25.0, objects=[Obj(260.0, max_range=250.0)])
    ev, _ = run_world(w, 6.0)
    st = starts(ev)
    assert len(st) == 1 and sls.D_MAX - 25.0 * 1.0 <= st[0]["dRel"] <= sls.D_MAX - 25.0 * 0.7

  def test_track_id_churn_is_one_episode(self):
    # every radar slot change is a new trackId; the object is followed by its position along the road
    w = World(15.0, objects=[Obj(140.0, id_period=0.5, lead_below=40.0)])
    ev, _ = run_world(w, 8.0)
    assert len(starts(ev)) == 1
    e = ends(ev)[0]
    assert e["reason"] == "acquired" and e["nIds"] >= 10

  def test_multi_reflection_object(self):
    w = World(15.0, objects=[Obj(120.0, lead_below=50.0), Obj(121.0, lat=0.9, tid=20, drop=0.4)])
    ev, _ = run_world(w, 6.0)
    assert len(starts(ev)) == 1 and ends(ev)[0]["reason"] == "acquired"
    assert ends(ev)[0]["score"] >= starts(ev)[0]["score"]

  def test_low_speed_no_start(self):
    # below 4 m/s radard itself takes close stationary radar tracks
    w = World(3.5, objects=[Obj(60.0)])
    ev, _ = run_world(w, 6.0)
    assert ev == []

  def test_already_lead_no_episode(self):
    w = World(15.0, objects=[Obj(120.0, lead_below=200.0)])
    ev, _ = run_world(w, 6.0)
    assert ev == []

  def test_vision_lead_at_object_counts_as_acquired(self):
    w = World(15.0, objects=[Obj(130.0)])
    # the model's lead, 6 m long at ~80 m (radard's vision tolerance is 25 %)
    w.lead_fn = lambda w, pts: (Lead(True, 130.0 - w.x - 4.0, 130.0 - w.x + 6.0, 0.5, False, -1, 0.7) if w.x > 50 else NO_LEAD)
    ev, _ = run_world(w, 6.0)
    assert len(starts(ev)) == 1
    e = ends(ev)[0]
    assert e["reason"] == "acquired" and e["leadSrc"] == "vision"

  def test_radar_lead_closer_blocks(self):
    # a moving radar lead ahead: the stopped car behind it is ignored until the lead changes lanes
    car = Obj(130.0, tid=10)
    w = World(15.0, objects=[car])

    def lead(w, pts):
      if w.rel_t() < 5.0:
        return Lead(True, 39.5, 40.0, 14.0, True, 77, 0.9)
      return NO_LEAD
    w.lead_fn = lead
    ev, _ = run_world(w, 7.0)
    st = starts(ev)
    assert len(st) == 1 and st[0]["t"] >= 1005.0

  def test_vision_lead_far_closer_does_not_block(self):
    w = World(15.0, objects=[Obj(130.0)])
    w.lead_fn = lambda w, pts: Lead(True, 30.0, 30.5, 14.0, False, -1, 0.6)
    ev, _ = run_world(w, 4.0)
    assert len(starts(ev)) == 1 and starts(ev)[0]["leadStatus"]

  def test_moving_lead_near_object_is_not_it(self):
    # a car in our lane 10 m short of the stopped one, still moving: not the stopped object, and not ahead of it by much
    w = World(15.0, objects=[Obj(120.0)])
    w.lead_fn = lambda w, pts: Lead(True, 110.0 - w.x - 4.0, 110.0 - w.x, 12.0, False, -1, 0.6)
    ev, _ = run_world(w, 3.0)
    assert len(starts(ev)) == 1 and ends(ev) == []

  def test_make_lead(self):
    assert sls.make_lead(False, 10.0, 0.0, True, 3, 0.9, 0.5) == NO_LEAD
    # vision lead: published dRel + IncreasedStoppedDistance; radar lead: its track's own dRel
    assert sls.make_lead(True, 30.0, 1.0, False, -1, 0.7, 0.5).d_true == 30.5
    lead = sls.make_lead(True, 30.0, 1.0, True, 3, 0.7, 0.5, {3: 30.7, 4: 50.0}, -0.4)
    assert lead == Lead(True, 30.0, 30.7, 1.0, True, 3, 0.7, -0.4)
    assert math.isnan(sls.make_lead(True, 30.0, 1.0, True, 3, 0.7, 0.5).y_rel)
    assert sls.make_lead(True, 30.0, 1.0, True, 9, 0.7, 0.5, {3: 30.7}).d_true == 30.5

  def test_lead_dropped_restarts_episode(self):
    # openpilot drops a stationary lead that is still there: a new episode starts
    w = World(15.0, objects=[Obj(140.0)])
    w.lead_fn = lambda w, pts: (Lead(True, pts[0].d_rel - 0.5, pts[0].d_rel, 0.0, True, pts[0].track_id, 0.8)
                                if pts and 3.0 < w.rel_t() < 4.0 else NO_LEAD)
    ev, _ = run_world(w, 6.5)
    assert [e["reason"] for e in ends(ev)] == ["acquired"]
    assert len(starts(ev)) == 2 and starts(ev)[1]["t"] >= 1005.0 - 1e-6


class TestRejection:
  def test_shoulder_and_adjacent_lane_straight(self):
    w = World(15.0, objects=[Obj(120.0, lat=-3.4, tid=10), Obj(110.0, lat=3.6, tid=20), Obj(90.0, lat=-2.6, tid=30)])
    ev, _ = run_world(w, 9.0)
    assert ev == []

  @pytest.mark.parametrize("radius", [250.0, -250.0])
  def test_curved_path_sign_convention(self, radius):
    k = 1.0 / radius
    # in our lane on the curve; on the outer shoulder and in the inner lane of the curve; and the mirror image of the
    # in-lane car (where it would be with the model/radar lateral sign convention flipped)
    lane = Obj(120.0, lat=0.2, tid=10, lead_below=45.0)
    shoulder = Obj(100.0, lat=-3.5 * math.copysign(1, k), tid=20)
    inner = Obj(95.0, lat=3.6 * math.copysign(1, k), tid=30)
    w = World(15.0, curvature=k, objects=[lane, shoulder, inner])
    mirror = Obj(110.0, tid=40)
    w.extra_points = lambda w: [Point(40, mirror.s - w.x, -(k * (mirror.s - w.x + 1.52) ** 2 / 2.0), -w.v, 0.0, True)] \
      if 20.0 < mirror.s - w.x <= 150.0 else []  # (closer than ~15 m it converges with our path, really in the way)
    ev, _ = run_world(w, 7.0)
    st = starts(ev)
    assert len(st) == 1 and st[0]["ids"] == [10] and abs(st[0]["off"]) < 0.5
    assert st[0]["yRel"] == pytest.approx(0.2 + k * (st[0]["dRel"] + 1.52) ** 2 / 2.0, abs=0.05)
    assert ends(ev)[0]["reason"] == "acquired"

  @pytest.mark.parametrize("radius", [250.0, -250.0])
  def test_curved_road_lead_in_our_lane_hides(self, radius):
    # a moving radar lead 40 m ahead in our lane on the curve (3+ m sideways of straight ahead) still hides the car behind it
    k = 1.0 / radius
    w = World(15.0, curvature=k, objects=[Obj(120.0, lat=0.2)])
    y_lead = k * 41.52 ** 2 / 2.0
    w.lead_fn = lambda w, pts: Lead(True, 39.5, 40.0, 15.0, True, 77, 0.9, y_lead + (3.6 if w.rel_t() > 2.0 else 0.0))
    ev, _ = run_world(w, 4.0)
    st = starts(ev)
    assert len(st) == 1 and st[0]["t"] >= 1002.0 and st[0]["label"] == "reveal"

  def test_moving_leads_ignored(self):
    w = World(15.0, objects=[Obj(60.0, v=10.0, tid=10), Obj(90.0, v=3.0, tid=20, lat=0.0), Obj(120.0, v=-3.0, tid=30)])
    ev, _ = run_world(w, 8.0)
    assert ev == []

  def test_nearly_stopped_crawler_detected(self):
    w = World(15.0, objects=[Obj(100.0, v=1.0)])
    ev, _ = run_world(w, 3.0)
    assert len(starts(ev)) == 1 and starts(ev)[0]["vLead"] == 1.0

  def test_slowing_car_detected_once_stopped(self):
    car = Obj(70.0, v=12.0, a=-3.0)
    w = World(15.0, objects=[car])
    ev, _ = run_world(w, 8.0)
    st = starts(ev)
    assert len(st) == 1
    t_slow = (12.0 - (1.5 + 0.03 * 15.0)) / 3.0  # its speed falls under the stationary threshold
    assert st[0]["t"] - 1000.0 >= t_slow + 0.75 - DT

  def test_stationary_clutter_flicker(self):
    rng = random.Random(3)
    blips = []

    def clutter(w):
      if rng.random() < 0.5:
        blips.append((w.rel_t(), rng.uniform(20.0, 140.0), rng.uniform(-0.8, 0.8), rng.randint(1, 3), 5000 + len(blips)))
      pts = []
      for t0, s_rel, y, life, tid in blips:
        if t0 <= w.rel_t() < t0 + life * DT:
          d = s_rel - (w.rel_t() - t0) * w.v
          pts.append(Point(tid, d, y, -w.v, 0.0, True))
      return pts
    w = World(15.0)
    w.extra_points = clutter
    ev, _ = run_world(w, 20.0)
    assert ev == []

  def test_intermittent_object_below_hit_ratio(self):
    w = World(15.0, objects=[Obj(130.0)])
    base = w.points

    def every_other():
      return base() if int(round(w.rel_t() / DT)) % 2 == 0 else []
    w.points = every_other
    ev, _ = run_world(w, 6.0)
    assert ev == []

  def test_constant_range_ghost(self):
    # Doppler says stationary but the range does not close: not a stopped object
    w = World(15.0, objects=[Obj(0.0, const_range=30.0, lat=0.1)])
    ev, _ = run_world(w, 6.0)
    assert ev == []


class TestEpisodeEnd:
  def test_overhead_sign_passed(self):
    # in path from 140 m, the radar keeps it until we drive under it: a false positive that ends 'passed'
    w = World(15.0, objects=[Obj(140.0, lat=0.3)])
    ev, _ = run_world(w, 11.0)
    assert len(starts(ev)) == 1 and ends(ev)[0]["reason"] == "passed"

  def test_lost(self):
    w = World(15.0, objects=[Obj(140.0, min_range=40.0)])
    ev, _ = run_world(w, 9.0)
    e = ends(ev)[0]
    assert e["reason"] == "lost" and e["stale"] >= 1.0 and 38.0 <= e["dRel"] <= 41.0

  def test_ego_stopped(self):
    w = World(15.0, objects=[Obj(150.0)])
    w.ego_accel = lambda w: -1.2 if w.rel_t() > 2.0 else 0.0
    ev, _ = run_world(w, 16.0)
    assert [e["reason"] for e in ends(ev)] == ["ego_stopped"]

  def test_left_path_on_lane_change(self):
    w = World(15.0, objects=[Obj(130.0)])
    w.path_shift = lambda t: min(max(t - 3.0, 0.0), 1.0) * 3.6
    ev, _ = run_world(w, 6.0)
    assert len(starts(ev)) == 1 and ends(ev)[0]["reason"] == "left_path"

  def test_offset_object_kept_while_the_corridor_narrows(self):
    # route 00000137 TAKEOVER #2: a stationary object ~1.4 m right of the path, the plan nudging 0.25 m left and
    # decelerating; the corridor narrows with distance, the object's offset does not: one episode until the ego stops
    car = Obj(100.0, lat=-1.3)
    w = World(14.4, objects=[car])
    w.path_fn = lambda w: decel_plan(w.v, -0.8, nudge_from=55.0, nudge=-0.25)
    w.ego_accel = lambda w: -(w.v ** 2) / (2 * max(car.s - w.x - 8.0, 1.0)) if car.s - w.x < 90 else 0.0
    ev, _ = run_world(w, 18.0)
    st, en = starts(ev), ends(ev)
    assert len(st) == 1 and [e["reason"] for e in en] == ["ego_stopped"]
    assert st[0]["dRel"] > 85.0 and abs(st[0]["off"]) > sls.lat_tol(60.0)
    assert en[0]["exitTol"] == pytest.approx(st[0]["tol"] + sls.LAT_EXIT_MARGIN, abs=0.02)

  def test_object_drifting_out_of_the_path_leaves(self):
    # the path moves 2.5 m away from the object over 2 s (a swerve around it): it leaves, later than the corridor
    w = World(15.0, objects=[Obj(150.0, lat=0.0)])
    w.path_shift = lambda t: min(max(t - 2.0, 0.0) / 2.0, 1.0) * 2.5
    ev, _ = run_world(w, 5.0)
    e = ends(ev)
    assert len(starts(ev)) == 1 and [x["reason"] for x in e] == ["left_path"]
    assert abs(e[0]["off"]) > e[0]["exitTol"] - 0.3

  def test_object_drives_off(self):
    car = Obj(120.0)
    w = World(15.0, objects=[car])

    def accel(w):
      if w.rel_t() > 3.0:
        car.a = 3.0
      return 0.0
    w.ego_accel = accel
    ev, _ = run_world(w, 6.0)
    assert [e["reason"] for e in ends(ev)] == ["moving"]
    # its Doppler speed passes 1.5 + 3 % of vEgo after ~0.65 s, then MOVING_TIME
    assert ends(ev)[0]["t"] - 1003.0 <= 1.2

  def test_radar_slot_jumps_to_another_object(self):
    # trackId 10 is the stopped car at 130 m until 3 s, then the same slot reports a different object 40 m further on
    car_a = Obj(130.0, tid=10, t_off=3.0)
    car_b = Obj(170.0, tid=10, t_on=3.0 + DT / 2)
    w = World(15.0, objects=[car_a, car_b])
    ev, _ = run_world(w, 6.0)
    assert [e["reason"] for e in ends(ev)] == ["lost"]
    st = starts(ev)
    e = ends(ev)[0]
    pos_a = e["odo"] - e["stale"] * 15.0 + e["dRel"]
    assert len(st) == 2 and st[1]["odo"] + st[1]["dRel"] - pos_a == pytest.approx(40.0, abs=1.0)

  def test_radar_lead_on_another_reflection(self):
    # radard's leadOne is a different radar point of the same stopped car (a trackId the detector never associated)
    w = World(15.0, objects=[Obj(130.0, tid=10)])
    w.lead_fn = lambda w, pts: Lead(True, 130.0 - w.x - 1.2, 130.0 - w.x - 0.7, 0.0, True, 999, 0.8) if w.x > 45 else NO_LEAD
    ev, _ = run_world(w, 5.0)
    assert [e["reason"] for e in ends(ev)] == ["acquired"]

  def test_closer_object_supersedes(self):
    far = Obj(140.0, tid=10)
    near = Obj(90.0, tid=20, t_on=3.0)
    w = World(15.0, objects=[far, near])
    ev, _ = run_world(w, 5.0)
    assert [e["reason"] for e in ends(ev)] == ["superseded"]
    assert [e["ids"][0] for e in starts(ev)] == [10, 20]

  def test_time_jump_resets(self):
    w = World(15.0, objects=[Obj(140.0)])
    det = StationaryLeadShadow()
    ev = w.run(det, 3.0)
    w.t += 5.0
    ev += w.run(det, 0.2)
    assert [e["reason"] for e in ends(ev)] == ["reset"]
    assert det.objects == [] or all(o.first_t > 1003.0 for o in det.objects)


class TestRobustness:
  def test_bad_inputs(self):
    det = StationaryLeadShadow()
    px = [15.0 * tt for tt in T_IDXS]
    nan = math.nan
    for i in range(60):
      pts = [Point(1, nan, 0.0, -15.0, 0.0, True), Point(2, 50.0, nan, -15.0, 0.0, True), Point(3, 60.0, 0.0, nan, nan, True),
             Point(4, 1e9, 0.0, -15.0, 0.0, True), Point(5, -5.0, 0.0, -15.0, 0.0, False)]
      det.step(1000.0 + i * DT, 15.0, 0.0, pts, px, [0.0] * 33, nan, nan, Lead(True, nan, nan, nan, True, 3, nan))
      det.step(1000.0 + i * DT + 0.01, 15.0, 0.0, [], [], [], 0.0, nan, NO_LEAD)
      det.step(1000.0 + i * DT + 0.02, 15.0, 0.0, pts, [0.0] * 33, [0.0] * 33)  # standstill path: not usable
      det.step(1000.0 + i * DT + 0.03, 15.0, 0.0, pts, px, [nan] * 33)
    assert det.episodes == 0

  def test_objects_capped_in_clutter(self):
    # 64 returns from 60 stationary in-path spots (6 m apart, 1.6 m sideways) every cycle, each with a new trackId:
    # the object list stays bounded
    rng = random.Random(5)
    spots = [(26.0 + 6.0 * i, y) for i in range(30) for y in (-0.8, 0.8)]

    def clutter(w):
      n = int(round(w.rel_t() / DT))
      return [Point(10000 + n * 64 + k, s - w.x, y, -w.v, 0.0, True) for k, (s, y) in enumerate(rng.sample(spots, 40) + rng.sample(spots, 24))
              if 3.0 < s - w.x]
    w = World(15.0)
    w.extra_points = clutter
    det = StationaryLeadShadow()
    n_max = 0
    for _ in range(80):
      w.run(det, DT)
      n_max = max(n_max, len(det.objects))
    assert n_max == sls.MAX_OBJECTS

  def test_gates_agree_with_can_start(self):
    # the gates that shadow_replay --explain prints are the ones that decide
    w = TestLeadsAndLabels.cut_out(lambda t: min(max(t - 6.0, 0.0) / 2.0, 1.0) * 3.6)
    w.objects.append(Obj(200.0, lat=1.2, tid=500, drop=0.3))
    det = StationaryLeadShadow()
    checked = 0
    for _ in range(int(10.0 / DT)):
      w.run(det, DT)
      for o in det.objects:
        g = det.gates(o, det.t, w.v)
        assert det._can_start(o, det.t, w.v) == all(ok for _, ok, _, _ in g)
        checked += 1
    assert checked > 200

  def test_trace(self):
    det = StationaryLeadShadow()
    w = World(15.0, objects=[Obj(100.0), Obj(120.0, lat=-3.0, tid=20), Obj(110.0, lat=4.0, tid=25), Obj(60.0, v=10.0, tid=30),
                             Obj(250.0, tid=40, max_range=300.0)])
    w.run(det, 0.1)
    assert det.trace is None
    det.trace = []
    w.run(det, DT)
    verdicts = {rec[0].track_id: rec[1] for rec in det.trace}
    # in the corridor; in its margin (followed, but no new object); outside; moving; out of range
    assert verdicts == {10: "obj", 20: "margin", 25: "outside", 30: "moving", 40: "range"}

  def test_cost_per_cycle(self):
    # 32 points, a few of them stationary in path: well under a millisecond per radar cycle
    import time
    objs = [Obj(60.0 + 7 * i, lat=(i % 5) - 2.0, tid=i, v=(0.0 if i % 3 else 12.0)) for i in range(32)]
    w = World(15.0, objects=objs)
    det = StationaryLeadShadow()
    t0 = time.perf_counter()
    w.run(det, 10.0)
    per_cycle = (time.perf_counter() - t0) / 200
    assert per_cycle < 2e-3


# ------------------------------------------------------------------------------------------------------- model path

class TestModelPath:
  def test_make_path(self):
    xs, ys = decel_plan(10.0, -2.0)
    assert xs[-1] == xs[-2]  # the plan stops within its horizon
    p = sls.make_path(xs, ys)
    assert p is not None and p.cut and p.x_end == pytest.approx(25.0) and len(p.xs) < len(xs) and p.mode == "heading"
    assert sls.make_path([0.0] * 33, [0.0] * 33) is None  # standstill
    assert sls.make_path([], []) is None and sls.make_path(xs, ys[:-1]) is None
    assert sls.make_path(xs, [math.nan] + ys[1:]) is None
    full = sls.make_path(*decel_plan(20.0, 0.0))
    assert full.mode == "plan" and not full.cut
    # beyond the plan's end: its heading over the last 10 m, straight ahead if it is shorter than 5 m
    p = sls.make_path([0.0, 5.0, 10.0, 20.0], [0.0, 0.1, 0.2, 0.4])
    assert p.y_at(15.0) == pytest.approx(0.3) and p.y_at(120.0) == pytest.approx(0.4 + 0.02 * 100.0)
    p = sls.make_path([0.0, 1.0, 3.0], [0.0, 0.5, 0.9])
    assert p.mode == "straight" and p.y_at(100.0) == 0.9
    # or the lane centre, keeping the plan's offset from it at the plan's end
    k = 1.0 / 300.0
    lanes = lanes_on_curve(k)
    p = sls.make_path([0.0, 10.0, 20.0], [0.3, 0.3 - k * 50.0, 0.3 - k * 200.0], lanes)
    assert p.mode == "lanes" and p.y_at(150.0) == pytest.approx(0.3 - k * 150.0 ** 2 / 2.0, abs=0.05)
    lx, yl, yr = lanes[:3]
    bad_lanes = (lanes_on_curve(k, prob=0.3), lanes_on_curve(k, width=6.0), lanes[:1] + ([math.nan] * 33,) + lanes[2:],
                 (lx, yl, yr[:-1] + [math.nan]) + lanes[3:], (lx, yl[:-1] + [math.inf], yr) + lanes[3:],  # far y not finite
                 (lx[:20] + [lx[19]] + lx[21:], yl, yr) + lanes[3:], ([math.nan] + lx[1:], yl, yr) + lanes[3:])  # bad x
    for bad in bad_lanes:
      p = sls.make_path([0.0, 10.0, 20.0], [0.0, 0.0, 0.0], bad)
      assert p.mode == "heading" and all(math.isfinite(p.y_at(x)) for x in range(0, 200, 5))

  def test_stop_plan_keeps_its_prefix(self):
    # the plan stops 6 m short of the stopped car within its horizon (x stops increasing): the detector keeps the car
    car = Obj(60.0, lead_below=25.0)
    w = World(8.0, objects=[car])
    w.path_fn = lambda w: decel_plan(w.v, -(w.v ** 2) / (2 * max(car.s - w.x - 6.0, 1.0)))
    w.ego_accel = lambda w: -(w.v ** 2) / (2 * max(car.s - w.x - 6.0, 1.0)) if car.s - w.x < 40 else -0.3
    ev, _ = run_world(w, 8.0)
    assert len(starts(ev)) == 1 and [e["reason"] for e in ends(ev)] == ["acquired"]
    s = starts(ev)[0]
    assert s["pathMode"] == "heading" and s["pathEnd"] < s["dRel"] and abs(s["off"]) < 0.3

  @pytest.mark.parametrize("seed", range(4))
  def test_noisy_decelerating_plan_beyond_its_end(self, seed):
    # a decelerating plan ends at ~80 m; its y noise grows with time: the last segment's slope would be noise
    rng = random.Random(seed)
    w = World(14.4, objects=[Obj(150.0, lat=0.1)])
    w.path_fn = lambda w: decel_plan(w.v, -1.3, noise=0.05, rng=rng)
    ev, _ = run_world(w, 3.0)
    st = starts(ev)
    assert len(st) == 1 and st[0]["dRel"] > 135.0 and abs(st[0]["off"]) < 0.4 and st[0]["pathEnd"] < 80.0

  @pytest.mark.parametrize("with_lanes", [True, False])
  def test_curve_beyond_the_plan_end(self, with_lanes):
    # R 300 m curve, the plan ends at ~80 m, a stopped car in our lane 160 m ahead
    k = 1.0 / 300.0
    w = World(14.4, curvature=k, objects=[Obj(160.0, lat=0.1)])
    w.path_fn = lambda w: decel_plan(w.v, -1.3, k=k)
    if with_lanes:
      w.lanes_fn = lambda w: lanes_on_curve(k)
    ev, _ = run_world(w, 6.0)
    st = starts(ev)
    assert len(st) == 1
    if with_lanes:  # the lane centre carries the curve beyond the plan's end
      assert st[0]["pathMode"] == "lanes" and st[0]["dRel"] > 135.0 and abs(st[0]["off"]) < 0.3
    else:  # its heading does not: only once the car is close to the plan's end
      assert st[0]["pathMode"] == "heading" and st[0]["dRel"] < 110.0


# ------------------------------------------------------------------------------------------------------- leads and labels

class TestLeadsAndLabels:
  @staticmethod
  def cut_out(lead_y):
    """a moving radar lead 40 m ahead changes lanes at 6 s (over 2 s); radard keeps it as leadOne until 10 s and then
    takes the stopped car it revealed (seen by the radar from 150 m)"""
    car = Obj(19.4 * 6.0 + 115.0, lat=0.1, tid=301)
    w = World(19.4, objects=[car])

    def lead(w, pts):
      t = w.rel_t()
      if t < 10.0:
        return Lead(True, 39.5, 40.0, 19.4, True, 300, 0.8, lead_y(t))
      p = next((p for p in pts if p.track_id == 301), None)
      return Lead(True, p.d_rel - 0.5, p.d_rel, 0.0, True, 301, 0.8, p.y_rel) if p else NO_LEAD
    w.lead_fn = lead
    return w

  def test_cut_out_reveal(self):
    w = self.cut_out(lambda t: min(max(t - 6.0, 0.0) / 2.0, 1.0) * 3.6)
    ev, _ = run_world(w, 11.0)
    st = starts(ev)
    assert len(st) == 1 and st[0]["label"] == "reveal" and st[0]["leadStatus"] and st[0]["leadId"] == 300
    # flagged while the departing lead was still leadOne (out of the path), well before radard switched to the car
    assert 1006.5 <= st[0]["t"] <= 1007.5 and st[0]["dRel"] > 90.0
    assert st[0]["leadOff"] > sls.lat_tol(40.0) + sls.LEAD_IN_PATH_MARGIN - 0.1
    assert [e["reason"] for e in ends(ev)] == ["acquired"]

  def test_lead_in_the_next_lane_does_not_hide(self):
    w = self.cut_out(lambda t: 3.6)
    ev, _ = run_world(w, 11.0)
    st = starts(ev)
    assert len(st) == 1 and st[0]["label"] == "normal" and st[0]["dRel"] > 130.0

  @pytest.mark.parametrize("lead_y", [0.3, math.nan])
  def test_lead_in_the_path_hides(self, lead_y):
    # in the path (or its lateral position unknown): openpilot follows that lead, the car behind it is not flagged
    w = self.cut_out(lambda t: lead_y)
    ev, _ = run_world(w, 11.0)
    assert all(e["t"] >= 1009.0 for e in starts(ev))

  @pytest.mark.parametrize("lead_y, reason", [(3.6, None), (0.2, "behind_lead")])
  def test_closer_lead_ends_an_episode_only_in_the_path(self, lead_y, reason):
    car = Obj(140.0)
    w = World(15.0, objects=[car])
    w.lead_fn = lambda w, pts: Lead(True, 49.5, 50.0, 14.0, True, 77, 0.9, lead_y) if w.rel_t() > 2.0 else NO_LEAD
    ev, _ = run_world(w, 4.0)
    assert len(starts(ev)) == 1 and [e["reason"] for e in ends(ev)] == ([reason] if reason else [])

  def test_first_sighting_and_late_label(self):
    # first seen 50 m ahead at 30 m/s (as a joint or a plate that the radar only reports close): 'late'
    w = World(30.0, objects=[Obj(80.0, max_range=50.0)])
    ev, _ = run_world(w, 2.2)
    s = starts(ev)[0]
    assert s["label"] == "late" and 48.5 <= s["firstD"] <= 50.0 and s["firstTtc"] == pytest.approx(s["firstD"] / 30.0, abs=0.05)
    # seen from far: 'normal', and a point more confidence
    w = World(15.0, objects=[Obj(160.0)])
    ev, _ = run_world(w, 2.0)
    s2 = starts(ev)[0]
    assert s2["label"] == "normal" and s2["firstD"] >= 148.0 and s2["firstTtc"] >= 9.8
    assert s2["score"] == s["score"] + 1

  def test_drivable_label(self):
    # a moving radar leadOne in the path beyond the object has driven over it
    w = World(15.0, objects=[Obj(120.0)])
    w.lead_fn = lambda w, pts: Lead(True, 150.0, 150.5, 14.0, True, 77, 0.9, 0.1)
    ev, _ = run_world(w, 2.0)
    s = starts(ev)[0]
    assert s["label"] == "drivable" and s["conf"] == "low"
    # so has a moving model lead beyond it (even when it is not leadOne)
    w = World(15.0, objects=[Obj(120.0)])
    w.model_prob, w.model_d, w.model_v = 0.5, 150.0, 14.0
    ev, _ = run_world(w, 2.0)
    assert starts(ev)[0]["label"] == "drivable"
    # a moving radar leadOne beyond it but in the next lane has not
    w = World(15.0, objects=[Obj(120.0)])
    w.lead_fn = lambda w, pts: Lead(True, 150.0, 150.5, 14.0, True, 77, 0.9, 3.6)
    ev, _ = run_world(w, 2.0)
    assert starts(ev)[0]["label"] == "normal"

  def test_reveal_needs_the_lead_gone(self):
    # still following a (vision) lead that is closer: not a reveal
    w = World(15.0, objects=[Obj(130.0)])
    w.lead_fn = lambda w, pts: Lead(True, 30.0, 30.5, 14.0, False, -1, 0.6, 0.0)
    ev, _ = run_world(w, 3.0)
    assert starts(ev)[0]["label"] == "normal"
    # the vision lead turned off 1 s before the object qualified: a reveal
    w = World(15.0, objects=[Obj(130.0)])
    w.lead_fn = lambda w, pts: Lead(True, 30.0, 30.5, 14.0, False, -1, 0.6, 0.0) if w.rel_t() < 0.3 else NO_LEAD
    ev, _ = run_world(w, 3.0)
    assert starts(ev)[0]["label"] == "reveal"

  def test_far_object_lower_hit_ratio(self):
    # beyond 100 m a far object's returns drop out more often: 60 % of cycles is enough from 150 m (55 %), not at 90 m (70 %)
    assert sls.min_hit_ratio(90.0) == 0.7 and sls.min_hit_ratio(160.0) == pytest.approx(0.55)
    w = World(15.0, objects=[Obj(178.0, max_range=200.0)])
    base = w.points
    w.points = lambda: base() if int(round(w.rel_t() / DT)) % 5 in (0, 1, 3) else []
    ev, _ = run_world(w, 3.0)
    assert len(starts(ev)) == 1 and starts(ev)[0]["dRel"] > 140.0
    w = World(15.0, objects=[Obj(100.0)])
    base2 = w.points
    w.points = lambda: base2() if int(round(w.rel_t() / DT)) % 5 in (0, 1, 3) else []
    ev, _ = run_world(w, 3.0)
    assert ev == []


# ------------------------------------------------------------------------------------------------------- log rate

class TestRateLimit:
  def test_active_at_most_1hz(self):
    w = World(8.0, objects=[Obj(150.0)])
    ev, _ = run_world(w, 20.0)
    act = [e["t"] for e in ev if e["state"] == "active"]
    assert len(starts(ev)) == 1 and len(act) >= 15
    assert all(b - a >= 1.0 - 1e-6 for a, b in zip(act, act[1:], strict=False))

  def test_many_episodes_are_capped_and_paired(self):
    # a new stopped object 120 m ahead every 2.5 s, each seen for 2 s: an episode every 2.5 s. Driven through the radard
    # adapter (RadardShadowHook.update) with radard-like inputs.
    def blips(w):
      t = w.rel_t()
      n = int(t / 2.5)
      if t - n * 2.5 > 2.0:
        return []
      d = 120.0 - (t - n * 2.5) * w.v
      return [Point(100 + n, d, 0.1, -w.v, 0.0, True)]
    w = World(10.0)
    w.extra_points = blips
    logged = []
    hook = RadardShadowHook(event_fn=lambda name, **kw: logged.append((name, kw)))
    sm = FakeSM()
    radar_state = log.RadarState.new_message().as_reader()
    fp = custom.FrogPilotPlan.new_message(increasedStoppedDistance=0.5)
    for _ in range(int(120.0 / DT)):
      mono = int(w.t * 1e9)
      px, py = w.path()
      md = log.ModelDataV2.new_message()
      md.position.x, md.position.y = px, py
      sm.put("modelV2", md, mono)
      sm.put("carState", car.CarState.new_message(vEgo=w.v), mono)
      sm.put("frogpilotPlan", fp, mono)
      tracks = {p.track_id: SimpleNamespace(dRel=p.d_rel, yRel=p.y_rel, vRel=p.v_rel, vLead=p.v_lead, measured=p.measured) for p in w.points()}
      hook.update(w.t, sm, tracks, radar_state)
      w.step_world()
    det = hook.detector
    st_log = [kw for _, kw in logged if kw["state"] == "start"]
    en_log = [kw for _, kw in logged if kw["state"] == "end"]
    assert det.episodes >= 45 and det.suppressed > 0
    # 8 tokens, refilled at 1/3 per s, 2 per logged episode
    assert (120.0 / 3.0) / 2 - 2 <= len(st_log) <= (8 + 120.0 / 3.0) / 2 + 1
    assert len(st_log) + det.suppressed == det.episodes
    assert sorted(e["ep"] for e in st_log) == sorted(e["ep"] for e in en_log)  # every logged start has its end
    assert all(name == "stationary_lead_shadow" for name, _ in logged)
    assert max(e["suppressed"] for e in st_log) > 0
    assert all("_silent" not in kw for _, kw in logged)
    # overall: 1 Hz 'active' at most, plus the episode budget
    assert len(logged) <= 120.0 + 8 + 120.0 / 3.0


# ------------------------------------------------------------------------------------------------------- radard hook

TOGGLES_ON = SimpleNamespace(lead_detection_probability=0.5, adjacent_lead_tracking=True, human_lane_changes=True)
TOGGLES_OFF = SimpleNamespace(lead_detection_probability=0.5, adjacent_lead_tracking=False, human_lane_changes=False)


class FakeSM:
  def __init__(self):
    self.data = {}
    self.logMonoTime = {}
    self.recv_frame = {}
    self.seen = {"modelV2": False}

  def __getitem__(self, k):
    return self.data[k]

  def all_checks(self):
    return True

  def put(self, name, msg, mono):
    self.data[name] = msg.as_reader()
    self.logMonoTime[name] = mono
    self.recv_frame[name] = self.recv_frame.get(name, 0) + 1
    self.seen[name] = True


class FakePM:
  def __init__(self):
    self.sent = []

  def send(self, service, msg):
    msg.logMonoTime = 0
    self.sent.append((service, msg.to_bytes()))


def radard_sequence(n=420, no_leads_every=7):
  """(sm messages, radar data) per cycle: a stopped car from 160 m (radar from 150 m) that radard picks up through the
  model at 70 m, a constant-range ghost, an adjacent-lane car, frames without leadsV3, then a stop below 4 m/s"""
  seq = []
  x, v = 0.0, 15.0
  car_s = 160.0
  for i in range(n):
    t = i * DT
    d = car_s - x
    cs = car.CarState.new_message(vEgo=v, aEgo=-2.0 if d < 60 else 0.0)
    md = log.ModelDataV2.new_message()
    px = [max(v, 0.0) * tt for tt in T_IDXS]
    md.position.x = px
    md.position.y = [0.001 * p * p / 2.0 for p in px]
    md.position.t = T_IDXS
    md.velocity.x = [v] * 33
    md.init("laneLines", 4)
    for j, off in enumerate((-5.4, -1.8, 1.8, 5.4)):
      md.laneLines[j].x = px
      md.laneLines[j].y = [off + 0.001 * p * p / 2.0 for p in px]
    if i % no_leads_every:
      md.init("leadsV3", 3)
      for j in range(3):
        ld = md.leadsV3[j]
        prob = 0.8 if (j == 0 and d < 70) else 0.05
        ld.prob = prob
        ld.x = [d + 1.52 + 1.0] * 6
        ld.y = [-0.2] * 6
        ld.v = [0.0] * 6
        ld.a = [0.0] * 6
        ld.xStd = [2.0] * 6
        ld.yStd = [0.5] * 6
        ld.vStd = [1.0] * 6
    fp = custom.FrogPilotPlan.new_message(increasedStoppedDistance=0.5)
    rr = car.RadarData.new_message()
    pts = []
    if 0.5 < d <= 150.0:
      pts.append((7 + 100 * int(t / 2.0), d, 0.2 - 0.001 * (d + 1.52) ** 2 / 2.0, -v))
    pts.append((3, 30.0, 0.1, -v))             # constant-range ghost
    pts.append((5, 45.0 - 2.0 * t % 40, 3.6, 2.0))  # adjacent-lane car pulling away slowly
    rr.init("points", len(pts))
    for j, (tid, dd, yy, vr) in enumerate(pts):
      p = rr.points[j]
      p.trackId, p.dRel, p.yRel, p.vRel, p.measured = tid, dd, yy, vr, True
      p.aRel, p.yvRel = math.nan, math.nan
    seq.append((cs, md, fp, rr))
    a = -2.5 if d < 60 else 0.0
    v = max(v + a * DT, 0.0)
    x += v * DT
  return seq


def run_radard(seq, monkeypatch, toggles, with_hook=True, events=None, mutate=None):
  monkeypatch.setattr(frogpilot_variables, "get_frogpilot_toggles", lambda sm=None: toggles)
  rd = radard.RadarD(0.05, 0)
  if with_hook:
    assert rd.stationary_lead_shadow is not None
    if events is not None:
      rd.stationary_lead_shadow.event_fn = lambda name, **kw: events.append((name, kw))
    if mutate is not None:
      mutate(rd)
  else:
    rd.stationary_lead_shadow = None
  sm = FakeSM()
  pm = FakePM()
  out = []
  for i, (cs, md, fp, rr) in enumerate(seq):
    mono = int((1000.0 + i * DT) * 1e9)
    sm.put("carState", cs, mono)
    sm.put("frogpilotPlan", fp, mono)
    if i >= 3:
      sm.put("modelV2", md, mono)
    elif i == 0:
      sm.data["modelV2"] = log.ModelDataV2.new_message().as_reader()
      sm.logMonoTime["modelV2"] = 0
    rd.update(sm, rr.as_reader())
    pm.sent.clear()
    rd.publish(pm, 1.0)
    rd.update_shadow(sm)  # as radard's main(): after publishing
    out.append(list(pm.sent))
  return out, rd


def radard_variant(seq, isd=0.5, lane_change_every=0, nan_every=0, empty_every=0, stop_plan_every=0, clutter=0):
  """radard_sequence with inputs that change radard's output or stress the hook: IncreasedStoppedDistance, lane change
  frames (FrogPilot's human lane changes), NaN/inf radar points, frames without radar points, model plans that stop
  within their horizon (with lane lines the hook then reads), stationary clutter in and next to the path"""
  out = []
  for i, (cs, md, _fp, rr) in enumerate(seq):
    md2 = md.as_reader().as_builder()
    md2.laneLineProbs = [0.1, 0.9, 0.9, 0.1]
    if lane_change_every and i % lane_change_every in (1, 2, 3):
      md2.meta.laneChangeState = log.LaneChangeState.laneChangeStarting
      md2.meta.laneChangeDirection = log.LaneChangeDirection.left if (i // lane_change_every) % 2 else log.LaneChangeDirection.right
    if stop_plan_every and i % stop_plan_every == 0:
      md2.position.x = [min(x, 40.0) for x in md2.position.x]
    fp2 = custom.FrogPilotPlan.new_message(increasedStoppedDistance=isd)
    pts = [(p.trackId, p.dRel, p.yRel, p.vRel) for p in rr.points]
    if nan_every and i % nan_every == 0:
      pts += [(77, math.nan, 0.0, -10.0), (78, 40.0, math.nan, math.nan), (79, math.inf, 0.0, -10.0)]
    if empty_every and i % empty_every == 0:
      pts = []
    for k in range(clutter):
      pts.append((5000 + i * clutter + k, 5.0 + (i * 37 + k * 13) % 170, ((k % 7) - 3) * 0.4, -cs.vEgo))
    rr2 = car.RadarData.new_message()
    rr2.init("points", len(pts))
    for j, (tid, d, y, vr) in enumerate(pts):
      p = rr2.points[j]
      p.trackId, p.dRel, p.yRel, p.vRel, p.measured = tid, d, y, vr, True
      p.aRel, p.yvRel = math.nan, math.nan
    out.append((cs, md2, fp2, rr2))
  return out


TOGGLES = {
  "ldp25_adj": SimpleNamespace(lead_detection_probability=0.25, adjacent_lead_tracking=True, human_lane_changes=True),
  "ldp75_noadj": SimpleNamespace(lead_detection_probability=0.75, adjacent_lead_tracking=False, human_lane_changes=False),
  "ldp50_hlc": SimpleNamespace(lead_detection_probability=0.5, adjacent_lead_tracking=False, human_lane_changes=True),
}
VARIANTS = {
  "plain": {},
  "lanechange": {"lane_change_every": 9},
  "nan": {"nan_every": 5},
  "empty_stopplan": {"empty_every": 11, "stop_plan_every": 6},
  "clutter": {"clutter": 12},
}


@pytest.fixture(scope="module")
def sequence():
  return radard_sequence()


class TestRadardHook:
  @pytest.mark.parametrize("toggles", [TOGGLES_ON, TOGGLES_OFF], ids=["adjacent_on", "adjacent_off"])
  def test_published_bytes_identical(self, sequence, monkeypatch, toggles):
    events = []
    with_hook, rd = run_radard(sequence, monkeypatch, toggles, True, events)
    without, _ = run_radard(sequence, monkeypatch, toggles, False)
    assert rd.stationary_lead_shadow is not None  # ran to the end without an exception
    assert len(with_hook) == len(without) == len(sequence)
    for i, (a, b) in enumerate(zip(with_hook, without, strict=True)):
      assert [s for s, _ in a] == ["radarState", "frogpilotRadarState", "liveTracks"]
      assert a == b, f"cycle {i}"
    # not vacuous: the hook saw the stopped car before radard took it as leadOne, and radard did take it
    states = [(kw["state"], kw.get("reason")) for _, kw in events]
    assert ("start", None) in states and ("end", "acquired") in states
    start = next(kw for _, kw in events if kw["state"] == "start")
    end = next(kw for _, kw in events if kw["state"] == "end")
    assert start["dRel"] > 130.0 and 60.0 < end["dRel"] <= 70.5 and end["leadRadar"]
    assert all(name == "stationary_lead_shadow" for name, _ in events)
    radar_leads = 0
    for a in with_hook:
      with log.Event.from_bytes(a[0][1]) as evt:
        radar_leads += evt.radarState.leadOne.status and evt.radarState.leadOne.radar
    assert radar_leads > 50

  @pytest.mark.parametrize("toggles, isd, kind", [
    ("ldp25_adj", 0.0, "plain"), ("ldp75_noadj", 3.0, "plain"), ("ldp50_hlc", 0.5, "lanechange"), ("ldp25_adj", 0.5, "lanechange"),
    ("ldp25_adj", 3.0, "nan"), ("ldp75_noadj", 0.0, "empty_stopplan"), ("ldp25_adj", 0.5, "clutter"), ("ldp50_hlc", 3.0, "clutter"),
  ])
  def test_published_bytes_identical_matrix(self, sequence, monkeypatch, toggles, isd, kind):
    seq = radard_variant(sequence, isd=isd, **VARIANTS[kind])
    events = []
    with_hook, rd = run_radard(seq, monkeypatch, TOGGLES[toggles], True, events)
    without, _ = run_radard(seq, monkeypatch, TOGGLES[toggles], False)
    assert rd.stationary_lead_shadow is not None and with_hook == without
    assert any(kw["state"] == "start" for _, kw in events)

  def test_tracks_untouched(self, sequence, monkeypatch):
    # radard's Track objects (Kalman state, FrogPilot's radarful filter and adjacent-lead flags) evolve the same way
    seq = radard_variant(sequence, clutter=4, lane_change_every=9)
    states = []
    for with_hook in (True, False):
      monkeypatch.setattr(frogpilot_variables, "get_frogpilot_toggles", lambda sm=None: TOGGLES["ldp25_adj"])
      rd = radard.RadarD(0.05, 0)
      if with_hook:
        rd.stationary_lead_shadow.event_fn = lambda *a, **k: None
      else:
        rd.stationary_lead_shadow = None
      sm, pm = FakeSM(), FakePM()
      st = []
      for i, (cs, md, fp, rr) in enumerate(seq):
        mono = int((1000.0 + i * DT) * 1e9)
        for name, msg in (("carState", cs), ("frogpilotPlan", fp), ("modelV2", md)):
          sm.put(name, msg, mono)
        rd.update(sm, rr.as_reader())
        rd.publish(pm, 1.0)
        rd.update_shadow(sm)
        st.append(sorted((k, tr.dRel, tr.yRel, tr.vRel, tr.vLead, tr.vLeadK, tr.aLeadK, tr.aLeadTau.x, tr.cnt, tr.leadLeft,
                          tr.leadRight, tr.radarfulFilter.x) for k, tr in rd.tracks.items()))
      states.append(st)
    assert repr(states[0]) == repr(states[1])

  def test_runs_after_publishing(self, sequence, monkeypatch):
    # radard's update() does not run the hook: main() runs it after publishing and monitor_time (radarState and its
    # cumLagMs do not wait for it)
    import inspect
    assert "stationary_lead_shadow" not in inspect.getsource(radard.RadarD.update)
    src = inspect.getsource(radard.main)
    assert src.index("RD.publish(") < src.index("rk.monitor_time()") < src.index("RD.update_shadow(sm)")
    events = []
    monkeypatch.setattr(frogpilot_variables, "get_frogpilot_toggles", lambda sm=None: TOGGLES_OFF)
    rd = radard.RadarD(0.05, 0)
    rd.update_shadow(FakeSM())  # before the first update: nothing to read, no exception
    rd.stationary_lead_shadow.event_fn = lambda name, **kw: events.append(kw)
    sm = FakeSM()
    for i, (cs, md, fp, rr) in enumerate(sequence[:60]):
      for name, msg in (("carState", cs), ("frogpilotPlan", fp), ("modelV2", md)):
        sm.put(name, msg, int((1000.0 + i * DT) * 1e9))
      rd.update(sm, rr.as_reader())
    assert events == [] and rd.stationary_lead_shadow.detector.t is None

  @pytest.mark.parametrize("where", ["event_fn", "step_mid_run"])
  def test_failures_change_nothing(self, sequence, monkeypatch, where):
    calls = []
    monkeypatch.setattr(radard.cloudlog, "exception", lambda *a, **k: calls.append(a))
    seq = radard_variant(sequence, isd=1.0, lane_change_every=13)

    def mutate(rd):
      hook = rd.stationary_lead_shadow
      if where == "event_fn":
        def bad(name, **kw):
          raise TypeError("not serializable")
        hook.event_fn = bad
      else:
        orig, n = hook.detector.step, [0]

        def step(*a, **k):
          n[0] += 1
          if n[0] == 150:
            raise RuntimeError("mid run")
          return orig(*a, **k)
        hook.detector.step = step
    with_hook, rd = run_radard(seq, monkeypatch, TOGGLES["ldp25_adj"], True, mutate=mutate)
    without, _ = run_radard(seq, monkeypatch, TOGGLES["ldp25_adj"], False)
    assert with_hook == without and len(calls) == 1 and rd.stationary_lead_shadow is None

  def test_adapter_lanes_and_lead_position(self):
    # through the adapter: a plan that stops at 60 m on a R 300 m curve, the lane lines carry the curve to the stopped
    # car 150 m ahead; a radar leadOne closer but in the next lane does not hide it
    k = 1.0 / 300.0
    logged = []
    hook = RadardShadowHook(event_fn=lambda name, **kw: logged.append(kw))
    sm = FakeSM()
    fp = custom.FrogPilotPlan.new_message(increasedStoppedDistance=0.5)
    x, v = 0.0, 15.0
    for i in range(40):
      t = 1000.0 + i * DT
      mono = int(t * 1e9)
      md = log.ModelDataV2.new_message()
      md.position.x, md.position.y = decel_plan(v, -v * v / 120.0, k=k)
      md.init("laneLines", 4)
      for j, off in enumerate((-5.4, -1.8, 1.8, 5.4)):
        md.laneLines[j].x = LANE_X
        md.laneLines[j].y = [off - k * xx * xx / 2.0 for xx in LANE_X]
      md.laneLineProbs = [0.2, 0.9, 0.9, 0.2]
      sm.put("modelV2", md, mono)
      sm.put("carState", car.CarState.new_message(vEgo=v), mono)
      sm.put("frogpilotPlan", fp, mono)
      d = 150.0 - x
      y_curve = k * (d + 1.52) ** 2 / 2.0
      tracks = {10: SimpleNamespace(dRel=d, yRel=0.1 + y_curve, vRel=-v, vLead=0.0, measured=True),
                20: SimpleNamespace(dRel=40.0, yRel=3.6 + k * 41.52 ** 2 / 2.0, vRel=0.0, vLead=v, measured=True)}
      rs = log.RadarState.new_message()
      rs.leadOne.status, rs.leadOne.radar, rs.leadOne.radarTrackId = True, True, 20
      rs.leadOne.dRel, rs.leadOne.yRel, rs.leadOne.vLead = 39.5, tracks[20].yRel, v
      hook.update(t, sm, tracks, rs.as_reader())
      x += v * DT
    st = [e for e in logged if e["state"] == "start"]
    assert len(st) == 1 and st[0]["pathMode"] == "lanes" and st[0]["pathEnd"] < 61.0 and abs(st[0]["off"]) < 0.3
    assert st[0]["leadStatus"] and st[0]["leadOff"] > 3.0 and st[0]["dRel"] > 135.0

  def test_hook_exception_disables_once(self, sequence, monkeypatch):
    calls = []
    monkeypatch.setattr(radard.cloudlog, "exception", lambda *a, **k: calls.append(a))

    def boom(*args, **kwargs):
      raise ValueError("boom")

    def mutate(rd):
      monkeypatch.setattr(rd.stationary_lead_shadow, "update", boom)
    with_hook, rd = run_radard(sequence[:60], monkeypatch, TOGGLES_OFF, True, mutate=mutate)
    without, _ = run_radard(sequence[:60], monkeypatch, TOGGLES_OFF, False)
    assert with_hook == without
    assert len(calls) == 1 and rd.stationary_lead_shadow is None

  def test_detector_exception_inside_step(self, sequence, monkeypatch):
    calls = []
    monkeypatch.setattr(radard.cloudlog, "exception", lambda *a, **k: calls.append(a))

    def mutate(rd):
      monkeypatch.setattr(rd.stationary_lead_shadow.detector, "_associate", lambda *a: 1 / 0)
    with_hook, rd = run_radard(sequence[:40], monkeypatch, TOGGLES_ON, True, mutate=mutate)
    without, _ = run_radard(sequence[:40], monkeypatch, TOGGLES_ON, False)
    assert with_hook == without and len(calls) == 1 and rd.stationary_lead_shadow is None

  def test_env_disable(self, monkeypatch):
    monkeypatch.setenv("STATIONARY_LEAD_SHADOW", "0")
    assert RadardShadowHook.create() is None
    monkeypatch.setattr(frogpilot_variables, "get_frogpilot_toggles", lambda sm=None: TOGGLES_OFF)
    assert radard.RadarD(0.05, 0).stationary_lead_shadow is None
    monkeypatch.setenv("STATIONARY_LEAD_SHADOW", "1")
    assert isinstance(RadardShadowHook.create(), RadardShadowHook)

  def test_radard_runs_without_the_module(self, sequence, monkeypatch):
    monkeypatch.setitem(sys.modules, "openpilot.selfdrive.controls.lib.stationary_lead_shadow", None)  # import fails
    mod = importlib.reload(radard)
    try:
      assert mod.RadardShadowHook is None
      monkeypatch.setattr(frogpilot_variables, "get_frogpilot_toggles", lambda sm=None: TOGGLES_OFF)
      rd = mod.RadarD(0.05, 0)
      assert rd.stationary_lead_shadow is None
      sm = FakeSM()
      cs, md, fp, rr = sequence[10]
      for name, msg in (("carState", cs), ("modelV2", md), ("frogpilotPlan", fp)):
        sm.put(name, msg, 1)
      rd.update(sm, rr.as_reader())
      rd.update_shadow(sm)
    finally:
      monkeypatch.undo()
      importlib.reload(radard)
    assert radard.RadardShadowHook is RadardShadowHook

  def test_logged_event_is_cloudlog_compatible(self):
    # what cloudlog.event serializes: plain JSON types only
    import json
    w = World(15.0, objects=[Obj(160.0, lead_below=70.0)])
    ev, _ = run_world(w, 8.0)
    for e in ev:
      e.pop("_silent", None)
      assert json.loads(json.dumps(e, allow_nan=False)) == e
