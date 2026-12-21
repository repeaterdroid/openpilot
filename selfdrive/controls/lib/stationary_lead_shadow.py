"""
Stationary-lead shadow detector: LOG ONLY, it changes nothing radard publishes.

radard accepts a radar-only stationary track as leadOne only below V_EGO_STATIONARY (4 m/s, within 25 m). Above that a
stopped car becomes the lead only once the driving model's lead probability passes FrogPilot's lead_detection_probability.
On real drives that happened as little as 1 s before a stop, although the radar had reported the stopped car 100+ m
earlier.

This module looks for a stopped (or nearly stopped) object in the predicted path in radard's radar points. It does so at
the speeds where radard ignores such tracks and the current leadOne is not that object yet. It reports the object
through cloudlog: 'stationary_lead_shadow' events with state 'start', 'active' (at most 1 Hz) and 'end'. That way the
timing and the false positives can be measured on real drives before anything acts on it.

Detection, per radar cycle:
  * candidate point: 3-180 m ahead, |vEgo + vRel| below V_STATIONARY plus the wheel-speed scale uncertainty, and within
    a corridor around the model's predicted path (modelV2.position at the point's distance; radar yRel is + left, model
    y is + right, so the offset is yRel + path_y) whose half-width grows with distance. A plan that stops within its
    horizon is used up to where it stops; beyond the plan's end the path follows the lane centre (laneLines 1 and 2) when
    the model sees both lines, otherwise the plan's heading over its last 10 m;
  * points are associated into objects by their position along the road (ego odometer + dRel), not by trackId: the
    radar's slots change under a tracked object and every change is a new trackId;
  * an object qualifies after MIN_AGE with enough hits (a lower hit ratio is accepted at long range), and only if its
    position along the road holds still (dRel shrinks at about vEgo, checked by a least-squares slope, independently of
    the Doppler speed);
  * no episode while leadOne already is that object (radar trackId or position match, or a vision lead at about that
    distance), or while a radar leadOne that is itself in the path is closer than it (a lead that is changing lanes out
    of the path no longer hides what it reveals);
  * an episode reports the closest qualifying object, from vEgo >= V_EGO_MIN_START, until openpilot takes it as leadOne
    ('acquired'), the ego stops, the object leaves the path (with hysteresis: the corridor narrows with distance, a
    stationary object's offset does not), moves, is passed or lost, or a closer one supersedes it.

Every episode carries labels that do not gate it: firstD/firstTtc (where the object was first seen in the path) and
'label': 'reveal' (an in-path leadOne was in front of it within the last 3 s and no longer is: a cut-out), 'drivable'
(a moving in-path lead is beyond it: that lead drove over the spot), 'late' (first seen closer than 120 m and 4.5 s:
typical of joints, plates and other drivable road features) or 'normal'.

StationaryLeadShadow.step() takes plain values and this file imports nothing from openpilot at module level. The
offline replay tool can therefore load this file by path and run the very same code over logged liveTracks, modelV2,
carState and radarState. RadardShadowHook is radard's adapter: radard calls it after publishing (in the wait for the
next radar frame); it reads radard's state (never writes to it) and sends the events to cloudlog.
"""
import math
import os
from bisect import bisect_right
from collections import deque
from itertools import islice
from operator import lt
from typing import NamedTuple

VERSION = 2
EVENT_NAME = "stationary_lead_shadow"
ENV_DISABLE = "STATIONARY_LEAD_SHADOW"  # "0" turns the hook off (no Params key: the install branch ships compiled params)

RADAR_TO_CAMERA = 1.52   # radard: the radar is ~1.52 m ahead of the model frame origin

# ego speed
V_EGO_MIN_START = 4.0    # radard's V_EGO_STATIONARY: below it radard itself takes close stationary radar tracks
V_EGO_STOPPED = 0.3      # an active episode ends when the ego has stopped

# candidate points
V_STATIONARY = 1.5       # |absolute speed| of a stopped or nearly stopped object, m/s
V_EGO_SCALE_ERR = 0.03   # wheel-speed scale uncertainty, as a fraction of vEgo, added to V_STATIONARY
D_MIN, D_MAX = 3.0, 180.0
LAT_TOL_BASE, LAT_TOL_PER_M, LAT_TOL_MAX = 1.0, 0.007, 2.0  # half-width of the path corridor at distance d
LAT_TRACK_MARGIN = 1.5   # objects are followed this far outside the corridor, to see them leave the path
LAT_EXIT_MARGIN = 0.5    # an episode's object leaves the path only beyond max(tol at the start, tol(d)) + this

# model path
EXTRAP_BASE = 10.0       # m of plan whose heading extends it beyond its end
MIN_EXTRAP_BASE = 5.0    # a shorter plan is extended straight ahead
LANE_PROB_MIN = 0.5      # both inner lane lines at least this probable: the lane centre extends the plan
LANE_WIDTH_MIN, LANE_WIDTH_MAX = 2.4, 5.0

# association into objects
ASSOC_GATE_BASE, ASSOC_GATE_PER_M = 2.0, 0.02  # along the road, m
ASSOC_LAT_GATE = 1.5     # lateral, m
S_ALPHA = 0.3            # filter gain of an object's position along the road
OFF_ALPHA = 0.3          # filter gain of its offset from the path
MAX_IDS = 16             # trackIds remembered per object
MAX_OBJECTS = 32         # beyond this the stalest objects are dropped (bounded cost in clutter)

# qualification
MIN_AGE = 0.75           # s from the first hit
WINDOW = 1.5             # s, window for the hit ratio and the drift slope
MIN_HITS = 10
MIN_HIT_RATIO = 0.7
MIN_HIT_RATIO_FAR = 0.55  # radar returns of a far object drop out more often: from HIT_RATIO_D0 to HIT_RATIO_D1 m
HIT_RATIO_D0, HIT_RATIO_D1 = 100.0, 150.0
MAX_STALE = 0.25         # s, a qualifying object must have been seen this recently
DRIFT_BASE, DRIFT_PER_V = 1.5, 0.03  # max |d(odometer + dRel)/dt|, m/s (+ per m/s of vEgo)
MIN_DRIFT_SPAN = 0.5     # s of hits needed for the slope

# episodes
LOST_TIME = 1.0          # s without a hit: object dropped
PASS_MARGIN = 1.0        # m behind the radar: object passed
LEFT_PATH_TIME = 0.5
MOVING_TIME = 0.3
RESTART_HOLD = 1.0       # s before an object that ended an episode (or was leadOne) can start a new one
ACTIVE_PERIOD = 1.0      # s between 'active' events
STOP_GAP = 6.0           # long_mpc's stopped-lead gap, for the decel needed to stop short of the object
MAX_DT = 1.0             # a longer gap between cycles resets the detector

# leadOne vs object
LEAD_GATE_BASE, LEAD_GATE_PER_M = 2.5, 0.05  # radar lead at the object's position
LEAD_GATE_VISION_FRAC, LEAD_GATE_VISION_MIN = 0.25, 5.0  # vision lead (radard's match_vision_to_track tolerance)
LEAD_V_MATCH = V_STATIONARY + 2.0  # a lead moving faster than this is not the stationary object
LEAD_IN_PATH_MARGIN = 0.5  # a closer radar leadOne hides the object only while it is within lat_tol + this of the path

# labels (logged, never gates)
REVEAL_WINDOW = 3.0      # s: an in-path leadOne in front of the object this recently makes its episode a 'reveal'
LATE_D, LATE_TTC = 120.0, 4.5  # first seen in the path closer than both: 'late'
MODEL_PROB_DRIVABLE = 0.3  # a moving model lead at least this probable beyond the object: 'drivable'

# confidence: the model sees a slow lead about there, even below FrogPilot's lead_detection_probability (0.25-0.5)
MODEL_PROB_SEEN = 0.15
MODEL_V_SLOW = 3.0

# log rate: 'start' takes two tokens (its 'end' is always logged); 'active' is limited by ACTIVE_PERIOD
TOKENS_MAX = 8.0
TOKEN_RATE = 1.0 / 3.0   # per s


class Point(NamedTuple):
  track_id: int
  d_rel: float
  y_rel: float    # + left
  v_rel: float
  v_lead: float   # absolute speed: vRel + vEgo
  measured: bool


class Lead(NamedTuple):
  status: bool
  d_rel: float    # as published (radard subtracts FrogPilot's IncreasedStoppedDistance)
  d_true: float   # sensor distance: the radar track's own dRel, or d_rel + increasedStoppedDistance
  v_lead: float
  radar: bool
  track_id: int
  model_prob: float
  y_rel: float = math.nan  # + left; NaN: unknown (a closer radar lead is then taken to be in the path)


NO_LEAD = Lead(False, 0.0, 0.0, 0.0, False, -1, 0.0)


def make_lead(status, d_rel, v_lead, radar, track_id, model_prob, increased_stopped_distance, point_d=None, y_rel=math.nan):
  """Lead from radarState.leadOne; point_d: {trackId: dRel} of this cycle's radar points (at least the lead's)"""
  if not status:
    return NO_LEAD
  d_true = d_rel + increased_stopped_distance
  if radar and point_d is not None and track_id in point_d:
    d_true = point_d[track_id]
  return Lead(True, float(d_rel), float(d_true), float(v_lead), bool(radar), int(track_id), float(model_prob), float(y_rel))


def lat_tol(d):
  return min(LAT_TOL_BASE + LAT_TOL_PER_M * d, LAT_TOL_MAX)


def assoc_gate(d):
  return ASSOC_GATE_BASE + ASSOC_GATE_PER_M * max(d, 0.0)


def min_hit_ratio(d):
  f = min(max((d - HIT_RATIO_D0) / (HIT_RATIO_D1 - HIT_RATIO_D0), 0.0), 1.0)
  return MIN_HIT_RATIO + (MIN_HIT_RATIO_FAR - MIN_HIT_RATIO) * f


def stop_decel(v_ego, d):
  """constant decel that stops the ego STOP_GAP short of an object d ahead"""
  return v_ego * v_ego / (2.0 * max(d - STOP_GAP, 0.5))


def _interp(x, xs, ys):
  if x <= xs[0]:
    return ys[0]
  if x >= xs[-1]:
    return ys[-1]
  i = bisect_right(xs, x) - 1
  return ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i])


class ModelPath:
  """the model's predicted path: y (+ right) at a distance x ahead of the model frame origin"""
  __slots__ = ("xs", "ys", "x_end", "y_end", "slope", "lane_x", "lane_l", "lane_r", "lane_c_end", "mode", "cut")

  def __init__(self, xs, ys, cut):
    self.xs, self.ys = xs, ys
    self.x_end, self.y_end = xs[-1], ys[-1]
    self.cut = cut           # the plan stopped (x stopped increasing) at index len(xs)
    self.slope = 0.0
    self.lane_x = self.lane_l = self.lane_r = None
    self.lane_c_end = 0.0    # lane centre at x_end
    self.mode = "plan"       # the plan reaches D_MAX; else how it is extended beyond x_end: 'lanes', 'heading', 'straight'

  def y_at(self, x):
    xs = self.xs
    if x < self.x_end:
      if x <= xs[0]:
        return self.ys[0]
      i = bisect_right(xs, x) - 1
      return self.ys[i] + (self.ys[i + 1] - self.ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i])
    lx = self.lane_x
    if lx is not None:
      return self.y_end + 0.5 * (_interp(x, lx, self.lane_l) + _interp(x, lx, self.lane_r)) - self.lane_c_end
    return self.y_end + self.slope * (x - self.x_end)


def make_path(xs, ys, lanes=None):
  """ModelPath from modelV2.position x/y (lists), or None if unusable (missing, or not moving forward: standstill).
  A plan that stops within its horizon is kept up to where it stops (x stops increasing). lanes: (x, left y, right y, left prob, right prob)
  of modelV2.laneLines[1]/[2], used beyond the plan's end."""
  if xs is None or ys is None:
    return None
  n_all = len(xs)
  if n_all < 2 or len(ys) != n_all:
    return None
  n = 1
  while n < n_all and xs[n] > xs[n - 1]:  # (NaN compares False)
    n += 1
  if n < 2 or not (math.isfinite(xs[0]) and xs[n - 1] < math.inf):  # (no forward step at all: standstill)
    return None
  for k in range(n):
    if not math.isfinite(ys[k]):
      return None
  path = ModelPath(xs if n == n_all else xs[:n], ys if n == n_all else ys[:n], n < n_all)
  x_end = path.x_end
  if x_end >= D_MAX + RADAR_TO_CAMERA:
    return path
  path.mode = "straight"
  if lanes is not None and _lane_extension(path, lanes):
    return path
  j = max(bisect_right(path.xs, x_end - EXTRAP_BASE) - 1, 0)
  if x_end - path.xs[j] >= MIN_EXTRAP_BASE:
    path.slope = (path.y_end - path.ys[j]) / (x_end - path.xs[j])
    path.mode = "heading"
  return path


def _lane_extension(path, lanes):
  """extend the path beyond its end along the lane centre, keeping its offset from the centre at its end"""
  lx, yl, yr, pl, pr = lanes
  if not (pl >= LANE_PROB_MIN and pr >= LANE_PROB_MIN):
    return False
  n = len(lx)
  if n < 2 or len(yl) != n or len(yr) != n or not (math.isfinite(lx[0]) and math.isfinite(lx[-1]) and lx[-1] > path.x_end):
    return False
  if not (all(map(lt, lx, islice(lx, 1, None))) and math.isfinite(sum(yl) + sum(yr))):  # (x increasing; no NaN or inf in y)
    return False
  y_l, y_r = _interp(path.x_end, lx, yl), _interp(path.x_end, lx, yr)
  if not LANE_WIDTH_MIN <= y_r - y_l <= LANE_WIDTH_MAX:
    return False
  path.lane_x, path.lane_l, path.lane_r = lx, yl, yr
  path.lane_c_end = 0.5 * (y_l + y_r)
  path.mode = "lanes"
  return True


def _since(times, w0):
  """the trailing items of a time-ordered deque at or after w0 (items are times, or tuples starting with a time)"""
  out = []
  for item in reversed(times):
    if (item[0] if isinstance(item, tuple) else item) < w0:
      break
    out.append(item)
  out.reverse()
  return out


def _slope(samples):
  """least-squares slope of (t, s, ...) samples"""
  n = len(samples)
  mt = sum(h[0] for h in samples) / n
  ms = sum(h[1] for h in samples) / n
  stt = sum((h[0] - mt) ** 2 for h in samples)
  if stt <= 0.0:
    return 0.0
  return sum((h[0] - mt) * (h[1] - ms) for h in samples) / stt


def _r(x, nd=2):
  return round(float(x), nd) if math.isfinite(x) else None


class _Object:
  __slots__ = ("oid", "first_t", "last_t", "s", "off", "ids", "last_tid", "hist", "d", "y", "v", "measured", "tol",
               "n_pts", "max_pts", "out_since", "moving_since", "lead_t", "hold_until", "blocked", "first_d", "first_ttc",
               "over_t", "exit_tol")

  def __init__(self, oid, t, s, off):
    self.oid = oid
    self.first_t = t
    self.last_t = t
    self.s = s              # position along the road in the detector's odometer frame
    self.off = off          # filtered offset from the predicted path, + left
    self.ids = []
    self.last_tid = -1
    self.hist = deque(maxlen=64)  # (t, s measured, offset) per hit
    self.d = self.y = self.v = 0.0
    self.measured = True
    self.tol = lat_tol(0.0)
    self.n_pts = 0
    self.max_pts = 0
    self.out_since = None
    self.moving_since = None
    self.lead_t = -math.inf  # last time leadOne was this object
    self.hold_until = -math.inf
    self.blocked = False     # an in-path radar leadOne is closer
    self.first_d = 0.0       # dRel and TTC at the first in-path hit
    self.first_ttc = 99.0
    self.over_t = -math.inf  # last time a moving in-path lead was beyond it
    self.exit_tol = None     # while it is an episode's object: tol at the start + LAT_EXIT_MARGIN


class _Episode:
  __slots__ = ("ep", "obj", "start_t", "last_log_t", "silent", "d0", "v0", "decel0", "label")

  def __init__(self, ep, obj, t, v_ego, silent, label):
    self.ep = ep
    self.obj = obj
    self.start_t = t
    self.last_log_t = t
    self.silent = silent
    self.d0 = obj.d
    self.v0 = v_ego
    self.decel0 = stop_decel(v_ego, obj.d)
    self.label = label


class StationaryLeadShadow:
  """the detector core: plain inputs, returns the events (dicts) of this cycle; suppressed ones carry '_silent': True"""

  def __init__(self):
    self.reset()
    self.episodes = 0
    self.suppressed = 0
    self.tokens = TOKENS_MAX
    self.trace = None  # a list: per-point association records are appended to it (offline diagnosis only)

  def reset(self):
    self.t = None
    self.odo = 0.0
    self.objects: list[_Object] = []
    self.cycles = deque(maxlen=64)
    self.ep: _Episode | None = None
    self.next_oid = 0
    self._path_src = (None, None, None)
    self._path = None
    self.lead_off = math.nan  # this cycle's leadOne offset from the path (radar leads), + left
    self.lead_lim = math.nan  # and the offset up to which it hides objects behind it
    self.lead_hist = deque(maxlen=int(REVEAL_WINDOW * 25))  # (t, position along the road) of a leadOne in the path

  # ------------------------------------------------------------------------------------------------- per cycle

  def step(self, t, v_ego, a_ego, points, path_x, path_y, model_prob=0.0, model_d=math.nan, lead=NO_LEAD, model_v=math.nan,
           lanes=None):
    """
    t: monotonic time, s; points: iterable of Point; path_x/path_y: modelV2.position.x/y (lists);
    model_prob/model_d/model_v: modelV2.leadsV3[0].prob, x[0] - RADAR_TO_CAMERA and v[0]; lead: Lead of this cycle's
    leadOne; lanes: (x, y, y, prob, prob) of modelV2.laneLines[1]/[2] and laneLineProbs (only needed when the plan ends
    short of D_MAX)
    """
    events = []
    dt = 0.0
    if self.t is not None:
      dt = t - self.t
      if not 0.0 <= dt <= MAX_DT:  # time jump (replay of non-adjacent segments, process stall): start over
        if self.ep is not None:
          events.append(self._end(t, v_ego, a_ego, lead, model_prob, model_d, model_v, "reset"))
        self.reset()
        dt = 0.0
    self.t = t
    self.odo += max(v_ego, 0.0) * dt
    self.cycles.append(t)

    src = self._path_src
    if path_x is not src[0] or path_y is not src[1] or lanes is not src[2]:  # the adapter passes the same lists per model frame
      self._path_src = (path_x, path_y, lanes)
      self._path = make_path(path_x, path_y, lanes)
    moving_ids = self._associate(t, v_ego, points, self._path)

    # drop lost and passed objects
    keep = []
    for obj in self.objects:
      if t - obj.last_t > LOST_TIME or obj.s - self.odo < -PASS_MARGIN:
        continue
      if obj.last_tid in moving_ids:
        if obj.moving_since is None:
          obj.moving_since = t
      elif obj.last_t == t:
        obj.moving_since = None
      keep.append(obj)
    if len(keep) > MAX_OBJECTS:  # clutter: keep the episode's object and the most recently seen ones
      ep_obj = self.ep.obj if self.ep is not None else None
      ranked = sorted(keep, key=lambda o: (o is ep_obj, o.last_t, o.first_t), reverse=True)
      dropped = {o.oid for o in ranked[MAX_OBJECTS:]}
      keep = [o for o in keep if o.oid not in dropped]
    self.objects = keep

    lead_in_path = self._lead_in_path(lead)
    if lead.status and lead_in_path and math.isfinite(lead.d_true):
      self.lead_hist.append((t, self.odo + lead.d_true))
    lead_moving = lead.status and abs(lead.v_lead) > LEAD_V_MATCH
    model_moving = model_prob >= MODEL_PROB_DRIVABLE and model_v > LEAD_V_MATCH
    for obj in self.objects:
      rel = self._lead_relation(obj, lead)
      if rel == "match":
        obj.lead_t = t
      elif rel == "beyond" and lead_moving and lead_in_path:
        obj.over_t = t
      if model_moving and model_d > obj.d + max(LEAD_GATE_VISION_FRAC * obj.d, LEAD_GATE_VISION_MIN):
        obj.over_t = t
      obj.blocked = rel == "closer" and lead.radar and lead_in_path

    self.tokens = min(TOKENS_MAX, self.tokens + TOKEN_RATE * dt)
    if self.ep is not None:
      reason = self._end_reason(t, v_ego)
      if reason is not None:
        events.append(self._end(t, v_ego, a_ego, lead, model_prob, model_d, model_v, reason))

    if self.ep is None and v_ego >= V_EGO_MIN_START:
      cands = [o for o in self.objects if self._can_start(o, t, v_ego)]
      if cands:
        obj = min(cands, key=lambda o: o.d)
        silent = self.tokens < 2.0
        if silent:
          self.suppressed += 1
        else:
          self.tokens -= 2.0
        self.episodes += 1
        obj.exit_tol = obj.tol + LAT_EXIT_MARGIN
        self.ep = _Episode(self.episodes, obj, t, v_ego, silent, self._label(obj, t, lead))
        ev = self._fields(obj, t, v_ego, a_ego, lead, model_prob, model_d, model_v)
        ev.update(state="start", ids=list(obj.ids[-8:]), suppressed=self.suppressed)
        events.append(ev)
    elif self.ep is not None and t - self.ep.last_log_t >= ACTIVE_PERIOD - 1e-6:
      self.ep.last_log_t = t
      ev = self._fields(self.ep.obj, t, v_ego, a_ego, lead, model_prob, model_d, model_v)
      ev.update(state="active", ids=list(self.ep.obj.ids[-8:]))
      events.append(ev)
    return events

  def _associate(self, t, v_ego, points, path):
    """update objects with this cycle's stationary points near the path; returns the trackIds of moving points"""
    moving_ids = set()
    trace = self.trace
    if path is None:
      if trace is not None:
        trace.append(("nopath",))
      return moving_ids
    tol_v = V_STATIONARY + V_EGO_SCALE_ERR * max(v_ego, 0.0)
    groups: dict[int, list] = {}
    by_oid = {o.oid: o for o in self.objects}
    for p in points:
      d = p.d_rel
      if not D_MIN <= d <= D_MAX:
        if trace is not None:
          trace.append((p, "range", None, None, None))
        continue
      if not abs(p.v_lead) <= tol_v:  # (NaN counts as moving)
        moving_ids.add(p.track_id)
        if trace is not None:
          trace.append((p, "moving", None, None, None))
        continue
      off = p.y_rel + path.y_at(d + RADAR_TO_CAMERA)
      tol = lat_tol(d)
      if not abs(off) <= tol + LAT_TRACK_MARGIN:
        if trace is not None:
          trace.append((p, "outside", off, tol, None))
        continue
      s_meas = self.odo + d
      obj = self._match(p, s_meas, off, by_oid.values())
      if obj is None:
        if abs(off) > tol:
          if trace is not None:
            trace.append((p, "margin", off, tol, None))
          continue  # only in-path points start objects
        obj = _Object(self.next_oid, t, s_meas, off)
        obj.first_d = d
        closing = v_ego - p.v_lead
        obj.first_ttc = min(d / closing, 99.0) if closing > 0.1 else 99.0
        self.next_oid += 1
        by_oid[obj.oid] = obj
        self.objects.append(obj)
        if trace is not None:
          trace.append((p, "new", off, tol, obj.oid))
      elif trace is not None:
        trace.append((p, "obj", off, tol, obj.oid))
      groups.setdefault(obj.oid, []).append((p, s_meas, off, tol))

    for oid, group in groups.items():
      obj = by_oid[oid]
      same = [g for g in group if g[0].track_id == obj.last_tid]
      p, s_meas, off, tol = same[0] if same else min(group, key=lambda g: abs(g[1] - obj.s))
      new = not obj.hist
      obj.hist.append((t, s_meas, off))
      obj.s = s_meas if new else obj.s + S_ALPHA * (s_meas - obj.s)
      obj.off = off if new else obj.off + OFF_ALPHA * (off - obj.off)
      obj.d, obj.y, obj.v, obj.measured, obj.tol = p.d_rel, p.y_rel, p.v_lead, bool(p.measured), tol
      if p.track_id not in obj.ids:
        obj.ids.append(p.track_id)
        del obj.ids[:-MAX_IDS]
      obj.last_tid = p.track_id
      obj.last_t = t
      obj.n_pts = len(group)
      obj.max_pts = max(obj.max_pts, obj.n_pts)
      if abs(obj.off) <= self._exit_limit(obj):
        obj.out_since = None
      elif obj.out_since is None:
        obj.out_since = t
    return moving_ids

  @staticmethod
  def _exit_limit(obj):
    """|offset| beyond which the object is outside the path: the corridor, or for an episode's object the corridor at
    its start (it narrows as the object comes closer, the object's offset does not) plus a margin"""
    if obj.exit_tol is None:
      return obj.tol
    return max(obj.exit_tol, obj.tol + LAT_EXIT_MARGIN)

  @staticmethod
  def _match(p, s_meas, off, objects):
    best = None
    best_err = math.inf
    gate = assoc_gate(p.d_rel)
    for obj in objects:
      err = abs(s_meas - obj.s)
      if p.track_id == obj.last_tid and err < 2.0 * gate:
        return obj
      if err < gate and abs(off - obj.off) < ASSOC_LAT_GATE and err < best_err:
        best, best_err = obj, err
    return best

  def _lead_in_path(self, lead):
    """a radar leadOne within the corridor (+ margin) of the path; True when that cannot be told (no yRel, no path)"""
    self.lead_off = self.lead_lim = math.nan
    if not lead.status or not lead.radar or not (math.isfinite(lead.y_rel) and math.isfinite(lead.d_true)) or self._path is None:
      return True
    off = lead.y_rel + self._path.y_at(lead.d_true + RADAR_TO_CAMERA)
    if not math.isfinite(off):
      return True
    self.lead_off, self.lead_lim = off, lat_tol(lead.d_true) + LEAD_IN_PATH_MARGIN
    return abs(off) <= self.lead_lim

  @staticmethod
  def _lead_relation(obj, lead):
    if not lead.status:
      return None
    slow = abs(lead.v_lead) <= LEAD_V_MATCH
    if lead.radar:
      gate = LEAD_GATE_BASE + LEAD_GATE_PER_M * obj.d
      if slow and (lead.track_id in obj.ids or abs(lead.d_true - obj.d) < gate):
        return "match"
      if lead.d_true < obj.d:
        return "closer"  # a radar lead ahead of the object: openpilot follows that one (while it is in the path)
      return "beyond" if lead.d_true > obj.d + gate else None
    gate = max(LEAD_GATE_VISION_FRAC * obj.d, LEAD_GATE_VISION_MIN)
    if abs(lead.d_true - obj.d) < gate:
      return "match" if slow else None
    return "beyond" if lead.d_true > obj.d else None  # (a closer vision lead never hides the object)

  def _qualifies(self, obj, t, v_ego):
    if t - obj.last_t > MAX_STALE or t - obj.first_t < MIN_AGE - 1e-6:
      return False
    if obj.moving_since is not None or abs(obj.off) > obj.tol:
      return False
    w0 = max(obj.first_t, t - WINDOW) - 1e-6
    hits = _since(obj.hist, w0)
    cycles = len(_since(self.cycles, w0))
    if len(hits) < MIN_HITS or len(hits) < min_hit_ratio(obj.d) * cycles:
      return False
    if hits[-1][0] - hits[0][0] < MIN_DRIFT_SPAN - 1e-6:
      return False
    return abs(_slope(hits)) <= DRIFT_BASE + DRIFT_PER_V * max(v_ego, 0.0)

  def _can_start(self, obj, t, v_ego):
    if obj.blocked or t - obj.lead_t < RESTART_HOLD or t < obj.hold_until:
      return False
    return self._qualifies(obj, t, v_ego)

  def gates(self, obj, t, v_ego):
    """every gate of _can_start as (name, passed, value, limit), for offline diagnosis (shadow_replay --explain);
    _can_start() is all(passed)"""
    w0 = max(obj.first_t, t - WINDOW) - 1e-6
    hits = _since(obj.hist, w0)
    cycles = len(_since(self.cycles, w0))
    span = hits[-1][0] - hits[0][0] if hits else 0.0
    slope = _slope(hits) if hits else math.nan
    drift_lim = DRIFT_BASE + DRIFT_PER_V * max(v_ego, 0.0)
    ratio_lim = min_hit_ratio(obj.d)
    return [
      ("stale", t - obj.last_t <= MAX_STALE, t - obj.last_t, MAX_STALE),
      ("age", t - obj.first_t >= MIN_AGE - 1e-6, t - obj.first_t, MIN_AGE),
      ("doppler", obj.moving_since is None, 0.0 if obj.moving_since is None else t - obj.moving_since, 0.0),
      ("corridor", abs(obj.off) <= obj.tol, abs(obj.off), obj.tol),
      ("hits", len(hits) >= MIN_HITS, len(hits), MIN_HITS),
      ("ratio", len(hits) >= ratio_lim * cycles, len(hits) / max(cycles, 1), ratio_lim),
      ("span", span >= MIN_DRIFT_SPAN - 1e-6, span, MIN_DRIFT_SPAN),
      ("drift", abs(slope) <= drift_lim, slope, drift_lim),
      ("blocked", not obj.blocked, self.lead_off, self.lead_lim),  # an in-path radar leadOne is closer
      ("is_lead", t - obj.lead_t >= RESTART_HOLD, t - obj.lead_t, RESTART_HOLD),
      ("hold", t >= obj.hold_until, obj.hold_until - t, 0.0),
    ]

  def _end_reason(self, t, v_ego):
    ep = self.ep
    obj = ep.obj
    if obj not in self.objects:
      return "passed" if obj.s - self.odo < -PASS_MARGIN else "lost"
    if obj.lead_t == t:
      return "acquired"
    if v_ego < V_EGO_STOPPED:
      return "ego_stopped"
    if obj.moving_since is not None and t - obj.moving_since >= MOVING_TIME - 1e-6:
      return "moving"
    if obj.out_since is not None and t - obj.out_since >= LEFT_PATH_TIME - 1e-6:
      return "left_path"
    if obj.blocked:
      return "behind_lead"
    for o in self.objects:
      if o is not obj and o.d < obj.d - assoc_gate(obj.d) and self._can_start(o, t, v_ego):
        return "superseded"
    return None

  def _end(self, t, v_ego, a_ego, lead, model_prob, model_d, model_v, reason):
    ep = self.ep
    obj = ep.obj
    obj.hold_until = t + RESTART_HOLD
    ev = self._fields(obj, t, v_ego, a_ego, lead, model_prob, model_d, model_v)
    ev.update(state="end", reason=reason, dur=_r(t - ep.start_t), d0=_r(ep.d0), v0=_r(ep.v0),
              decel0=_r(ep.decel0), ids=list(obj.ids[-8:]), exitTol=_r(self._exit_limit(obj)))
    if reason == "acquired":
      ev["leadSrc"] = "radar" if lead.radar else "vision"
    obj.exit_tol = None
    self.ep = None
    return ev

  # ------------------------------------------------------------------------------------------------- reporting

  @staticmethod
  def _late(obj):
    return obj.first_d < LATE_D and obj.first_ttc < LATE_TTC

  def _revealed(self, obj, t, lead):
    """an in-path leadOne was in front of the object within REVEAL_WINDOW and no longer is (a cut-out, or a lead that
    turned off): the object may have been hidden until then"""
    if lead.status and not lead.radar and lead.d_true < obj.d - max(LEAD_GATE_VISION_FRAC * obj.d, LEAD_GATE_VISION_MIN):
      return False  # still behind a (vision) lead that does not hide it from the detector
    gate = LEAD_GATE_BASE + LEAD_GATE_PER_M * obj.d
    t0 = t - REVEAL_WINDOW
    for t_l, s_l in reversed(self.lead_hist):
      if t_l < t0:
        break
      if s_l < obj.s - gate:
        return True
    return False

  def _label(self, obj, t, lead):
    """'reveal': an in-path leadOne was in front of it (a cut-out); 'drivable': a moving lead beyond it in the path;
    'late': first seen close (typical of drivable road features); else 'normal'"""
    if self._revealed(obj, t, lead):
      return "reveal"
    if t - obj.over_t <= REVEAL_WINDOW:
      return "drivable"
    return "late" if self._late(obj) else "normal"

  def _confidence(self, obj, t, model_prob, model_d, model_v, label):
    score = 0
    if t - obj.first_t >= 1.5:
      score += 1
    w0 = max(obj.first_t, t - WINDOW) - 1e-6
    ratio = len(_since(obj.hist, w0)) / max(len(_since(self.cycles, w0)), 1)
    if ratio >= 0.9:
      score += 1
    if abs(obj.off) <= 0.5 * obj.tol:
      score += 1
    if label == "reveal" or not self._late(obj):
      score += 1  # seen in the path from far away, or revealed by a lead leaving it
    if (model_prob >= MODEL_PROB_SEEN and abs(model_v) <= MODEL_V_SLOW
        and abs(model_d - obj.d) <= max(LEAD_GATE_VISION_FRAC * obj.d, LEAD_GATE_VISION_MIN)):
      score += 2  # the model sees a slow lead there too (NaN model_d / model_v compare False)
    if t - obj.over_t <= REVEAL_WINDOW:
      score = max(score - 2, 0)  # a moving lead drove over the spot
    conf = "high" if score >= 5 else ("med" if score >= 3 else "low")
    return conf, score, ratio

  def _fields(self, obj, t, v_ego, a_ego, lead, model_prob, model_d, model_v):
    ep = self.ep if self.ep is not None and self.ep.obj is obj else None
    label = ep.label if ep is not None else self._label(obj, t, lead)
    conf, score, ratio = self._confidence(obj, t, model_prob, model_d, model_v, label)
    closing = v_ego - obj.v
    path = self._path
    ev = {
      "ep": ep.ep if ep is not None else self.episodes + 1,
      "t": _r(t, 3), "dRel": _r(obj.d), "yRel": _r(obj.y), "vLead": _r(obj.v), "off": _r(obj.off), "tol": _r(obj.tol),
      "age": _r(t - obj.first_t), "stale": _r(t - obj.last_t), "hit": _r(ratio),
      "trackId": int(obj.last_tid), "nIds": len(obj.ids), "nPts": obj.n_pts, "measured": obj.measured, "conf": conf, "score": score,
      "label": label, "firstD": _r(obj.first_d, 1), "firstTtc": _r(obj.first_ttc, 1),
      "vEgo": _r(v_ego), "aEgo": _r(a_ego), "decel": _r(stop_decel(v_ego, obj.d)),
      "ttc": _r(min(obj.d / closing, 99.0) if closing > 0.1 else 99.0),
      "leadStatus": bool(lead.status), "leadD": _r(lead.d_rel), "leadV": _r(lead.v_lead), "leadRadar": bool(lead.radar),
      "leadId": int(lead.track_id), "leadProb": _r(lead.model_prob, 3), "leadOff": _r(self.lead_off),
      "modelProb": _r(model_prob, 3), "modelD": _r(model_d), "modelV": _r(model_v), "odo": _r(self.odo, 1),
      "pathEnd": _r(path.x_end, 1) if path is not None else None, "pathMode": path.mode if path is not None else None,
    }
    if ep is not None and ep.silent:
      ev["_silent"] = True
    return ev


# ----------------------------------------------------------------------------------------------------- radard adapter

class RadardShadowHook:
  """radard's adapter: reads radard's tracks and messages (never writes to them) and sends the events to cloudlog"""

  def __init__(self, event_fn=None):
    if event_fn is None:
      from openpilot.common.swaglog import cloudlog
      event_fn = cloudlog.event
    self.event_fn = event_fn
    self.detector = StationaryLeadShadow()
    self._model_mono = None
    self._model = (None, None, 0.0, math.nan, math.nan, None)

  @classmethod
  def create(cls):
    if os.environ.get(ENV_DISABLE, "1").strip() == "0":
      return None
    return cls()

  def update(self, t, sm, tracks, radar_state):
    """t: radard's current_time; tracks: radard's {trackId: Track}; radar_state: a READER of the radarState radard
    published this cycle (reading a struct field of the builder would create it when it is unset)"""
    mono = sm.logMonoTime["modelV2"]
    if mono != self._model_mono:
      self._model_mono = mono
      self._model = read_model(sm["modelV2"])
    path_x, path_y, prob, model_d, model_v, lanes = self._model

    points = [Point(tid, tr.dRel, tr.yRel, tr.vRel, tr.vLead, bool(tr.measured)) for tid, tr in tracks.items()]
    lo = radar_state.leadOne
    point_d = None
    if lo.radar:
      tr = tracks.get(lo.radarTrackId)
      point_d = {lo.radarTrackId: tr.dRel} if tr is not None else None
    lead = make_lead(lo.status, lo.dRel, lo.vLead, lo.radar, lo.radarTrackId, lo.modelProb,
                     sm["frogpilotPlan"].increasedStoppedDistance, point_d, lo.yRel)
    cs = sm["carState"]
    for ev in self.detector.step(t, cs.vEgo, cs.aEgo, points, path_x, path_y, prob, model_d, lead, model_v, lanes):
      if not ev.pop("_silent", False):
        self.event_fn(EVENT_NAME, **ev)


def read_model(md):
  """(path x, path y, lead prob, lead d, lead v, lanes) from a modelV2 reader; the lane lines are read only when the
  plan ends short of D_MAX (a stopping or slow plan) and both are probable, the only case they are used in"""
  prob, model_d, model_v = 0.0, math.nan, math.nan
  leads = md.leadsV3
  if len(leads):
    lead_md = leads[0]
    prob = lead_md.prob
    lx, lv = lead_md.x, lead_md.v
    if len(lx):
      model_d = lx[0] - RADAR_TO_CAMERA
    if len(lv):
      model_v = lv[0]
  pos = md.position
  path_x = list(pos.x)
  lanes = None
  if path_x and not max(path_x) >= D_MAX + RADAR_TO_CAMERA:
    probs = md.laneLineProbs
    if len(probs) > 2:
      pl, pr = probs[1], probs[2]
      lines = md.laneLines
      if pl >= LANE_PROB_MIN and pr >= LANE_PROB_MIN and len(lines) > 2:
        left, right = lines[1], lines[2]
        lanes = (list(left.x), list(left.y), list(right.y), pl, pr)
  return path_x, list(pos.y), prob, model_d, model_v, lanes
