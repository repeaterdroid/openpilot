"""
Smooth longitudinal control and human-like stops for Hyundai/Kia/Genesis CAN-FD openpilot longitudinal (FrogPilot's
"Acceleration and Braking" toggle).

The jerk-limited tuning in this file is ported from sunnypilot's opendbc
(opendbc/sunnypilot/car/hyundai/longitudinal/controller.py, helpers.py and config.py):

  Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.
  This file is part of sunnypilot and is licensed under the MIT License.
  See the LICENSE.md file in the root directory for more details.

  Those file headers name the MIT License, while sunnypilot opendbc's LICENSE.md is a "Custom MIT License"
  (Copyright (c) 2024, Haibin Wen, SUNNYPILOT LLC). It asks that its acknowledgments be kept:
  "This software is licensed under a custom license requiring permission for use."
  "This project uses software from Haibin Wen and SUNNYPILOT LLC and is licensed under a custom license requiring
  permission for use."

Ported from sunnypilot (adapted to openpilot 0.9.7: cereal structs, DT_CTRL):
  - the jerk-limited integrator on the commanded acceleration, updated at 20 Hz (every 5 control frames), with
    ISO 15622 speed-based jerk limits and the predictive lookahead jerk (radar available) or the dynamic, speed-based
    jerk limits (no radar; then the command itself is not integrated, as in sunnypilot)
  - dynamic JerkUpperLimit/JerkLowerLimit sent to the car
  - StopReq only once the stopping state lasted more than 1 s (at once when coming from off), and the hold at 0 m/s^2
    with StopReq once the car stands still

FrogPilot additions:
  - Planner tracking band, so braking never responds later than today and is never held on longer than the planner
    wants. Today's command is the planner's accel as is (aReqValue is only limited to 0.1 m/s^2 against the previous
    raw request, so a step is through in two messages) with JerkLowerLimit 5 / JerkUpperLimit 3 m/s^3. With the tuning:
      - braking demands of BRAKE_PASS_ACCEL or more, and sudden ones (FIRM_BRAKE_STEP below the car's request), are
        passed through as today, with JerkLowerLimit at least 5 m/s^3 until the car's own jerk-limited request (modelled
        from the jerk limits sent) has caught up
      - when the planner releases braking, the command never brakes more than RELEASE_GAP harder than the planner
        (JerkUpperLimit at least 3 m/s^3 until the car has caught up)
      - between 0 and BRAKE_PASS_ACCEL the band widens to BRAKE_BAND on both sides, and positive accelerations are
        smoothed exactly as sunnypilot does; the band is (nearly) symmetric so noise in the planner's output does not
        turn into a braking bias
  - Human-like stop (StopEasing): in the stopping state, instead of longcontrol's ramp to stopAccel, hold the braking
    level the planner had when the stop began (raised only as far as needed to stop about where today's ramp would)
    and release it towards EASE_END_DECEL in the last moments, like a driver easing off the pedal. Any shortfall of
    the measured deceleration (downhill, creep, the car delivering less) is added back, and the request never goes to
    0 m/s^2 before the car has stood still for STANDSTILL_TIME. With a small vEgoStopping the stopping state begins too
    late for that, so the eased stop is anticipated in the pid state; with a large one it begins early, and the stop is
    then not forced to end where the ramp would (at most EASE_EXTRA_MAX further)
  - Standstill: a stopping <-> starting flip of longcontrol shorter than START_CONFIRM_TIME (the planner's shouldStop
    flickering on radar noise at standstill) does not release StopReq, the hold or the eased stop; once a start is
    confirmed, a flip back while the planner is heading on does not stop the car again (START_SETTLED_SPEED)
  - Braking the car does not deliver (BrakeCompensation): the braking sent is scaled by a gain learnt from aEgo (without
    the road's grade, from CC.orientationNED) in steady braking, at most BRAKE_EXTRA_MAX more than the command; while
    braking is passed through as today, what is added reaches the car as fast as the command (JerkLowerLimit)
  - Where the planner is heading (stop_intent): controlsd puts the speed the plan ends at, or a close lead's if higher,
    in CC.actuators.speed with this toggle on only (nothing else reads it). The anticipated stop and the start debounce
    use it, so neither acts behind a lead that keeps crawling or pulls away
"""
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from cereal import car
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.car.hyundai.values import CAR, CarControllerParams

LongCtrlState = car.CarControl.Actuators.LongControlState

# *** sunnypilot ***
MIN_JERK = 0.5
UPDATE_FRAMES = 5  # the tuning updates at 20 Hz; SCC_CONTROL still goes out at 50 Hz with the latest values
DT_UPDATE = DT_CTRL * UPDATE_FRAMES
STOP_REQ_COUNT = 1 / DT_UPDATE  # StopReq once the stopping state lasted more than this many updates (1 s)

# *** today's FrogPilot/openpilot SCC_CONTROL jerk fields ***
JERK_LOWER_TODAY = 5.0  # m/s^3, while enabled
JERK_UPPER_TODAY = 3.0

# *** planner tracking band (FrogPilot) ***
FIRM_BRAKE_STEP = 0.5  # m/s^2: a braking demand this far below the car's request is sudden: passed through, as today
FIRM_BRAKE_DONE = 0.05  # m/s^2: the car's request has caught up with the command when this close to it
BRAKE_PASS_ACCEL = -0.5  # m/s^2: at or below this, building braking is passed through with no lag, as today
BRAKE_BAND = 0.3  # m/s^2: half-width of the band around the planner's accel at 0 m/s^2, shrinking towards ...
RELEASE_GAP = 0.1  # m/s^2: ... this much extra braking at most (and no braking lag) at BRAKE_PASS_ACCEL and below
RELEASE_ISO_BELOW = -0.25  # m/s^2: releasing braking from below this is not slowed down by the lookahead (see calculate_jerk)
MSG_DT = DT_CTRL * 2  # SCC_CONTROL period

# *** human-like stop ***
# The stop is shaped against a crude model of the car: the actual acceleration follows the request after ~0.2 s of dead
# time and a ~0.3 s first-order lag. EASE_LOOKAHEAD is that total lag: decisions use the speed predicted that far ahead.
# These are fixed (no Params on this branch): logs of a real drive (aEgo against aReqValue) should confirm them.
EASE_MAX_ENTRY_DECEL = 2.5  # m/s^2: planner braking harder than this when the stop began is emergency-like: no easing
EASE_END_DECEL = 0.3  # m/s^2: the gentle braking the car comes to rest with
EASE_RELEASE_JERK = 2.5  # m/s^3: how fast the braking is released before standstill
EASE_JERK_UPPER = JERK_UPPER_TODAY  # m/s^3: integrator/JerkUpperLimit while easing, so the release is not held back
EASE_JERK_LOWER = 2.5  # m/s^3: at least this when the hold has to be raised (gentler than today's 5 m/s^3)
EASE_DEAD_TIME = 0.2  # s
EASE_LAG = 0.3  # s
EASE_LOOKAHEAD = EASE_DEAD_TIME + EASE_LAG  # s
EASE_OBSERVER_TAU = 0.2  # s: how fast the modelled acceleration is pulled to the measured aEgo
EASE_DEAD_FRAMES = round(EASE_DEAD_TIME / DT_CTRL)
EASE_TARGET_MARGIN = -0.05  # m: relative to where today's ramp would stop (closed loop the eased stop runs ~0.1 m longer than planned)
EASE_MIN_DECEL = 0.05  # m/s^2
# braking the car does not deliver (aEgo above what the requests should give: downhill, creep, regen fading) is learnt
# while moving and added to the request, so the car always comes to a stop
EASE_SHORTFALL_TAU = 0.5  # s
EASE_SHORTFALL_MAX = 1.0  # m/s^2
EASE_MOVING_SPEED = 0.02  # m/s
# the hold at 0 m/s^2 (sunnypilot) only once the car has stood still this long; StopReq is then set at the latest
STANDSTILL_SPEED = 0.01  # m/s
STANDSTILL_TIME = 0.3  # s
STANDSTILL_FRAMES = round(STANDSTILL_TIME / DT_CTRL)
# leaving the stopping state only counts once longcontrol stayed out of it this long. On CAN-FD openpilot longitudinal
# nothing latches the stopping state (cruiseState.standstill is always False), so it follows the planner's shouldStop
# frame by frame; at standstill the plan's speeds hover around vEgoStopping (radar speed noise on the stopped lead),
# which flips it stopping <-> starting at the planner's 20 Hz. Those flips last 1-3 planner cycles (5-15 frames); a
# genuine start is delayed by this (plus up to one 20 Hz update for StopReq)
START_CONFIRM_TIME = 0.16  # s
START_CONFIRM_FRAMES = round(START_CONFIRM_TIME / DT_CTRL)
# and once a start is confirmed, the planner flickers the other way while the car sets off slowly (its plan hovers
# around vEgoStopping): until the car is faster than START_SETTLED_SPEED, a return to the stopping state while the plan
# or a close lead is moving on (CC.actuators.speed above START_INTENT) only counts once it lasted START_CONFIRM_FRAMES
START_SETTLED_SPEED = 1.0  # m/s
START_INTENT = 0.4  # m/s
# the eased stop, anticipated in longcontrol's pid state. The stopping state begins once the planner's plan is below
# vEgoStopping 0.55 s and 1.55 s ahead: with a small vEgoStopping (0.05-0.25 m/s) that is too late to ease the stop
# (0.2-0.5 m/s, under a second before standstill), and until then the planner tapers its braking off with the speed: a
# long creep to the stop (2.5-4 s from 1 m/s). So the eased stop starts in the pid state already once the planner's
# braking clearly ends in a stop soon: it holds that braking (never less than the planner asks for) and releases it as
# in the stopping state, which then takes over without a restart.
ANTICIPATE_SPEED = 0.8  # m/s: the speed predicted EASE_LOOKAHEAD ahead is at most this, ...
ANTICIPATE_MIN_DECEL = 0.3  # m/s^2: ... the planner brakes at least this much (a stop from a creep is gentle as it is), ...
ANTICIPATE_TIME = 1.4  # s: ... enough to stop from the predicted speed within this time, ...
ANTICIPATE_DECEL = 0.15  # m/s^2: ... and the car decelerates at least this much (aEgo, and its speed over ...
ANTICIPATE_WINDOW = 0.3  # s: ... this long)
ANTICIPATE_WINDOW_FRAMES = round(ANTICIPATE_WINDOW / DT_CTRL)
ANTICIPATE_RELEASE = 0.05  # m/s^2: the planner asking for more acceleration than this ends it (it does not stop)
# Behind a lead that brakes down to a crawl (0.3-0.5 m/s) the planner's braking, the speed and aEgo look the same as
# before a stop until the planner lets go, and holding its braking would stop the car where the planner does not. So the
# stop is only anticipated while the planner is heading for standstill: controlsd puts where it is heading in
# CC.actuators.speed (for this tuning only; nothing else reads that field), see stop_intent(). Not set (0: logs from
# before, the sunnypilot tests), nothing is held back by it
INTENT_LEAD_DISTANCE = 20.0  # m: a lead further ahead is not what the car stops behind
ANTICIPATE_INTENT = 0.3  # m/s: anticipated only while the plan's end and a close lead are at most this fast, ...
ANTICIPATE_INTENT_ABORT = 0.4  # m/s: ... and dropped once either is faster than this (a lead pulling away, a phantom gone)
# the other way round, a stopping state that begins early (a large vEgoStopping: at 1.5 m/s with 1.0) is not held to
# stop where longcontrol's ramp to stopAccel would (which would take a hold of 1-1.1 m/s^2 with the defaults and depends
# on stopAccel/stoppingDecelRate) but where holding the planner's braking would, this much further at most
EASE_EXTRA_MAX = 0.4  # m


# *** braking the car does not deliver (FrogPilot) ***
# Hyundai CAN-FD openpilot longitudinal is pure feed-forward (no PID on aEgo) and the car delivers only ~85-90% of the
# braking it is asked for (route analysis: 0.88 overall, 0.78 in hard braking above 20 m/s). The planner then believes it
# is slower than it is and stops end metres short of the gap it plans. See BrakeCompensation.
BRAKE_GAIN_MAX = 1.3  # at most this much more braking than the command ...
BRAKE_EXTRA_MAX = 0.5  # m/s^2: ... and at most this much more
BRAKE_FADE = (0.1, 0.5)  # m/s^2 of braking: no correction below the first, all of it from the second
# At a crawl, braking harder than a stop needs is the planner reacting to something sudden right in front (route
# 00000138: radar's low speed override on traffic crossing ahead, -3.05 at 1.1 m/s, sent as -3.5), and the command alone
# stops the car within a few tens of cm: nothing is added there. Fully below the first speed and from the second braking,
# none of it above the second speed or below the first braking (stopping's own StopAccel of -2.0 included)
BRAKE_CRAWL_SPEED = (1.5, 3.0)  # m/s
BRAKE_CRAWL_HARD = (2.0, 2.5)  # m/s^2 of braking
BRAKE_LEARN_ACCEL = -0.5  # m/s^2: steady braking: the modelled acceleration at most this ...
BRAKE_LEARN_JERK = 1.0  # m/s^3: ... changing at most this fast ...
BRAKE_STEADY_TIME = 0.2  # s: ... for this long, in longcontrol's pid state (not in the eased stop or the hold)
BRAKE_LEARN_SPEED = 3.0  # m/s: the delivered fraction is learnt above this speed, ...
BRAKE_TRIM_SPEED = 1.0  # m/s: ... the trim above this one
BRAKE_RLS_PRIOR = 0.25  # (m/s^2)^2 s: weight of the prior (all of it delivered), as this much steady braking at 1 m/s^2
BRAKE_RLS_FORGET = 20.0  # s of steady braking
BRAKE_TRIM_KI = 0.8  # 1/s, on the error relative to the braking wanted
BRAKE_TRIM_LEAK_TAU = 1.0  # s: the trim leaks away like this while not braking
BRAKE_KF_TAU = 0.1  # s: aEgo lags the car's acceleration by about this (CarState's speed Kalman filter)
# the road's grade is the car's acceleration from gravity, not braking it does not deliver: the delivered fraction is
# learnt from aEgo without it (pitch from CC.orientationNED, uphill positive), so a long downhill braking does not leave a
# high gain behind for the next braking on the flat. Without the pitch (locationd not running) it is learnt as before
GRAVITY = 9.81  # m/s^2
GRADE_PITCH_MAX = 0.2  # rad: steeper is taken as a bad pitch
GRADE_TAU = 0.5  # s: the pitch is smoothed this much


def stop_intent(long_plan, lead) -> float:
  """controlsd, for this tuning only (CC.actuators.speed): where the planner is heading. The speed its plan ends at
  (longitudinalPlan.speeds, 2.5 s ahead), or a close lead's speed if higher (the plan can dip to standstill behind a lead
  that brakes hard and then keeps crawling)."""
  intent = float(long_plan.speeds[-1]) if len(long_plan.speeds) else 0.0
  if lead.status and lead.dRel < INTENT_LEAD_DISTANCE:
    intent = max(intent, float(lead.vLeadK))
  return max(intent, 0.0) if math.isfinite(intent) else 0.0


def _toggle_float(frogpilot_toggles, name: str, default: float) -> float:
  value = getattr(frogpilot_toggles, name, None)
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    return float(default)
  return float(value)


def rate_limit(new_value: float, last_value: float, dw_step: float, up_step: float) -> float:
  return float(np.clip(new_value, last_value + dw_step, last_value + up_step))


def jerk_limited_integrator(desired_accel: float, last_accel: float, jerk_upper: float, jerk_lower: float,
                            dt: float = DT_UPDATE) -> float:
  # sunnypilot: helpers.jerk_limited_integrator (dt = DT_CTRL * 5)
  if desired_accel >= last_accel:
    val = jerk_upper * dt
  else:
    val = jerk_lower * dt
  return rate_limit(desired_accel, last_accel, -val, val)


class LongitudinalTuningType:
  OFF = 0
  DYNAMIC = 1
  PREDICTIVE = 2


@dataclass
class CarTuningConfig:
  lookahead_jerk_bp: list[float] = field(default_factory=lambda: [2., 5., 20.])
  lookahead_jerk_upper_v: list[float] = field(default_factory=lambda: [0.3, 0.45, 0.6])
  lookahead_jerk_lower_v: list[float] = field(default_factory=lambda: [0.3, 0.45, 0.6])
  longitudinal_actuator_delay: float = 0.50
  jerk_limits: float = 4.0


TUNING_CONFIGS = {
  "CANFD": CarTuningConfig(),
  "EV": CarTuningConfig(),
  "HYBRID": CarTuningConfig(),
  "DEFAULT": CarTuningConfig(),
}

# sunnypilot's per-car overrides, kept for parity with its unit tests. Neither car is a CAN-FD car, and the tuning is
# only built for CANFD_CAR (carcontroller.py), so in this fork they never apply.
CAR_SPECIFIC_CONFIGS = {
  CAR.KIA_NIRO_EV: CarTuningConfig(
    jerk_limits=3.3,
  ),
  CAR.KIA_NIRO_PHEV_2022: CarTuningConfig(
    jerk_limits=5.0,
  ),
}


def get_car_config(CP) -> CarTuningConfig:
  car_config = CAR_SPECIFIC_CONFIGS.get(CP.carFingerprint)
  if car_config is None:
    car_config = TUNING_CONFIGS["DEFAULT"]
  return car_config


@dataclass
class LongitudinalState:
  desired_accel: float = 0.0
  actual_accel: float = 0.0
  accel_last: float = 0.0
  jerk_upper: float = JERK_UPPER_TODAY
  jerk_lower: float = JERK_LOWER_TODAY
  stopping: bool = False


def today_stop_distance(v_ego: float, entry_decel: float, decel_rate: float, max_decel: float,
                        lag: float = EASE_LOOKAHEAD) -> float:
  """Distance today's stopping ramp needs from the start of the stop: longcontrol starts from the planner's braking
  entry_decel and adds decel_rate (stoppingDecelRate) until max_decel (-stopAccel); the car follows lag seconds later."""
  c0 = max(entry_decel, 0.0)
  max_decel = max(max_decel, c0, EASE_MIN_DECEL)
  r = max(decel_rate, 1e-2)
  if c0 > 1e-3 and v_ego <= c0 * lag:
    return v_ego ** 2 / (2 * c0)
  s = v_ego * lag - 0.5 * c0 * lag ** 2
  v = v_ego - c0 * lag
  t_cap = (max_decel - c0) / r
  t_stop = (-c0 + math.sqrt(c0 ** 2 + 2 * r * v)) / r  # v - c0 t - r t^2 / 2 = 0
  if t_stop <= t_cap:
    return s + v * t_stop - c0 * t_stop ** 2 / 2 - r * t_stop ** 3 / 6
  s += v * t_cap - c0 * t_cap ** 2 / 2 - r * t_cap ** 3 / 6
  v -= c0 * t_cap + r * t_cap ** 2 / 2
  return s + v ** 2 / (2 * max_decel)


def release_decel(v: float) -> float:
  # braking that, released at EASE_RELEASE_JERK, reaches EASE_END_DECEL exactly at standstill from speed v:
  # the speed lost while easing from d to a at jerk j is (d^2 - a^2) / 2j
  return math.sqrt(EASE_END_DECEL ** 2 + 2 * EASE_RELEASE_JERK * max(v, 0.0))


def _release(decel: float) -> tuple[float, float]:
  """Speed and distance used by the release from decel down to EASE_END_DECEL."""
  end = min(EASE_END_DECEL, decel)
  t = (decel - end) / EASE_RELEASE_JERK
  return (decel + end) / 2 * t, t ** 2 * (decel + 2 * end) / 6


def eased_stop_distance(v: float, hold_decel: float) -> float:
  """Distance to standstill from speed v when holding hold_decel, then releasing it (no lag)."""
  v_release, s_release = _release(hold_decel)
  if v <= v_release:
    return _release(release_decel(v))[1]
  return (v ** 2 - v_release ** 2) / (2 * hold_decel) + s_release


class StopEasing:
  """Human-like stop: hold the planner's braking, then ease off to EASE_END_DECEL right before standstill.

  The braking requested is min(hold, release_decel(v_pred)) plus the shortfall. release_decel(v) is the braking that,
  released at EASE_RELEASE_JERK, is down to EASE_END_DECEL when the car comes to rest, so the release starts by itself
  once the speed predicted EASE_LOOKAHEAD ahead is low enough. The prediction anticipates the actuator lag: the car's
  acceleration is modelled (requests -> EASE_DEAD_TIME dead time -> EASE_LAG first-order lag, pulled towards the
  measured aEgo) and the requests already in flight are played forward, like v + aEgo * t but also knowing what the
  car was just asked for.
  The hold starts at the planner's braking level and is only raised (never lowered) as far as needed to stop within
  EASE_TARGET_MARGIN of the point today's ramp to stopAccel would stop the car (closed loop on the distance travelled
  since the stop began). When the stop begins early (predicted speed above ANTICIPATE_SPEED), the point holding the
  planner's braking would reach, up to EASE_EXTRA_MAX beyond. Started in longcontrol's pid state (anticipate()), the
  point holding the planner's braking would reach.
  The shortfall is how much less the car decelerates than the requests alone should make it (a downhill grade, EV creep,
  regen fading near standstill): learnt from aEgo while the car moves and added to the request, so the car still comes
  to a stop instead of crawling at the eased level.
  """

  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.active = False
    self.anticipated = False  # started in longcontrol's pid state, not handed over to the stopping state yet
    self.entry_decel = 0.0
    self.hold_decel = 0.0
    self.max_decel = 0.0
    self.target_distance = 0.0
    self.travelled = 0.0
    self.a_model = 0.0
    self.a_open_loop = 0.0  # the car's acceleration from the requests alone (no aEgo)
    self.shortfall = 0.0
    self.requests: deque[float] = deque(maxlen=EASE_DEAD_FRAMES)
    self.eased_decel = 0.0  # the hold/release profile
    self.decel = 0.0  # what is requested: the profile plus the shortfall

  def start(self, v_ego: float, a_ego: float, entry_decel: float, stop_accel: float, stopping_decel_rate: float,
            request: float) -> bool:
    self.reset()
    if entry_decel > EASE_MAX_ENTRY_DECEL:
      return False
    self.active = True
    self.entry_decel = max(entry_decel, EASE_MIN_DECEL)
    self.hold_decel = self.entry_decel
    self.max_decel = max(self.entry_decel, -stop_accel)
    self.target_distance = today_stop_distance(v_ego, entry_decel, stopping_decel_rate, self.max_decel) + EASE_TARGET_MARGIN
    self.a_model = self.a_open_loop = a_ego
    self.requests.extend([request] * EASE_DEAD_FRAMES)
    self.eased_decel = self.decel = self.entry_decel
    # (from the planner's braking, not aEgo: a noisy aEgo must not decide this)
    v_lag = v_ego - self.entry_decel * EASE_LOOKAHEAD
    if v_lag > ANTICIPATE_SPEED:
      held = (v_ego + v_lag) / 2 * EASE_LOOKAHEAD + eased_stop_distance(v_lag, self.entry_decel)
      self.target_distance = min(max(self.target_distance, held), self.target_distance + EASE_EXTRA_MAX)
    return True

  def anticipate(self, v_ego: float, a_ego: float, entry_decel: float, stop_accel: float, model: 'StopEasing') -> bool:
    """Start in longcontrol's pid state: hold the planner's braking entry_decel, then release. The stop is planned
    where holding it would stop the car (the planner tapering its braking off would stop it later); model: the model
    kept running before the stop (observe()), with the requests in flight."""
    self.reset()
    if entry_decel > EASE_MAX_ENTRY_DECEL or not model.requests:
      return False
    self.active = self.anticipated = True
    self.entry_decel = self.hold_decel = max(entry_decel, EASE_MIN_DECEL)
    self.max_decel = max(self.entry_decel, -stop_accel)
    self.a_model = model.a_model
    self.a_open_loop = a_ego
    self.requests.extend(model.requests)
    v_pred, s_pred = self.predict(v_ego)
    self.target_distance = s_pred + eased_stop_distance(v_pred, self.entry_decel)
    self.eased_decel = self.decel = self.entry_decel
    return True

  def observe(self, v_ego: float, a_ego: float, request: float) -> None:
    """Every control frame, as the model only (not active): what predict() needs."""
    if not self.requests:
      self.a_model = self.a_open_loop = a_ego
      self.requests.extend([request] * EASE_DEAD_FRAMES)
    else:
      self.step(v_ego, a_ego, request)

  def step(self, v_ego: float, a_ego: float, request: float) -> None:
    """Every control frame: distance travelled, the modelled acceleration and the request going out this frame."""
    self.travelled += max(v_ego, 0.0) * DT_CTRL
    arriving = self.requests[0]
    self.a_model += (arriving - self.a_model) * DT_CTRL / EASE_LAG + (a_ego - self.a_model) * DT_CTRL / EASE_OBSERVER_TAU
    self.a_open_loop += (arriving - self.a_open_loop) * DT_CTRL / EASE_LAG
    if v_ego > EASE_MOVING_SPEED:
      self.shortfall += (a_ego - self.a_open_loop - self.shortfall) * DT_CTRL / EASE_SHORTFALL_TAU
    self.requests.append(request)

  def predict(self, v_ego: float) -> tuple[float, float]:
    """Speed and distance travelled EASE_LOOKAHEAD ahead, if the latest request is kept."""
    a, v, s = self.a_model, v_ego, self.travelled
    dt = DT_CTRL * 2
    for k in range(round(EASE_LOOKAHEAD / dt)):
      idx = 2 * k
      request = self.requests[idx] if idx < len(self.requests) else self.requests[-1]
      a += (request - a) * dt / EASE_LAG
      v_next = v + a * dt
      if v_next <= 0.0:
        s += v ** 2 / (-2 * a) if a < -1e-3 else v * dt
        return 0.0, s
      s += (v + v_next) / 2 * dt
      v = v_next
    return v, s

  def _needed_hold(self, v: float, remaining: float, lo: float, hi: float) -> float | None:
    # lowest hold in [lo, hi] that stops within remaining (eased_stop_distance falls with the hold up to release_decel(v))
    if eased_stop_distance(v, lo) <= remaining:
      return lo
    if eased_stop_distance(v, hi) > remaining:
      return None
    for _ in range(20):
      mid = 0.5 * (lo + hi)
      if eased_stop_distance(v, mid) > remaining:
        lo = mid
      else:
        hi = mid
    return hi

  def update(self, v_ego: float) -> float:
    """At 20 Hz. Returns the braking to request (positive, m/s^2)."""
    v_pred, s_pred = self.predict(v_ego)
    hi = min(self.max_decel, max(self.entry_decel, release_decel(v_pred)))
    needed = self._needed_hold(v_pred, self.target_distance - s_pred, self.entry_decel, hi)
    # no soft stop fits any more: hold the most that still helps; the car stops a little later, but still softly
    self.hold_decel = max(self.hold_decel, hi if needed is None else needed)
    self.eased_decel = min(self.hold_decel, release_decel(v_pred))
    self.decel = min(self.eased_decel + float(np.clip(self.shortfall, 0.0, EASE_SHORTFALL_MAX)), -CarControllerParams.ACCEL_MIN)
    return self.decel


class BrakeCompensation:
  """Braking the car does not deliver: what is sent is the command times gain (BRAKE_GAIN_MAX and BRAKE_EXTRA_MAX at
  most), faded in over BRAKE_FADE so small commands (cruise, grades) are left alone, and faded out for braking harder
  than a stop needs at a crawl (BRAKE_CRAWL_SPEED, BRAKE_CRAWL_HARD). Never less braking than the command and nothing at
  positive accelerations.

  The gain has two parts, both learnt only in steady braking (longcontrol's pid state, the modelled acceleration below
  BRAKE_LEARN_ACCEL and changing slowly for BRAKE_STEADY_TIME; frozen in the eased stop, the hold and at low speed) and
  both dropped on reset (disengage, gas override, brake press, the toggle switched):
  - 1 / the delivered fraction: recursive least squares, with forgetting, of aEgo without the road's grade against the
    acceleration what is sent should give, above BRAKE_LEARN_SPEED. Starts at 1 (all of it delivered, weighted as
    BRAKE_RLS_PRIOR). The car's own shortfall, kept from one braking to the next
  - a trim: the integral of the error between aEgo and the acceleration the command itself should give, relative to
    that braking, above BRAKE_TRIM_SPEED. It closes what the delivered fraction has not learnt yet (the first second of
    braking, a shortfall that changes with speed or braking level, a downhill grade while it lasts); not wound up further
    while the correction is at its limits, and leaking away while not braking above BRAKE_TRIM_SPEED
  The accelerations are modelled like StopEasing's: the car's own jerk-limited request, EASE_DEAD_TIME dead time and an
  EASE_LAG lag, then BRAKE_KF_TAU for aEgo's own lag.
  StopEasing gets the command (not what is sent), so its shortfall term only sees what this correction leaves over.
  """

  def __init__(self):
    self.reset()

  def reset(self, accel: float = 0.0) -> None:
    self.num = self.den = BRAKE_RLS_PRIOR / DT_CTRL  # delivered fraction = num / den
    self.trim = 0.0
    self.saturated = False
    self.steady_frames = 0
    self.car_sent = accel  # the car's own jerk-limited request of what is sent
    self.sent_requests = deque([accel] * EASE_DEAD_FRAMES, maxlen=EASE_DEAD_FRAMES)
    self.want_requests = deque([accel] * EASE_DEAD_FRAMES, maxlen=EASE_DEAD_FRAMES)
    self.a_sent_car = self.a_want_car = accel  # the car's acceleration from what is sent / from the command
    self.a_sent = self.a_want = self.a_want_last = accel  # the same as aEgo sees them

  @property
  def delivered(self) -> float:
    return self.num / self.den

  @property
  def learnt_gain(self) -> float:
    return float(np.clip(1.0 / max(self.delivered, 1e-3), 1.0, BRAKE_GAIN_MAX))

  @property
  def gain(self) -> float:
    return float(np.clip(self.learnt_gain + self.trim, 1.0, BRAKE_GAIN_MAX))

  def correct(self, accel: float, v_ego: float) -> float:
    if accel >= 0.0:
      self.saturated = False
      return accel
    fade = float(np.interp(-accel, BRAKE_FADE, [0.0, 1.0]))
    fade *= 1.0 - float(np.interp(v_ego, BRAKE_CRAWL_SPEED, [1.0, 0.0])) * float(np.interp(-accel, BRAKE_CRAWL_HARD, [0.0, 1.0]))
    corrected = accel * (1.0 + (self.gain - 1.0) * fade)
    limit = max(accel - BRAKE_EXTRA_MAX, CarControllerParams.ACCEL_MIN)
    self.saturated = corrected <= limit or self.gain >= BRAKE_GAIN_MAX
    return max(corrected, limit)

  def step(self, v_ego: float, a_ego: float, sent: float, command: float, jerk_lower: float, jerk_upper: float,
           message: bool, learn: bool, hold: bool, grade_accel: float = 0.0) -> None:
    """Every control frame. sent: what goes out; command: the car's own request of the command (uncorrected);
    message: SCC_CONTROL goes out this frame; learn: longcontrol's pid state, not in the eased stop or the hold;
    hold: the hold at standstill (nothing changes there, nor below BRAKE_TRIM_SPEED); grade_accel: the acceleration the
    road's grade gives the car (left out of the delivered fraction)."""
    if message:
      self.car_sent = rate_limit(sent, self.car_sent, -jerk_lower * MSG_DT, jerk_upper * MSG_DT)
    self.a_sent_car += (self.sent_requests[0] - self.a_sent_car) * DT_CTRL / EASE_LAG
    self.a_want_car += (self.want_requests[0] - self.a_want_car) * DT_CTRL / EASE_LAG
    self.a_sent += (self.a_sent_car - self.a_sent) * DT_CTRL / BRAKE_KF_TAU
    self.a_want += (self.a_want_car - self.a_want) * DT_CTRL / BRAKE_KF_TAU
    self.sent_requests.append(self.car_sent)
    self.want_requests.append(command)
    jerk = (self.a_want - self.a_want_last) / DT_CTRL
    self.a_want_last = self.a_want

    steady = learn and self.a_want < BRAKE_LEARN_ACCEL and abs(jerk) < BRAKE_LEARN_JERK
    self.steady_frames = self.steady_frames + 1 if steady else 0
    steady = self.steady_frames * DT_CTRL >= BRAKE_STEADY_TIME
    if steady and v_ego > BRAKE_LEARN_SPEED:
      forget = 1.0 - DT_CTRL / BRAKE_RLS_FORGET
      self.num = forget * self.num + self.a_sent * (a_ego - grade_accel)
      self.den = forget * self.den + self.a_sent ** 2
    k_learnt = self.learnt_gain
    if steady and v_ego > BRAKE_TRIM_SPEED:
      error = (a_ego - self.a_want) / max(-self.a_want, -BRAKE_LEARN_ACCEL)  # > 0: the car brakes less than it should
      if error < 0.0 or not self.saturated:
        self.trim += BRAKE_TRIM_KI * error * DT_CTRL
    elif command > -BRAKE_FADE[0] and not hold and v_ego > BRAKE_TRIM_SPEED:
      self.trim *= 1.0 - DT_CTRL / BRAKE_TRIM_LEAK_TAU  # not braking (cruise, acceleration)
    self.trim = float(np.clip(self.trim, 1.0 - k_learnt - 0.1, BRAKE_GAIN_MAX - k_learnt))


class LongitudinalTuning:
  """sunnypilot's longitudinal tuning, plus FrogPilot's planner tracking band and human-like stops. Call update() every
  control frame (100 Hz) while active; SCC_CONTROL carries .state (actual_accel, jerk limits, stopping=StopReq)."""

  def __init__(self, CP):
    self.CP = CP
    self.car_config = get_car_config(CP)
    self.tuning_type = LongitudinalTuningType.DYNAMIC if CP.radarUnavailable else LongitudinalTuningType.PREDICTIVE
    self.easing = StopEasing()
    self.watch = StopEasing()  # the model alone, every frame: the speed ahead for the anticipated stop
    self.brakes = BrakeCompensation()
    self.standstill_frames = 0
    self.pitch: float | None = None  # the road's pitch, smoothed (kept through reset(): it is a measurement)
    self.grade_accel = 0.0  # the acceleration the road's grade gives the car
    self.reset()

  @property
  def predictive(self) -> bool:
    return self.tuning_type == LongitudinalTuningType.PREDICTIVE

  @property
  def hold(self) -> bool:
    """StopReq and the car has stood still for STANDSTILL_TIME: sunnypilot's hold at 0 m/s^2."""
    return self.stopping and self.standstill_frames >= STANDSTILL_FRAMES

  def reset(self, accel: float = 0.0, long_control_state=LongCtrlState.off) -> None:
    """Clean state, e.g. on disengage, gas override or when the toggle changes. accel: where the command starts from;
    long_control_state: the state longcontrol is in (when the toggle is switched on while engaged)."""
    accel = float(np.clip(accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
    self.long_control_state_last = long_control_state
    self.lcs_frame_last = long_control_state
    self.stopping_count = 0
    self.stopping = False
    self.start_frames = 0  # frames longcontrol has been out of the stopping state while it still counts as stopping
    self.stopping_accel_cmd = accel  # longcontrol's last command in the stopping state
    self.setting_off = False  # a start from the stopping state was confirmed and the car is not faster than START_SETTLED_SPEED yet
    self.stop_frames = 0  # frames longcontrol has been in the stopping state while it still counts as setting off
    self.started_accel_cmd = accel  # longcontrol's last command out of the stopping state

    self.accel_cmd = accel
    self.intent = 0.0  # where the planner is heading (CC.actuators.speed, see stop_intent)
    self.desired_accel = accel
    self.actual_accel = accel
    self.accel_last = accel
    self.car_accel = accel  # the car's own jerk-limited request, as modelled from the jerk limits sent
    self.jerk_upper = JERK_UPPER_TODAY
    self.jerk_lower = JERK_LOWER_TODAY
    self.firm_braking = False
    self.pre_stop_accel = accel
    self.easing.reset()
    self.watch.reset()
    self.speeds: deque[float] = deque(maxlen=ANTICIPATE_WINDOW_FRAMES + 1)  # vEgo, the last ANTICIPATE_WINDOW
    self.brakes.reset(accel)
    self.sent_accel = accel  # what goes out: actual_accel with the braking the car does not deliver added
    self.state = LongitudinalState(desired_accel=accel, actual_accel=accel, accel_last=accel)

  def restart(self, accel: float = 0.0, long_control_state=LongCtrlState.off) -> None:
    """The toggle was switched: like reset(), and the standstill time is measured afresh (it is not while off)."""
    self.reset(accel, long_control_state)
    self.standstill_frames = 0

  def _confirmed_state(self, long_control_state, v_ego: float):
    """longcontrol's state as the tuning acts on it: leaving the stopping state for another active state (starting,
    pid) only counts once it lasted START_CONFIRM_FRAMES. Until then the frame is a stopping frame with longcontrol's
    last stopping command, so neither StopReq (and its timing), the hold at standstill nor the eased stop restart on a
    flip of the planner's shouldStop. The same the other way while the car sets off and the planner is heading on
    (START_SETTLED_SPEED, START_INTENT): a flip back to the stopping state is a frame of the started state with
    longcontrol's last command there, so a slow departure is not stopped again by it."""
    if v_ego > START_SETTLED_SPEED:
      self.setting_off = False
    if long_control_state == LongCtrlState.stopping:
      self.start_frames = 0
      if self.setting_off and self.intent > START_INTENT and self.lcs_frame_last in (LongCtrlState.starting, LongCtrlState.pid):
        self.stop_frames += 1
        if self.stop_frames < START_CONFIRM_FRAMES:
          self.accel_cmd = self.started_accel_cmd
          return self.lcs_frame_last
      self.setting_off = False
      self.stop_frames = 0
      self.stopping_accel_cmd = self.accel_cmd
      return long_control_state
    self.stop_frames = 0
    if self.lcs_frame_last == LongCtrlState.stopping and long_control_state != LongCtrlState.off:
      self.start_frames += 1
      if self.start_frames < START_CONFIRM_FRAMES:
        self.accel_cmd = self.stopping_accel_cmd
        return LongCtrlState.stopping
      self.setting_off = True
    self.start_frames = 0
    self.started_accel_cmd = self.accel_cmd
    return long_control_state

  # *** sunnypilot ***

  def get_stopping_state(self, long_control_state) -> None:
    if long_control_state != LongCtrlState.stopping:
      self.stopping = False
      self.stopping_count = 0
      return

    # When transitioning from off state to stopping
    if self.long_control_state_last == LongCtrlState.off:
      self.stopping = True
      return

    # FrogPilot: at the latest once the car stands still
    if self.standstill_frames >= STANDSTILL_FRAMES:
      self.stopping = True

    # Keep track of time in stopping state (in 20 Hz updates)
    if self.stopping_count > STOP_REQ_COUNT:
      self.stopping = True

    self.stopping_count += 1

  def _calculate_speed_based_jerk_limits(self, velocity: float, long_control_state) -> tuple[float, float]:
    """Jerk limits based on speed according to ISO 15622:2018. Returns (upper, lower) in m/s^3."""
    if long_control_state == LongCtrlState.pid:
      upper_limit = float(np.interp(velocity, [0.0, 5.0, 20.0], [2.0, 3.0, 2.0]))
    else:
      upper_limit = 0.5  # Default for non-PID states

    if self.predictive:
      lower_limit = float(np.interp(velocity, [0.0, 5.0, 20.0], [5.0, 3.5, 3.0]))
    else:
      lower_limit = float(np.interp(velocity, [0.0, 5.0, 20.0], [3.5, 3.5, 3.0]))

    return upper_limit, lower_limit

  def _calculate_lookahead_jerk(self, accel_error: float, velocity: float) -> tuple[float, float]:
    """Jerk needed to reach the target acceleration within a speed dependent lookahead window."""
    future_t_upper = float(np.interp(velocity, self.car_config.lookahead_jerk_bp, self.car_config.lookahead_jerk_upper_v))
    future_t_lower = float(np.interp(velocity, self.car_config.lookahead_jerk_bp, self.car_config.lookahead_jerk_lower_v))

    jerk_limit = self.car_config.jerk_limits
    j_ego_upper = float(np.clip(accel_error / future_t_upper, -jerk_limit, jerk_limit))
    j_ego_lower = float(np.clip(accel_error / future_t_lower, -jerk_limit, jerk_limit))
    return j_ego_upper, j_ego_lower

  def calculate_jerk(self, v_ego: float, long_control_state) -> None:
    # sunnypilot computes the lookahead error against longcontrol's command. Here it is against what is integrated
    # towards (the eased stop; the same thing outside the stopping state), except in the hold at standstill, where
    # sunnypilot's error (towards longcontrol's ramp to stopAccel) gives sunnypilot's JerkLowerLimit
    target = self.accel_cmd if self.hold else self.desired_accel
    accel_error = target - self.accel_last
    upper_speed_factor, lower_speed_factor = self._calculate_speed_based_jerk_limits(v_ego, long_control_state)

    if self.predictive:
      j_ego_upper, j_ego_lower = self._calculate_lookahead_jerk(accel_error, v_ego)
      self.jerk_upper = min(max(j_ego_upper, MIN_JERK), upper_speed_factor)
      self.jerk_lower = min(max(-j_ego_lower, MIN_JERK), lower_speed_factor)
      if long_control_state == LongCtrlState.pid and self.accel_last < RELEASE_ISO_BELOW and accel_error > 0.0:
        # FrogPilot: releasing braking goes at the ISO limit, not slowed down by the lookahead (it would hold the brakes
        # on longer than the planner wants: speed undershoot, then more re-acceleration)
        self.jerk_upper = upper_speed_factor
    else:
      self.jerk_upper = upper_speed_factor
      self.jerk_lower = lower_speed_factor

  def calculate_accel(self) -> None:
    # the jerk-limited integrator (radar available); without radar the command is not integrated, as in sunnypilot
    if self.predictive:
      self.actual_accel = jerk_limited_integrator(self.desired_accel, self.accel_last, self.jerk_upper, self.jerk_lower)
    else:
      self.actual_accel = self.desired_accel
    self.actual_accel = float(np.clip(self.actual_accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
    self.accel_last = self.actual_accel

  # *** FrogPilot ***

  def _track_stop(self, CS, long_control_state, frogpilot_toggles) -> None:
    # every frame: the planner's braking when the stop begins, and the distance travelled since
    # the stopping ramp longcontrol would run (FrogPilot's Advanced Longitudinal Tuning can change it)
    stop_accel = _toggle_float(frogpilot_toggles, "stopAccel", self.CP.stopAccel)
    if long_control_state == LongCtrlState.stopping:
      if self.easing.anticipated:
        self.easing.anticipated = False  # handed over: the stop goes on as it began
      elif self.lcs_frame_last in (LongCtrlState.pid, LongCtrlState.starting):
        stopping_decel_rate = _toggle_float(frogpilot_toggles, "stoppingDecelRate", self.CP.stoppingDecelRate)
        self.easing.start(CS.out.vEgo, CS.out.aEgo, -self.pre_stop_accel, stop_accel, stopping_decel_rate, self.actual_accel)
    elif long_control_state == LongCtrlState.pid and self.easing.anticipated:
      # the planner no longer stops (asks for acceleration, or its plan or the lead no longer heads for standstill), or
      # brakes suddenly: its braking is passed through as usual
      if self.accel_cmd > ANTICIPATE_RELEASE or self.intent > ANTICIPATE_INTENT_ABORT or \
         self.accel_cmd < -self.easing.decel - FIRM_BRAKE_STEP:
        self.easing.reset()
    elif long_control_state == LongCtrlState.pid and self._stop_ahead(CS):
      self.easing.anticipate(CS.out.vEgo, CS.out.aEgo, -self.accel_cmd, stop_accel, self.watch)
    else:
      self.easing.reset()
    if long_control_state != LongCtrlState.stopping:
      self.pre_stop_accel = self.accel_cmd
    self.lcs_frame_last = long_control_state

  def _stop_ahead(self, CS) -> bool:
    """In longcontrol's pid state: the planner's braking clearly has the car stand still soon (ANTICIPATE_*)."""
    decel = -self.accel_cmd
    if self.intent > ANTICIPATE_INTENT:  # the planner is not heading for standstill (a lead crawling on)
      return False
    if decel < ANTICIPATE_MIN_DECEL or CS.out.aEgo > -ANTICIPATE_DECEL or CS.out.vEgo < EASE_MOVING_SPEED or not self.watch.requests:
      return False
    if len(self.speeds) < self.speeds.maxlen or self.speeds[0] - CS.out.vEgo < ANTICIPATE_DECEL * ANTICIPATE_WINDOW:
      return False
    if self.firm_braking:  # a sudden braking demand is passed through first
      return False
    v_pred, _ = self.watch.predict(CS.out.vEgo)
    return v_pred <= ANTICIPATE_SPEED and v_pred <= decel * ANTICIPATE_TIME

  def _desired(self) -> float:
    if self.hold:
      return 0.0  # sunnypilot's hold: StopReq and standing still
    if self.easing.anticipated:
      return min(self.accel_cmd, -self.easing.decel)  # never less braking than the planner asks for
    if self.easing.active:
      return -self.easing.decel
    # sunnypilot asks for 0 as soon as StopReq is set; here not before the car stands still
    return self.accel_cmd

  def _track_planner(self) -> None:
    """Every frame, so a braking demand goes out with the next SCC_CONTROL, as it does today. Keeps the command (and,
    through the jerk limits sent, the car's own request) within a band around the planner's accel:

    - less braking than the planner asks for: none at BRAKE_PASS_ACCEL and below, or for a sudden demand
      (FIRM_BRAKE_STEP below the car's request), up to BRAKE_BAND near 0 m/s^2
    - more braking than the planner asks for: RELEASE_GAP at BRAKE_PASS_ACCEL and below, up to BRAKE_BAND near 0 m/s^2
    - positive accelerations: no limit, sunnypilot's smoothing
    While the car's request is outside the band, JerkLowerLimit/JerkUpperLimit are at least today's 5/3 m/s^3.
    Not while the stop is eased or held: the stopping state has its own profile.
    """
    if self.easing.active or self.hold:
      self.firm_braking = False
      return

    desired = self.desired_accel
    if desired < 0.0 and desired < self.car_accel - FIRM_BRAKE_STEP:
      self.firm_braking = True
    elif self.firm_braking and (desired >= 0.0 or desired >= self.car_accel - FIRM_BRAKE_DONE):
      # the car has caught up with a sudden demand: the integrator goes on from there, so nothing jumps back
      self.firm_braking = False
      self.accel_last = min(self.accel_last, desired)

    brake_lag = 0.0 if self.firm_braking else float(np.interp(desired, [BRAKE_PASS_ACCEL, 0.0], [0.0, BRAKE_BAND]))
    release_gap = float(np.interp(desired, [BRAKE_PASS_ACCEL, 0.0], [RELEASE_GAP, BRAKE_BAND]))
    ceiling = desired + brake_lag if desired < 0.0 else CarControllerParams.ACCEL_MAX
    floor = desired - release_gap if desired < 0.0 else min(desired - release_gap, 0.0)
    # On the braking side the band limits what is sent, not the integrator: a short dip of the planner's accel (noise)
    # passes as it would today but does not linger, so it does not turn into a braking bias. Released braking is not
    # held on by the integrator either (e.g. the hold at standstill when the car sets off)
    if self.accel_last < floor:
      self.accel_last = floor
    self.actual_accel = float(np.clip(np.clip(self.accel_last, floor, ceiling), CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))

    if desired < 0.0 and self.car_accel > ceiling + FIRM_BRAKE_DONE:
      self.jerk_lower = max(self.jerk_lower, JERK_LOWER_TODAY)
    if self.car_accel < floor - FIRM_BRAKE_DONE:
      self.jerk_upper = max(self.jerk_upper, JERK_UPPER_TODAY)

  def _update_grade(self, CC) -> None:
    orientation = getattr(CC, "orientationNED", ())
    if len(orientation) == 3 and math.isfinite(orientation[1]):
      pitch = float(np.clip(orientation[1], -GRADE_PITCH_MAX, GRADE_PITCH_MAX))
      self.pitch = pitch if self.pitch is None else self.pitch + (pitch - self.pitch) * DT_CTRL / GRADE_TAU
    else:
      self.pitch = None
    self.grade_accel = -GRAVITY * math.sin(self.pitch) if self.pitch is not None else 0.0

  def update(self, CC, CS, frame: int, frogpilot_toggles=None) -> LongitudinalState:
    v_ego = CS.out.vEgo
    self.standstill_frames = min(self.standstill_frames + 1, STANDSTILL_FRAMES) if v_ego < STANDSTILL_SPEED else 0
    self._update_grade(CC)
    if not CC.longActive:
      # disengaged or gas override: nothing stale may leak into the re-engage
      self.reset()
      return self.state

    self.speeds.append(v_ego)
    actuators = CC.actuators
    self.accel_cmd = float(np.clip(actuators.accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
    intent = float(getattr(actuators, "speed", 0.0))
    self.intent = intent if math.isfinite(intent) else 0.0
    long_control_state = self._confirmed_state(actuators.longControlState, v_ego)

    self._track_stop(CS, long_control_state, frogpilot_toggles)

    if frame % UPDATE_FRAMES == 0:
      self.get_stopping_state(long_control_state)
      if self.easing.active:
        self.easing.update(v_ego)
      self.desired_accel = self._desired()
      self.calculate_jerk(v_ego, long_control_state)
      if self.easing.active and not self.hold:
        self.jerk_upper = max(self.jerk_upper, EASE_JERK_UPPER)
        self.jerk_lower = max(self.jerk_lower, EASE_JERK_LOWER)
      self.calculate_accel()
      self.long_control_state_last = long_control_state
    else:
      self.desired_accel = self._desired()

    self._track_planner()

    if self.easing.active:
      self.easing.step(v_ego, CS.out.aEgo, self.actual_accel)
    self.watch.observe(v_ego, CS.out.aEgo, self.actual_accel)

    # the braking the car does not deliver is added to what is sent (not in the hold at standstill). The tuning itself
    # (integrator, band, eased stop, the car's request modelled) stays in terms of the command
    self.sent_accel = self.actual_accel if self.hold else self.brakes.correct(self.actual_accel, v_ego)
    if self.sent_accel < self.brakes.car_sent - FIRM_BRAKE_DONE and not (self.easing.active or self.hold) and \
       (self.firm_braking or self.desired_accel <= BRAKE_PASS_ACCEL):
      # braking passed through as today: what is added for the car's shortfall must not reach the car later than the
      # command does (the jerk limits above are for the command alone, MIN_JERK once the car's request of it caught up)
      self.jerk_lower = max(self.jerk_lower, JERK_LOWER_TODAY)
    message = frame % 2 == 0  # SCC_CONTROL goes out this frame
    if message:
      # the request the car follows under the jerk limits it is sent
      self.car_accel = rate_limit(self.actual_accel, self.car_accel, -self.jerk_lower * MSG_DT, self.jerk_upper * MSG_DT)
    learn = long_control_state == LongCtrlState.pid and not self.easing.active and not self.hold
    self.brakes.step(v_ego, CS.out.aEgo, self.sent_accel, self.car_accel, self.jerk_lower, self.jerk_upper, message, learn, self.hold,
                     self.grade_accel)

    self.state = LongitudinalState(
      desired_accel=self.desired_accel,
      actual_accel=self.sent_accel,
      accel_last=self.accel_last,
      jerk_upper=self.jerk_upper,
      jerk_lower=self.jerk_lower,
      stopping=self.stopping,
    )
    return self.state
