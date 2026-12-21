"""
Tests for selfdrive/car/hyundai/longitudinal_tuning.py: the port of sunnypilot's Hyundai longitudinal tuning
(sunnypilot opendbc/sunnypilot/car/hyundai/tests/test_tuning_controller.py, Copyright (c) 2021-, Haibin Wen, sunnypilot,
and a number of other contributors, MIT License per its header) plus FrogPilot's gating, planner tracking band and
human-like stops.

The closed-loop tests drive the real CarController (and the real LongControl, and for TestClosedLoop the real
LongitudinalPlanner) and decode every SCC_CONTROL the car would get. The car is the crude plant the tuning is designed
against: the request after the car's own jerk limits (JerkLowerLimit/JerkUpperLimit as sent, applied every 10 ms), then
0.2 s dead time and a 0.3 s first-order lag; optionally a constant push the car does not cancel (downhill, creep).
"""
import ast
import math
import os
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest

from cereal import car, custom, log
from opendbc.can.packer import CANPacker
from opendbc.can.parser import CANParser
from openpilot.common.basedir import BASEDIR
from openpilot.common.conversions import Conversions as CV
from openpilot.common.numpy_fast import clip
from openpilot.common.params import Params
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.common.simple_kalman import KF1D, get_kalman_gain
from openpilot.frogpilot.common import frogpilot_variables
from openpilot.selfdrive.car import gen_empty_fingerprint
from openpilot.selfdrive.car.car_helpers import interfaces
from openpilot.selfdrive.car.hyundai import longitudinal_tuning as lt
from openpilot.selfdrive.car.hyundai.carcontroller import CarController
from openpilot.selfdrive.car.hyundai.hyundaicanfd import CanBus
from openpilot.selfdrive.car.hyundai.longitudinal_tuning import LongitudinalTuning, LongitudinalTuningType, StopEasing, jerk_limited_integrator
from openpilot.selfdrive.car.hyundai.values import CANFD_CAR, CAR, DBC, CarControllerParams
from openpilot.selfdrive.car.tests.test_car_interfaces import TOGGLES
from openpilot.selfdrive.controls.lib.drive_helpers import V_CRUISE_MAX
from openpilot.selfdrive.controls.lib.longcontrol import LongControl
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import A_CHANGE_COST, CRUISE_MIN_ACCEL, DANGER_ZONE_COST, J_EGO_COST
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import get_jerk_factor, get_T_FOLLOW
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner, get_max_accel
from openpilot.selfdrive.controls.radard import KalmanParams, Track
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.pandad import can_list_to_can_capnp
from panda import ALTERNATIVE_EXPERIENCE, Panda
from panda.tests.libpanda import libpanda_py
from panda.tests.safety.common import CANPackerPanda

LongCtrlState = car.CarControl.Actuators.LongControlState
SCC_CONTROL = 0x1a0
ACCEL_MIN, ACCEL_MAX = CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX


# *** helpers ***

def make_CP(candidate=CAR.HYUNDAI_IONIQ_5, radar=True, long=True):
  CarInterface, _, _ = interfaces[candidate]
  CP = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], long, TOGGLES, docs=False)
  CP.radarUnavailable = not radar
  return CP


def make_toggles(CP, tuning=True, **kwargs):
  values = dict(hyundai_long_tuning=tuning, taco_tune_hacks=False, stopAccel=CP.stopAccel, stoppingDecelRate=CP.stoppingDecelRate,
                vEgoStarting=CP.vEgoStarting, vEgoStopping=CP.vEgoStopping, startAccel=CP.startAccel, human_acceleration=False)
  values.update(kwargs)
  return SimpleNamespace(**values)


def sunnypilot_alone(monkeypatch):
  # sunnypilot's tuning without FrogPilot's planner tracking band
  for name, value in (("FIRM_BRAKE_STEP", 99.0), ("BRAKE_PASS_ACCEL", -99.0), ("BRAKE_BAND", 99.0), ("RELEASE_GAP", 99.0),
                      ("RELEASE_ISO_BELOW", -99.0)):
    monkeypatch.setattr(lt, name, value)


class Plant:
  """The car: the request after its own jerk limits (as sent), 0.2 s dead time, then a 0.3 s first-order lag, plus a
  constant push it does not cancel (downhill grade, creep). At standstill it stays put while StopReq is set or while the
  request (with the push) does not pull it away."""
  def __init__(self, v=0.0, a=0.0, dead=0.2, tau=0.3, push=0.0):
    self.tau, self.push = tau, push
    self.buf = [0.0] * round(dead / DT_CTRL)
    self.jerk_lower, self.jerk_upper, self.stop_req = 5.0, 3.0, 0
    self.stop_decel = None  # deceleration at the moment of standstill
    self.t_stop = None  # and when, since the last hold()
    self.hold(v, a)

  def hold(self, v, a):
    # keep a steady state (used to set up a stop entry)
    self.v, self.a, self.s, self.t = v, a, 0.0, 0.0
    self.a_ctrl = a - self.push  # what the car makes of the requests
    self.buf = [self.a_ctrl] * len(self.buf)
    self.req = self.car_req = self.a_ctrl  # car_req: the request after the car's own jerk limits
    self.stopped = v <= 0.0

  def delivered(self, a_ctrl):
    return a_ctrl

  def step(self, msg):
    self.t += DT_CTRL
    if msg is not None:
      self.req, self.jerk_lower, self.jerk_upper, self.stop_req = msg['aReqValue'], msg['JerkLowerLimit'], msg['JerkUpperLimit'], msg['StopReq']
    self.car_req = clip(self.req, self.car_req - self.jerk_lower * DT_CTRL, self.car_req + self.jerk_upper * DT_CTRL)
    self.buf.append(self.car_req)
    request = self.buf.pop(0)
    self.a_ctrl += (request - self.a_ctrl) * DT_CTRL / self.tau
    a = self.delivered(self.a_ctrl) + self.push
    if self.stopped:
      if self.stop_req or request + self.push <= 0.05:
        self.a = 0.0
        return
      self.stopped = False
    self.a = a
    v_next = self.v + a * DT_CTRL
    if v_next <= 0.0 and a < 0.0:
      frac = self.v / (self.v - v_next)
      self.s += self.v * frac * DT_CTRL / 2
      if self.stop_decel is None:
        self.stop_decel, self.t_stop = -a, self.t
      self.v, self.stopped = 0.0, True
    else:
      self.s += (self.v + v_next) / 2 * DT_CTRL
      self.v = v_next


@dataclass
class Sent:
  frame: int
  msg: dict  # the decoded SCC_CONTROL
  raw: list  # [addr, _, dat, bus]
  enabled: bool
  override: bool
  v: float  # the car's speed when it was sent


class Drive:
  """The real CarController (and LongControl), fed like controlsd/card feed them, against the Plant."""
  def __init__(self, tuning=True, radar=True, CP=None, v=0.0, a=0.0, toggles=None, plant=None, on_msg=None):
    self.CP = CP if CP is not None else make_CP(radar=radar)
    self.controller = CarController("hyundai_canfd", self.CP, None)
    self.LoC = LongControl(self.CP)
    self.toggles = toggles if toggles is not None else make_toggles(self.CP, tuning)
    self.plant = plant if plant is not None else Plant(v, a)
    self.parser = CANParser("hyundai_canfd", [("SCC_CONTROL", 0)], 0)
    self.on_msg = on_msg
    self.msgs: list[Sent] = []
    self.can_sends = []
    self.intent = 0.0  # what controlsd puts in CC.actuators.speed with the toggle on (stop_intent)

  def step(self, a_target, should_stop=False, enabled=True, override=False, v=None, a=None, a_ego_noise=0.0, pitch=None):
    plant = self.plant
    v_ego = plant.v if v is None else v
    a_ego = (plant.a if a is None else a) + a_ego_noise
    CS_out = car.CarState.new_message(vEgo=v_ego, vEgoRaw=v_ego, aEgo=a_ego, standstill=v_ego < 1e-3, gasPressed=override)
    long_active = enabled and not override
    # controlsd: the long control state in carControl is the one before this frame's LongControl update
    long_control_state = self.LoC.long_control_state
    accel = self.LoC.update(long_active, CS_out, a_target, should_stop, (ACCEL_MIN, ACCEL_MAX), self.toggles)
    self.accel = float(clip(accel, ACCEL_MIN, ACCEL_MAX))

    CC = car.CarControl.new_message(enabled=enabled, longActive=long_active)
    CC.actuators.accel = float(accel)
    CC.actuators.longControlState = long_control_state
    if getattr(self.toggles, "hyundai_long_tuning", False):
      CC.actuators.speed = float(self.intent)
    if pitch is not None:  # controlsd: the calibrated orientation (pitch > 0 uphill), when locationd has one
      CC.orientationNED = [0.0, float(pitch), 0.0]
    CC.cruiseControl.override = enabled and override
    CC.hudControl.setSpeed = 20.0
    CC.hudControl.leadDistanceBars = 2
    CS = SimpleNamespace(out=CS_out, is_metric=True)

    frame = self.controller.frame
    _, can_sends = self.controller.update(CC.as_reader(), CS, 0, self.toggles)
    self.can_sends.append(can_sends)
    scc = [m for m in can_sends if m[0] == SCC_CONTROL]
    msg = None
    if scc:
      assert len(scc) == 1
      self.parser.update_strings([can_list_to_can_capnp(scc, msgtype='sendcan')], sendcan=True)
      msg = dict(self.parser.vl['SCC_CONTROL'])
      self.msgs.append(Sent(frame, msg, scc[0], enabled, override, plant.v))
      if self.on_msg is not None:
        self.on_msg(self.msgs[-1])
    plant.step(msg)
    return msg


def run_stop(v0, a0, tuning, plant=None, a_ego_noise=None, radar=True, push=0.0):
  """Brake at a0 at speed v0 (steady), then the planner asks to stop; returns the Drive once the car stood still 3 s."""
  drive = Drive(tuning=tuning, radar=radar, plant=plant if plant is not None else Plant(v0, -a0, push=push))
  for _ in range(100):
    drive.step(-a0, v=v0)
    drive.plant.hold(v0, -a0)
  for i in range(900):
    drive.step(-a0, should_stop=True, a_ego_noise=0.0 if a_ego_noise is None else a_ego_noise())
    if drive.plant.stop_decel is not None and i > 600:
      break
  assert drive.plant.stop_decel is not None, (v0, a0, tuning)
  return drive


# frozen copy of today's SCC_CONTROL (create_acc_control before the tuning), for the byte-for-byte comparison
def today_acc_control(packer, CAN, enabled, accel_last, accel, stopping, gas_override, set_speed, hud_control, camera_scc=False):
  jerk = 5
  jn = jerk / 50
  if not enabled or gas_override:
    a_val, a_raw = 0, 0
  else:
    a_raw = accel
    a_val = clip(accel, accel_last - jn, accel_last + jn)
  values = {
    "ACCMode": 0 if not enabled else (2 if gas_override else 1),
    "MainMode_ACC": 1,
    "StopReq": 1 if stopping else 0,
    "aReqValue": a_val,
    "aReqRaw": a_raw,
    "VSetDis": set_speed,
    "JerkLowerLimit": jerk if enabled else 1,
    "JerkUpperLimit": 3.0,
    "ACC_ObjDist": 1,
    "ObjValid": 0,
    "OBJ_STATUS": 2,
    "SET_ME_2": 0x4,
    "SET_ME_3": 0x3,
    "SET_ME_TMP_64": 0x64,
    "DISTANCE_SETTING": hud_control.leadDistanceBars,
  }
  if camera_scc:
    values.update({"TARGET_DISTANCE": 204.6, "ZEROS_6": 0x100})
  return packer.make_can_msg("SCC_CONTROL", CAN.ECAN, values)


def stop_and_go(drive, panda=None):
  """Cruise, approach and stop behind a lead, hold, resume, gas override, disengage mid-brake, re-engage, hard cut-in,
  disengage at standstill and re-engage while stopped. panda: called with (enabled, gas) every frame.
  Returns the car's speeds per phase."""
  speeds = {}

  def run(phase, frames, a_target, should_stop=False, enabled=True, override=False):
    for _ in range(frames):
      if panda is not None:
        panda(enabled, override)
      drive.step(a_target(drive) if callable(a_target) else a_target, should_stop, enabled, override)
      speeds.setdefault(phase, []).append(drive.plant.v)

  drive.plant.hold(15.0, 0.0)
  run("cruise", 100, 0.0)
  run("approach", 400, lambda d: max(-1.2, -0.01 * len(d.msgs)))         # lead slows: approach braking
  run("approach", 300, lambda d: -1.0 if d.plant.v > 1.2 else -0.6)
  run("stop", 600, -0.6, should_stop=True)                                # stop, standstill, hold
  run("resume", 300, 1.0)
  run("override", 100, 1.0, override=True)                                # gas override
  run("cruise 2", 200, 0.5)
  run("brake", 100, -2.0)                                                  # braking ...
  run("disengaged", 100, -2.0, enabled=False)                              # ... disengage mid-brake
  run("re-engaged", 200, -1.0)
  run("cut-in", 150, -3.5)                                                 # hard cut-in
  run("stop 2", 300, -1.5, should_stop=True)
  run("disengaged at standstill", 100, 0.0, should_stop=True, enabled=False)
  run("re-engaged at standstill", 300, 0.0, should_stop=True)
  run("go", 200, 1.0)
  return speeds


# *** sunnypilot's tests (opendbc/sunnypilot/car/hyundai/tests/test_tuning_controller.py), adapted ***

@dataclass
class SpCP:
  carFingerprint: str = CAR.KIA_NIRO_EV
  radarUnavailable: bool = False
  stopAccel: float = -2.0
  stoppingDecelRate: float = 0.8


@dataclass
class SpActuators:
  accel: float = 0.0
  longControlState: int = LongCtrlState.pid


@dataclass
class SpCC:
  actuators: SpActuators = field(default_factory=SpActuators)
  longActive: bool = True


@dataclass
class SpOut:
  vEgo: float = 0.0
  aEgo: float = 0.0


@dataclass
class SpCS:
  out: SpOut = field(default_factory=SpOut)


class TestLongitudinalTuningController:
  def setup_method(self):
    self.CP = SpCP()
    self.CC = SpCC()
    self.CS = SpCS()
    self.controller = LongitudinalTuning(self.CP)

  def test_tuning_type(self):
    # sunnypilot: predictive with radar, dynamic without
    assert self.controller.tuning_type == LongitudinalTuningType.PREDICTIVE
    assert LongitudinalTuning(SpCP(radarUnavailable=True)).tuning_type == LongitudinalTuningType.DYNAMIC

  def test_stopping_state(self):
    self.controller.get_stopping_state(LongCtrlState.stopping)
    assert self.controller.stopping
    assert self.controller.stopping_count == 0
    self.controller.get_stopping_state(LongCtrlState.pid)
    assert not self.controller.stopping

  def test_stopping_state_after_1s(self):
    # from pid, StopReq only once the stopping state lasted more than 1 s (20 Hz updates)
    self.controller.long_control_state_last = LongCtrlState.pid
    updates = 0
    while not self.controller.stopping:
      self.controller.get_stopping_state(LongCtrlState.stopping)
      updates += 1
    # the first update is at t=0: StopReq 1.05 s after the stopping state began
    assert (updates - 1) * lt.DT_UPDATE == pytest.approx(1.05)

  def test_calc_speed_based_jerk(self):
    assert (0.5, 5.0) == self.controller._calculate_speed_based_jerk_limits(0.0, LongCtrlState.stopping)
    for velocity in [0.0, 2.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0]:
      upper_limit = float(np.interp(velocity, [0.0, 5.0, 20.0], [2.0, 3.0, 2.0]))
      lower_limit = float(np.interp(velocity, [0.0, 5.0, 20.0], [5.0, 3.5, 3.0]))
      assert (upper_limit, lower_limit) == self.controller._calculate_speed_based_jerk_limits(velocity, LongCtrlState.pid)

  def test_calc_lookahead_jerk(self):
    upper, lower = self.controller._calculate_lookahead_jerk(-0.5, 4.9)
    assert upper == pytest.approx(-1.1, abs=0.1)
    assert lower == pytest.approx(-1.1, abs=0.1)
    upper, lower = self.controller._calculate_lookahead_jerk(0.5, 5.0)
    assert upper == pytest.approx(1.1, abs=0.1)
    assert lower == pytest.approx(1.1, abs=0.1)

  def test_calc_jerk(self):
    # predictive
    self.controller.desired_accel = -3.5
    self.controller.accel_last = -1.0
    self.controller.calculate_jerk(10.0, LongCtrlState.pid)
    assert self.controller.jerk_upper == 0.5
    assert self.controller.jerk_lower == pytest.approx(3.3, abs=0.01)

    # dynamic
    controller = LongitudinalTuning(SpCP(radarUnavailable=True))
    controller.desired_accel = -3.5
    controller.accel_last = -1.0
    for _ in range(50):
      controller.calculate_jerk(10.0, LongCtrlState.pid)
    assert controller.jerk_upper == pytest.approx(2.67, abs=0.01)
    assert controller.jerk_lower == pytest.approx(3.33, abs=0.01)

  def test_calc_accel(self):
    self.controller.accel_last = 0.0
    self.controller.desired_accel = 1.5
    self.controller.jerk_upper, self.controller.jerk_lower = 2.0, 3.0
    self.controller.calculate_accel()
    assert self.controller.actual_accel == pytest.approx(2.0 * lt.DT_UPDATE)

    # dynamic: not integrated
    controller = LongitudinalTuning(SpCP(radarUnavailable=True))
    controller.desired_accel = 1.5
    controller.calculate_accel()
    assert controller.actual_accel == 1.5

    # long control inactive: everything back to 0
    self.CC.actuators.accel = 1.5
    for frame in range(10):
      self.controller.update(self.CC, self.CS, frame)
    assert self.controller.actual_accel > 0.0
    self.CC.longActive = False
    self.controller.update(self.CC, self.CS, 10)
    assert self.controller.desired_accel == 0.0 and self.controller.actual_accel == 0.0 and self.controller.accel_last == 0.0

    # StopReq and standing still: hold at 0 (FrogPilot: once the car has stood still for STANDSTILL_TIME)
    self.CC.longActive = True
    self.CC.actuators = SpActuators(accel=-2.0, longControlState=LongCtrlState.stopping)
    for frame in range(15, 15 + lt.STANDSTILL_FRAMES + lt.UPDATE_FRAMES):
      self.controller.update(self.CC, self.CS, frame)
    assert self.controller.stopping
    assert self.controller.desired_accel == 0.0

    # ... not while the car still moves
    self.CS.out.vEgo = 0.05
    self.controller.update(self.CC, self.CS, 50)
    assert self.controller.stopping and self.controller.desired_accel == -2.0

  def test_update(self):
    self.CC.actuators.accel = 2.0
    self.CC.actuators.longControlState = LongCtrlState.pid
    self.CS.out.aEgo = 2.0
    self.CS.out.vEgo = 5.0

    self.controller.update(self.CC, self.CS, 0)
    assert self.controller.jerk_lower == 0.5
    assert self.controller.jerk_upper == 3.0
    assert self.controller.desired_accel == 2.0

  def test_jerk_limited_integrator(self):
    assert jerk_limited_integrator(1.0, 0.0, 2.0, 5.0) == pytest.approx(0.1)
    assert jerk_limited_integrator(-1.0, 0.0, 2.0, 5.0) == pytest.approx(-0.25)
    assert jerk_limited_integrator(0.05, 0.0, 2.0, 5.0) == pytest.approx(0.05)


# *** gating ***

class TestGating:
  def test_only_canfd_openpilot_long(self):
    assert CarController("hyundai_canfd", make_CP(), None).long_tuning is not None
    assert CarController("hyundai_canfd", make_CP(long=False), None).long_tuning is None
    CP = make_CP(CAR.HYUNDAI_SONATA)
    assert CP.openpilotLongitudinalControl
    assert CarController(DBC[CP.carFingerprint]['pt'], CP, None).long_tuning is None

  def test_car_specific_configs_never_apply(self):
    # sunnypilot's per-car overrides are kept for parity with its tests only: none of those cars is CAN-FD
    assert lt.CAR_SPECIFIC_CONFIGS and not set(lt.CAR_SPECIFIC_CONFIGS) & set(CANFD_CAR)

  @pytest.mark.parametrize("toggle", ["off", "missing"])
  def test_off_is_byte_identical(self, toggle):
    # all CAN output of a whole stop-and-go drive, against a CarController that never had the tuning
    CP = make_CP()
    frogpilot_toggles = make_toggles(CP, False)
    if toggle == "missing":
      del frogpilot_toggles.hyundai_long_tuning  # e.g. toggles published by an older version
    drive = Drive(CP=CP, toggles=frogpilot_toggles)
    stop_and_go(drive)
    reference = Drive(CP=CP, toggles=make_toggles(CP, False))
    reference.controller.long_tuning = None
    stop_and_go(reference)
    assert len(drive.msgs) > 1500
    assert drive.can_sends == reference.can_sends

  def test_off_matches_frozen_formula(self):
    CP = make_CP()
    CAN = CanBus(CP)
    for missing in (False, True):
      packer = CANPacker("hyundai_canfd")
      toggles = make_toggles(CP, False)
      if missing:
        del toggles.hyundai_long_tuning
      controller = CarController("hyundai_canfd", CP, None)
      accel_last = 0.0
      rng = np.random.default_rng(0)
      for frame in range(2000):
        enabled = frame % 700 < 600
        override = 300 <= frame % 700 < 350
        state = [LongCtrlState.pid, LongCtrlState.stopping, LongCtrlState.starting][(frame // 150) % 3] if enabled and not override else LongCtrlState.off
        accel = float(rng.uniform(-4.0, 2.5)) if frame % 37 == 0 else float(np.sin(frame / 50) * 2)
        CC = car.CarControl.new_message(enabled=enabled, longActive=enabled and not override)
        CC.actuators.accel = accel
        CC.actuators.longControlState = state
        CC.cruiseControl.override = enabled and override
        CC.hudControl.setSpeed = 25.0
        CC.hudControl.leadDistanceBars = 3
        CS = SimpleNamespace(out=car.CarState.new_message(vEgo=10.0, aEgo=0.0), is_metric=True)
        _, can_sends = controller.update(CC.as_reader(), CS, 0, toggles)
        scc = [m for m in can_sends if m[0] == SCC_CONTROL]
        if frame % 2 == 0:
          clipped = clip(accel, ACCEL_MIN, ACCEL_MAX)
          expected = today_acc_control(packer, CAN, enabled, accel_last, clipped, state == LongCtrlState.stopping, enabled and override,
                                       25.0 * 3.6, CC.hudControl, camera_scc=True)
          assert scc == [expected], frame
          accel_last = clipped
        else:
          assert scc == []

  def test_on_differs(self):
    # so the byte-for-byte test means something: with the toggle on, SCC_CONTROL does change
    drives = {}
    for tuning in (False, True):
      drives[tuning] = Drive(CP=make_CP(), tuning=tuning)
      stop_and_go(drives[tuning])
    assert [m.raw for m in drives[False].msgs] != [m.raw for m in drives[True].msgs]

  def test_toggle_while_driving_resets(self):
    CP = make_CP()
    drive = Drive(CP=CP, v=1.5, a=-1.0)
    tuning = drive.controller.long_tuning
    for _ in range(100):
      drive.step(-1.0, v=1.5)
      drive.plant.hold(1.5, -1.0)
    for _ in range(60):
      drive.step(-1.0, should_stop=True)
    assert tuning.easing.active

    # off: today's SCC_CONTROL (longcontrol's ramp, StopReq at once, fixed jerk limits)
    drive.toggles.hyundai_long_tuning = False
    frame = drive.controller.frame
    n_msgs = len(drive.msgs)
    accel_at = {}
    for _ in range(4):
      drive.step(-1.0, should_stop=True)
      accel_at[drive.controller.frame - 1] = drive.accel
    assert len(drive.msgs) == n_msgs + 2  # SCC_CONTROL goes out every other frame
    for sent in drive.msgs[n_msgs:]:
      # aReq has a 0.01 resolution; the eased hold is far from longcontrol's ramp here
      assert sent.msg['aReqRaw'] == pytest.approx(accel_at[sent.frame], abs=0.0101)
      assert abs(sent.msg['aReqRaw'] - (-tuning.easing.decel)) > 0.1
      assert (sent.msg['StopReq'], sent.msg['JerkLowerLimit'], sent.msg['JerkUpperLimit']) == (1, 5.0, 3.0)
    # reset when switched off, then not updated while off (an update would have seen the stopping state again)
    assert tuning.lcs_frame_last == LongCtrlState.off and tuning.stopping_count == 0
    assert not tuning.easing.active and tuning.easing.travelled == 0.0
    assert drive.controller.frame == frame + 4

    # on again: starts clean from the command being sent, no stale stop or firm braking state, and in longcontrol's
    # current state: not "from off", which would set StopReq at once while the car still rolls
    drive.toggles.hyundai_long_tuning = True
    accel_sent = drive.controller.accel_last
    n_msgs = len(drive.msgs)
    drive.step(-1.0, should_stop=True)
    assert not tuning.easing.active and not tuning.firm_braking
    assert tuning.stopping_count <= 1
    assert abs(tuning.actual_accel - accel_sent) <= 0.3
    for _ in range(700):
      drive.step(-1.0, should_stop=True)
    after = drive.msgs[n_msgs:]
    assert drive.plant.stop_decel is not None and drive.plant.v == 0.0
    assert not any(m.msg['StopReq'] for m in after if m.v > 0.0)
    assert after[-1].msg['StopReq'] and after[-1].msg['aReqValue'] == 0.0  # sunnypilot's hold (reached at 0.5 m/s^3)

  @pytest.fixture
  def frogpilot_params(self, monkeypatch, tmp_path):
    # see test_hyundai_canfd_radar_tracks.py: point FrogPilotVariables' module-level stores at this test's tmp_path
    stores = {name: Params(str(tmp_path / name)) for name in ("params", "params_cache", "params_default", "params_memory")}
    for name, store in stores.items():
      monkeypatch.setattr(frogpilot_variables, name, store)
    monkeypatch.setattr(frogpilot_variables, "Params", lambda path=None: Params(path) if path else stores["params"])
    return stores

  @pytest.mark.parametrize("candidate, long, longitudinal_tune, expected", [
    (CAR.HYUNDAI_IONIQ_5, True, True, True),
    (CAR.KIA_EV6, True, True, True),
    (CAR.HYUNDAI_IONIQ_5, True, False, False),
    (CAR.HYUNDAI_IONIQ_5, False, True, False),
    (CAR.HYUNDAI_SONATA, True, True, False),
    (CAR.HYUNDAI_KONA_EV, True, True, False),
    ("TOYOTA_RAV4_TSS2", True, True, False),
    ("HONDA_CIVIC_BOSCH", True, True, False),
    ("CHEVROLET_VOLT", True, True, False),
    ("VOLKSWAGEN_GOLF_MK7", True, True, False),
  ])
  def test_frogpilot_toggle(self, frogpilot_params, candidate, long, longitudinal_tune, expected):
    # only Hyundai/Kia/Genesis CAN-FD with openpilot longitudinal and the toggle on; with LongitudinalTune on, every
    # other car (and Hyundai CAN) keeps it off, so controlsd never sets CC.actuators.speed for them
    CP = make_CP(candidate, radar=True, long=long)
    frogpilot_params["params"].put("CarParamsPersistent", CP.to_bytes())
    frogpilot_params["params"].put_bool("LongitudinalTune", longitudinal_tune)
    toggles = frogpilot_variables.FrogPilotVariables().frogpilot_toggles
    assert toggles.hyundai_long_tuning is expected

  def test_controlsd_sets_intent_only_with_the_toggle(self):
    # controlsd's only write of CC.actuators.speed is stop_intent() under frogpilot_toggles.hyundai_long_tuning: with it
    # off (every other car, test_frogpilot_toggle) carControl is what it was
    with open(os.path.join(BASEDIR, "selfdrive/controls/controlsd.py")) as f:
      tree = ast.parse(f.read())
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    writes = [node for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and
              any(isinstance(t, ast.Attribute) and t.attr == "speed" for t in (node.targets if isinstance(node, ast.Assign) else [node.target]))]
    setattrs = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "setattr"]
    assert len(writes) == 1 and not any(len(c.args) > 1 and isinstance(c.args[1], ast.Constant) and c.args[1].value == "speed" for c in setattrs)
    write = writes[0]
    assert ast.unparse(write.targets[0]) == "actuators.speed" and ast.unparse(write.value).startswith("stop_intent(")
    gate = parents[write]
    assert isinstance(gate, ast.If) and write in gate.body
    assert ast.unparse(gate.test) == "getattr(self.frogpilot_toggles, 'hyundai_long_tuning', False)"


# *** safety ***

class PandaCanfd:
  """libpanda with the safety mode of a camera SCC CAN-FD EV with openpilot longitudinal."""
  def __init__(self):
    self.packer = CANPackerPanda("hyundai_canfd")
    self.safety = libpanda_py.libpanda
    self.safety.set_safety_hooks(Panda.SAFETY_HYUNDAI_CANFD, Panda.FLAG_HYUNDAI_CAMERA_SCC | Panda.FLAG_HYUNDAI_EV_GAS | Panda.FLAG_HYUNDAI_LONG)
    self.safety.init_tests()
    self.safety.set_alternative_experience(ALTERNATIVE_EXPERIENCE.DISABLE_DISENGAGE_ON_GAS)

  def __call__(self, enabled, gas):
    self.safety.safety_rx_hook(self.packer.make_can_msg_panda("ACCELERATOR", 0, {"ACCELERATOR_PEDAL": 100 if gas else 0}))
    self.safety.set_controls_allowed(enabled)
    assert self.safety.get_longitudinal_allowed() == (enabled and not gas)

  def tx(self, can_msg):
    addr, _, dat, bus = can_msg
    return self.safety.safety_tx_hook(libpanda_py.make_CANPacket(addr, bus, dat))


class TestSafety:
  @pytest.mark.parametrize("radar", [True, False])
  def test_panda_accepts_every_scc_control(self, radar):
    panda = PandaCanfd()
    accepted = []
    drive = Drive(radar=radar, on_msg=lambda sent: accepted.append(panda.tx(sent.raw)))
    speeds = stop_and_go(drive, panda)

    assert len(accepted) > 1500 and all(accepted)
    # the drive went through all of it: the car really stops, stands, resumes and stops again
    assert min(speeds["stop"]) == 0.0 and speeds["stop"][-1] == 0.0
    assert max(speeds["resume"]) > 1.0
    # (a genuine start goes once longcontrol stayed out of its stopping state for START_CONFIRM_TIME)
    assert min(speeds["stop 2"]) == 0.0 and max(speeds["go"]) > 0.4
    assert any(m.msg['StopReq'] and m.v == 0.0 for m in drive.msgs)
    assert any(m.msg['aReqValue'] <= -3.4 for m in drive.msgs)
    assert any(m.override for m in drive.msgs) and any(not m.enabled for m in drive.msgs)

  @pytest.mark.parametrize("radar", [True, False])
  def test_zero_when_disengaged_or_overridden(self, radar):
    drive = Drive(radar=radar)
    stop_and_go(drive)
    for sent in drive.msgs:
      msg = sent.msg
      assert ACCEL_MIN <= msg['aReqValue'] <= ACCEL_MAX and ACCEL_MIN <= msg['aReqRaw'] <= ACCEL_MAX
      if not sent.enabled or sent.override:
        assert msg['aReqValue'] == 0.0 and msg['aReqRaw'] == 0.0
        assert msg['StopReq'] == 0

  def test_reset_on_disengage_and_override(self):
    drive = Drive(v=10.0)
    tuning = drive.controller.long_tuning
    for _ in range(100):
      drive.step(-2.0, v=10.0)
    for enabled, override in ((False, False), (True, True)):
      drive.step(-2.0, v=10.0, enabled=enabled, override=override)
      assert tuning.actual_accel == tuning.accel_last == tuning.car_accel == 0.0
      assert not tuning.firm_braking and not tuning.stopping and not tuning.easing.active
      # re-engage (LongControl passes through its starting state for a frame): nothing stale, the command starts from
      # 0 and goes straight to the braking demand
      drive.step(-2.0, v=10.0)
      drive.step(-2.0, v=10.0)
      assert tuning.actual_accel == -2.0
      for _ in range(100):
        drive.step(-2.0, v=10.0)

  def test_accel_clipped(self):
    drive = Drive(v=10.0)
    for a_target in (-6.0, 4.0):
      for _ in range(100):
        msg = drive.step(a_target, v=10.0)
        if msg is not None:
          assert ACCEL_MIN <= msg['aReqValue'] <= ACCEL_MAX


# *** braking responsiveness: never later than today ***

def step_response(v, target, tuning, radar=True, phase=0):
  """Frames until the request reaches target after the planner steps from 0 to target, on CAN (aReqValue) and in the car
  (after its own jerk limits)."""
  drive = Drive(tuning=tuning, radar=radar, v=v)
  t_can = t_car = None
  settle = 200 + phase
  for i in range(settle + 150):
    msg = drive.step(0.0 if i < settle else target, v=v)
    drive.plant.v = v
    if i >= settle:
      if t_can is None and msg is not None and msg['aReqValue'] <= target + 0.011:
        t_can = (i - settle) * DT_CTRL
      if t_car is None and drive.plant.car_req <= target + 0.011:
        t_car = (i - settle) * DT_CTRL
  return t_can, t_car


def open_loop(sequence, tuning, v=20.0, radar=True):
  """The planner's accel sequence (100 Hz) at a constant speed: per SCC_CONTROL the planner's accel, aReqValue and the
  car's own request."""
  drive = Drive(tuning=tuning, radar=radar, v=v)
  plan, can, car_req = [], [], []
  for a_target in sequence:
    msg = drive.step(a_target, v=v)
    drive.plant.v = v
    if msg is not None:
      plan.append(a_target)
      can.append(msg['aReqValue'])
      car_req.append(drive.plant.car_req)
  return np.array(plan), np.array(can), np.array(car_req), drive


def ramp(rate, a_end, n=800, start=200):
  # the planner's accel ramping at rate (m/s^3) to a_end, changing at 20 Hz
  return [max(a_end, -rate * ((max(i - start, 0) * DT_CTRL) // 0.05) * 0.05) for i in range(n)]


def release(rate, a_from=-2.5, a_to=-0.3, n=600, start=300):
  # the planner holding a_from, then releasing at rate (m/s^3) to a_to, at 20 Hz
  return [a_from if i < start else min(a_to, a_from + rate * (((i - start) * DT_CTRL) // 0.05) * 0.05) for i in range(n)]


class TestBrakingResponsiveness:
  @pytest.mark.parametrize("radar", [True, False])
  @pytest.mark.parametrize("phase", [0, 1, 3])
  @pytest.mark.parametrize("v", [3.0, 10.0, 25.0])
  def test_time_to_reach(self, v, phase, radar):
    for target in (-1.5, -2.5, -3.5):
      today = step_response(v, target, False, radar, phase)
      tuned = step_response(v, target, True, radar, phase)
      print(f"v={v} target={target} radar={radar} phase={phase}: today CAN {today[0]:.2f} s car {today[1]:.2f} s, " +
            f"tuned CAN {tuned[0]:.2f} s car {tuned[1]:.2f} s")
      assert tuned[0] <= today[0] and tuned[1] <= today[1]
      # today: the car's own JerkLowerLimit of 5 m/s^3
      assert today[1] == pytest.approx(-target / 5.0, abs=0.03)

  def test_sunnypilot_alone_is_slower(self, monkeypatch):
    # without the tracking band (sunnypilot's tuning alone) the car would be asked for less braking for longer
    sunnypilot_alone(monkeypatch)
    for v in (3.0, 10.0, 25.0):
      today = step_response(v, -1.5, False)
      tuned = step_response(v, -1.5, True)
      assert tuned[1] is None or tuned[1] > today[1] + 0.3

  @pytest.mark.parametrize("radar", [True, False])
  @pytest.mark.parametrize("rate, a_end", [(0.5, -1.0), (1.0, -2.0), (2.0, -3.5)])
  @pytest.mark.parametrize("v", [10.0, 25.0])
  def test_braking_ramp_not_later(self, v, rate, a_end, radar):
    # a slowly building braking demand: no lag at all from BRAKE_PASS_ACCEL on, at most the band before, and hardly any
    # speed lost against today (sunnypilot's lookahead alone loses several times more)
    plan, can0, car0, _ = open_loop(ramp(rate, a_end), False, v, radar)
    _, can1, car1, _ = open_loop(ramp(rate, a_end), True, v, radar)
    plan, can0, car0, can1, car1 = (x[50:] for x in (plan, can0, car0, can1, car1))  # after engaging (LongControl's starting state)
    firm = plan <= lt.BRAKE_PASS_ACCEL
    assert np.all(can1[firm] <= can0[firm] + 0.011)
    assert np.all(can1 <= plan + lt.BRAKE_BAND + 0.011)
    speed_lost = float(np.sum(car1 - car0) * 2 * DT_CTRL)
    print(f"ramp {rate} m/s^3 to {a_end} at {v} m/s, radar={radar}: speed lost against today {speed_lost:+.3f} m/s")
    assert speed_lost <= 0.06

  @pytest.mark.parametrize("radar", [True, False])
  @pytest.mark.parametrize("rate", [1.0, 3.0, 10.0])
  @pytest.mark.parametrize("v", [10.0, 25.0])
  def test_release_follows_planner(self, v, rate, radar):
    # the planner releases braking: never more than RELEASE_GAP more braking than it asks for (at BRAKE_PASS_ACCEL and
    # below), and the car's own request never brakes much more than today's (sunnypilot's lookahead alone held the
    # brakes on: speed undershoot, then re-acceleration)
    plan, can0, car0, _ = open_loop(release(rate), False, v, radar)
    _, can1, car1, _ = open_loop(release(rate), True, v, radar)
    firm = plan <= lt.BRAKE_PASS_ACCEL
    assert np.all(can1[firm] >= plan[firm] - lt.RELEASE_GAP - 0.011)
    over = float(np.max(car0 - car1))
    print(f"release at {rate} m/s^3 at {v} m/s, radar={radar}: CAN over-braking {np.max(plan - can1):.2f}, car request {over:.2f} " +
          "more braking than today")
    assert over <= lt.BRAKE_BAND

  @pytest.mark.parametrize("hi, lo", [(1.5, 0.3), (0.8, 0.0)])
  def test_positive_drop_smoothed_like_sunnypilot(self, monkeypatch, hi, lo):
    # less acceleration (no braking asked for) is smoothed exactly as sunnypilot does it
    sequence = [hi] * 300 + [lo] * 100
    _, tuned, _, _ = open_loop(sequence, True, 10.0)
    sunnypilot_alone(monkeypatch)
    _, sunnypilot, _, _ = open_loop(sequence, True, 10.0)
    assert np.array_equal(tuned, sunnypilot)
    assert tuned[151] >= lo + 0.5  # the first message after the drop

  @pytest.mark.parametrize("name, sequence", [
    ("planner noise 0.05", lambda: planner_noise(0, 0.05)),
    ("planner noise 0.1", lambda: planner_noise(1, 0.1)),
    ("planner noise 0.2", lambda: planner_noise(2, 0.2)),
    ("set speed changes", lambda: planner_set_speed()),
  ])
  @pytest.mark.parametrize("v", [5.0, 20.0])
  def test_no_braking_bias(self, name, sequence, v):
    # noise in the planner's output must not turn into a steady braking bias. In the car, today's own jerk limits
    # (5 m/s^3 down, 3 up) already bias a noisy request towards braking a little: no worse than that
    bias = {}
    for tuning in (False, True):
      plan, can, car_req, _ = open_loop(sequence(), tuning, v)
      bias[tuning] = float(np.mean(can[50:] - plan[50:])), float(np.mean(car_req[50:] - plan[50:]))
    print(f"{name} at {v} m/s: mean(aReqValue - planner) today {bias[False][0]:+.3f} tuned {bias[True][0]:+.3f}, " +
          f"car request today {bias[False][1]:+.3f} tuned {bias[True][1]:+.3f} m/s^2")
    assert abs(bias[True][0]) <= 0.02
    assert abs(bias[True][1]) <= max(0.02, abs(bias[False][1]) + 0.02)


# *** human-like stops ***

STOP_SPEEDS = [0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
STOP_DECELS = [0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5]


def extra_distance_bound(v0, a0):
  # against today's ramp to stopAccel. A stop that begins early (the speed predicted 0.5 s ahead above 0.8 m/s: a large
  # vEgoStopping) is planned where holding the planner's braking ends it, at most 0.4 m beyond where the ramp would.
  # Hard-coded, so a change of the constants under test does not move the bound with it
  early = v0 - a0 * 0.5 > 0.8
  return 0.45 if early else 0.15


def comfort_feasible(v0, a0):
  # the stop at the entry braking lasts long enough (>= 0.8 s) to release a braking of at most 2 m/s^2 through the
  # actuator lag; shorter or harder stops cannot be eased in time
  return v0 / a0 >= 0.8 and a0 <= 2.0


class TestStopEasing:
  @pytest.mark.parametrize("radar", [True, False])
  def test_stop_distance_and_comfort(self, radar):
    rows = []
    for v0 in STOP_SPEEDS:
      for a0 in STOP_DECELS:
        today = run_stop(v0, a0, False, radar=radar).plant
        tuned = run_stop(v0, a0, True, radar=radar).plant
        rows.append((v0, a0, today.s, tuned.s, today.stop_decel, tuned.stop_decel))
    print(f"\n radar={radar}\n  v0   a0 | dist today  tuned  extra | decel at standstill today  tuned")
    for v0, a0, s0, s1, d0, d1 in rows:
      note = "" if comfort_feasible(v0, a0) else "  (too short to ease)"
      print(f"{v0:4.2f} {a0:4.2f} |     {s0:6.3f} {s1:6.3f} {s1 - s0:+6.3f} |                     {d0:5.2f}  {d1:5.2f}{note}")
    for v0, a0, s0, s1, d0, d1 in rows:
      assert s1 - s0 <= extra_distance_bound(v0, a0), (v0, a0)
      assert d1 <= d0 + 0.01, (v0, a0)  # never a harder stop than today
      if comfort_feasible(v0, a0):
        assert d1 <= 0.6, (v0, a0)
        assert d0 >= 0.55  # today's ramp to stopAccel makes these stops end hard
    feasible = [r for r in rows if comfort_feasible(r[0], r[1])]
    assert len(feasible) >= 30
    print(f"comfort region: decel at standstill today {np.mean([r[4] for r in feasible]):.2f} (max {max(r[4] for r in feasible):.2f}), " +
          f"tuned {np.mean([r[5] for r in feasible]):.2f} (max {max(r[5] for r in feasible):.2f}); " +
          f"extra distance worst {max(r[3] - r[2] for r in rows):+.3f} m, mean {np.mean([r[3] - r[2] for r in rows]):+.3f} m")

  @pytest.mark.parametrize("radar", [True, False])
  def test_hold_then_release(self, radar):
    # the request holds at least the planner's braking until the release, does not ramp to stopAccel, is eased to
    # EASE_END_DECEL before the car stands still and only then goes to sunnypilot's hold at 0
    drive = run_stop(1.25, 0.75, True, radar=radar)
    stop = [m for m in drive.msgs if m.frame >= 100]
    requests = np.array([m.msg['aReqValue'] for m in stop])
    release = int(np.argmin(requests))
    assert np.all(requests[:release + 1] <= -0.75 + 0.011)
    assert requests.min() >= -2.0
    assert np.all(np.diff(requests[release:]) >= -0.011)  # once released, only less braking
    moving = [m.msg['aReqValue'] for m in stop if m.v > 0.0]
    assert max(moving) <= -lt.EASE_END_DECEL + 0.011  # never released below the gentle level while the car moves
    assert moving[-1] == pytest.approx(-lt.EASE_END_DECEL, abs=0.02)
    assert stop[-1].msg['aReqValue'] == 0.0 and stop[-1].msg['StopReq'] == 1

  @pytest.mark.parametrize("radar", [True, False])
  def test_stop_req_timing(self, radar):
    drive = run_stop(1.5, 1.0, True, radar=radar)
    stop = [m for m in drive.msgs if m.frame >= 100]
    first_stop_req = next(i for i, m in enumerate(stop) if m.msg['StopReq'])
    # sunnypilot's timing: after the stopping state lasted more than 1 s (today: at once)
    assert first_stop_req * 2 * DT_CTRL >= 1.0
    assert all(m.msg['StopReq'] for m in stop[first_stop_req:])
    # never close to 0 m/s^2 while the car still moves
    for m in stop:
      if m.v > 0.0:
        assert m.msg['aReqValue'] <= -0.25, m

  def test_stop_req_once_standing(self):
    # a short stop: standing still before the stopping state lasted 1 s: StopReq at the latest STANDSTILL_TIME later
    drive = run_stop(0.3, 2.0, True)
    stop = [m for m in drive.msgs if m.frame >= 100]
    t_stop = drive.plant.t_stop
    first_stop_req = next(m for m in stop if m.msg['StopReq'])
    assert t_stop < 1.0
    assert (first_stop_req.frame - 100) * DT_CTRL <= t_stop + lt.STANDSTILL_TIME + 0.1

  def test_stop_from_off(self):
    # engaging while stopped: StopReq at once and sunnypilot's hold, as in sunnypilot
    drive = Drive(tuning=True)
    for _ in range(50):
      drive.step(0.0, should_stop=True, enabled=False)
    msgs = []
    for _ in range(30):
      msg = drive.step(0.0, should_stop=True)
      if msg is not None:
        msgs.append(msg)
    # at the first 20 Hz update that sees the stopping state
    assert all(m['StopReq'] for m in msgs[5:])
    assert all(-0.05 <= m['aReqValue'] <= 0.0 for m in msgs)
    assert all(m['aReqValue'] == 0.0 for m in msgs if m['StopReq'])

  @pytest.mark.parametrize("radar", [True, False])
  @pytest.mark.parametrize("v0, a0", [(1.0, 3.0), (2.0, 3.5)])
  def test_emergency_stop_not_eased(self, v0, a0, radar):
    # the planner braking harder than EASE_MAX_ENTRY_DECEL: no easing, sunnypilot's behaviour (longcontrol's request)
    drive = run_stop(v0, a0, True, radar=radar)
    assert not drive.controller.long_tuning.easing.active
    today = run_stop(v0, a0, False, radar=radar)
    assert drive.plant.s <= today.plant.s + 0.01
    stop = [m for m in drive.msgs if m.frame >= 100]
    for m in stop:
      if m.v > 0.0:
        assert m.msg['aReqValue'] <= -a0 + 0.011

  def test_easing_robust_to_aego_noise(self):
    rng = np.random.default_rng(0)
    for v0, a0 in ((1.0, 0.5), (1.5, 1.0), (2.0, 1.5)):
      today = run_stop(v0, a0, False).plant
      for _ in range(3):
        tuned = run_stop(v0, a0, True, a_ego_noise=lambda: rng.normal(0.0, 0.15)).plant
        assert tuned.s - today.s <= extra_distance_bound(v0, a0)
        assert tuned.stop_decel <= 0.6

  @pytest.mark.parametrize("radar", [True, False])
  @pytest.mark.parametrize("push", [0.2, 0.3, 0.5])
  def test_stops_despite_push(self, push, radar):
    # a push the car does not cancel (downhill, creep, regen fading): the eased request alone (0.3 m/s^2, then 0 once
    # StopReq is set) would leave the car crawling; the shortfall is added back and 0 m/s^2 waits for a real standstill
    for v0, a0 in ((1.0, 0.5), (1.5, 1.0), (2.0, 1.0), (1.0, 1.0)):
      today = run_stop(v0, a0, False, push=push)
      drive = run_stop(v0, a0, True, push=push, radar=radar)
      tuned = drive.plant
      print(f"push {push} v0 {v0} a0 {a0}: today stops in {today.plant.t_stop:.2f} s after {today.plant.s:.3f} m at " +
            f"{today.plant.stop_decel:.2f} m/s^2, tuned in {tuned.t_stop:.2f} s after {tuned.s:.3f} m at {tuned.stop_decel:.2f} m/s^2")
      assert tuned.t_stop <= 3.0
      assert tuned.s - today.plant.s <= 0.25
      assert tuned.stop_decel <= 0.6
      # and it stays stopped, in sunnypilot's hold
      assert tuned.v == 0.0 and drive.msgs[-1].msg['StopReq'] and drive.msgs[-1].msg['aReqValue'] == 0.0
      assert not any(m.v > 0.0 for m in drive.msgs if m.frame >= 100 + tuned.t_stop / DT_CTRL + 1)

  def test_standstill_jerk_limits_like_sunnypilot(self):
    # in the hold at standstill, sunnypilot computes its lookahead jerk towards longcontrol's ramp to stopAccel
    # (JerkLowerLimit 4 = its jerk limit once the ramp is there), not towards the 0 m/s^2 it sends
    drive = run_stop(1.5, 1.0, True)
    last = drive.msgs[-1].msg
    assert last['StopReq'] and last['aReqValue'] == 0.0 and drive.accel == pytest.approx(-2.0)
    assert last['JerkLowerLimit'] == pytest.approx(lt.TUNING_CONFIGS["DEFAULT"].jerk_limits)
    assert last['JerkUpperLimit'] == pytest.approx(lt.MIN_JERK)

  def test_today_stop_distance(self):
    # the closed form of today's ramp agrees with today's path on the crude plant
    for v0 in STOP_SPEEDS:
      for a0 in STOP_DECELS:
        today = run_stop(v0, a0, False).plant
        # a pure 0.5 s delay instead of the dead time and lag: a few cm long at most
        assert lt.today_stop_distance(v0, a0, 0.8, 2.0) == pytest.approx(today.s, abs=0.03, rel=0.06), (v0, a0)

  def test_release_profile(self):
    # releasing release_decel(v) at EASE_RELEASE_JERK reaches EASE_END_DECEL exactly at standstill
    for v in (0.2, 0.5, 1.0, 2.0):
      d = lt.release_decel(v)
      t = (d - lt.EASE_END_DECEL) / lt.EASE_RELEASE_JERK
      assert (d + lt.EASE_END_DECEL) / 2 * t == pytest.approx(v)
    easing = StopEasing()
    assert not easing.start(1.0, -3.0, 3.0, -2.0, 0.8, -3.0)
    assert easing.start(1.0, -1.0, 1.0, -2.0, 0.8, -1.0)


# *** cruise smoothness (synthetic planner output) ***

def planner_noise(seed, sigma, n=3000):
  # white noise on top of a slow following oscillation, the planner's output changing at 20 Hz. Much rougher than the
  # real planner's output (see TestClosedLoop): a stress test of the smoothing, not a measure of it in real driving
  rng = np.random.default_rng(seed)
  out, current = [], 0.0
  for i in range(n):
    if i % 5 == 0:
      current = 0.3 * math.sin(2 * math.pi * i * DT_CTRL / 8) + rng.normal(0.0, sigma)
    out.append(current)
  return out


def planner_set_speed(n=3000):
  # set speed up, then down: the planner's accel ramps, at 20 Hz
  out = []
  for i in range(n):
    t = (i // 5) * 0.05
    if 2 <= t < 8:
      a = min(1.0, 1.5 * (t - 2)) * (1 - max(0.0, t - 7))
    elif 12 <= t < 20:
      a = -min(0.8, 1.0 * (t - 12)) * (1 - max(0.0, t - 19))
    else:
      a = 0.0
    out.append(a)
  return out


def rms_jerk(sequence, tuning, v=20.0):
  _, can, car_req, _ = open_loop(sequence, tuning, v)
  return [float(np.sqrt(np.mean((np.diff(x[50:]) / (2 * DT_CTRL)) ** 2))) for x in (can, car_req)]


class TestCruiseSmoothness:
  @pytest.mark.parametrize("name, sequence", [
    ("synthetic planner noise 0.05", planner_noise(0, 0.05)),
    ("synthetic planner noise 0.1", planner_noise(1, 0.1)),
    ("synthetic planner noise 0.2", planner_noise(2, 0.2)),
    ("set speed changes", planner_set_speed()),
  ])
  def test_rms_jerk_lower(self, name, sequence):
    today = rms_jerk(sequence, False)
    tuned = rms_jerk(sequence, True)
    print(f"{name}: RMS jerk of the request today {today[0]:.2f} m/s^3 (in the car {today[1]:.2f}), tuned {tuned[0]:.2f} ({tuned[1]:.2f})")
    assert tuned[0] < today[0] and tuned[1] < today[1]
    if "noise" in name:
      assert tuned[0] < 0.75 * today[0]


# *** closed loop through the real planner ***

def lead_profile(x0, v0, segments):
  """The lead's position and speed at 100 Hz from segments of (duration, accel); its speed stays >= 0."""
  xs, vs = [x0], [v0]
  x, v = x0, v0
  for duration, accel in segments:
    for _ in range(round(duration / DT_CTRL)):
      v_next = max(v + accel * DT_CTRL, 0.0)
      x += (v + v_next) / 2 * DT_CTRL
      v = v_next
      xs.append(x)
      vs.append(v)
  return np.array(xs), np.array(vs)


class PlannerDrive(Drive):
  """The real LongitudinalPlanner (long MPC, should_stop) at 20 Hz on vEgo/aEgo from CarState's speed Kalman filter, a
  lead tracked by radard's Kalman filter (optional radar speed noise), into the real LongControl and CarController,
  against the Plant. Chill mode, standard personality."""
  def __init__(self, tuning, v0, lead=None, v_cruise=30.0, vlead_noise=0.0, seed=0):
    CP = make_CP()
    toggles = make_toggles(CP, tuning, human_acceleration=True, longitudinalActuatorDelay=CP.longitudinalActuatorDelay,
                           curve_speed_controller=False, human_following=False, old_long_api=False, taco_tune=False, model="",
                           lead_detection_probability=0.5)
    super().__init__(CP=CP, toggles=toggles, plant=Plant(v0))
    self.planner = LongitudinalPlanner(CP, init_v=v0)
    A, C = [[1.0, DT_CTRL], [0.0, 1.0]], [[1.0, 0.0]]
    K = get_kalman_gain(DT_CTRL, np.array(A), np.array(C), np.array([[0.0, 0.0], [0.0, 100.0]]), 0.3)
    self.kf = KF1D(x0=[[v0], [0.0]], A=A, C=C[0], K=K)
    self.lead, self.v_cruise = lead, v_cruise
    self.vlead_noise, self.rng = vlead_noise, np.random.default_rng(seed)
    self.track, self.kparams = None, KalmanParams(DT_MDL)
    self.a_target, self.should_stop = 0.0, False
    self.pitch = None  # CC.orientationNED's pitch (None: not set, e.g. locationd not running)
    self.n = 0
    self.log = {k: [] for k in ("v", "a", "a_target", "req", "gap", "lcs")}

  def gap(self):
    if self.lead is None:
      return None
    return float(self.lead[0][min(self.n, len(self.lead[0]) - 1)] - self.plant.s)

  def radar_state(self, v_ego):
    lead = log.RadarState.LeadData.new_message()
    gap = self.gap()
    if gap is not None and gap < 150:
      v_lead = float(self.lead[1][min(self.n, len(self.lead[1]) - 1)])
      v_meas = v_lead + (self.rng.normal(0.0, self.vlead_noise) if self.vlead_noise else 0.0)
      if self.track is None:
        self.track = Track(0, v_meas, self.kparams)
      self.track.update(gap, 0.0, v_meas - v_ego, v_meas, True)
      lead.dRel, lead.vRel, lead.vLead = gap, float(v_meas - v_ego), float(v_meas)
      lead.vLeadK, lead.aLeadK, lead.aLeadTau = float(self.track.vLeadK), float(self.track.aLeadK), float(self.track.aLeadTau.x)
      lead.modelProb, lead.status = 1.0, True
    radar_state = log.RadarState.new_message()
    radar_state.leadOne = lead
    radar_state.leadTwo = lead
    return radar_state

  def plan(self, v_ego, a_ego):
    personality = log.LongitudinalPersonality.standard
    controls_state = log.ControlsState.new_message(longControlState=self.LoC.long_control_state, vCruise=float(self.v_cruise * 3.6),
                                                   experimentalMode=False, personality=personality)
    car_state = car.CarState.new_message(vEgo=float(v_ego), aEgo=float(a_ego), standstill=bool(v_ego < 0.01))
    car_control = car.CarControl.new_message(orientationNED=[0.0, 0.0, 0.0])
    model = log.ModelDataV2.new_message()
    T = np.array(ModelConstants.T_IDXS)
    model.position.x = [float(x) for x in (v_ego + 0.5) * T]
    model.velocity.x = [float(v_ego + 0.5)] * len(T)
    model.acceleration.x = [0.0] * len(T)
    model.meta.disengagePredictions.gasPressProbs = [1.0] * 6
    model.init('leadsV3', 2)
    frogpilot_plan = custom.FrogPilotPlan.new_message(accelerationJerk=A_CHANGE_COST * get_jerk_factor(personality), dangerJerk=DANGER_ZONE_COST,
                                                      maxAcceleration=get_max_accel(v_ego), minAcceleration=CRUISE_MIN_ACCEL,
                                                      speedJerk=J_EGO_COST * get_jerk_factor(personality), tFollow=get_T_FOLLOW(personality),
                                                      vCruise=min(self.v_cruise * 3.6, V_CRUISE_MAX) * CV.KPH_TO_MS)
    radar_state = self.radar_state(v_ego)
    sm = {'radarState': radar_state, 'carState': car_state, 'carControl': car_control, 'controlsState': controls_state,
          'modelV2': model, 'frogpilotCarState': custom.FrogPilotCarState.new_message(), 'frogpilotPlan': frogpilot_plan,
          'liveParameters': log.LiveParametersData.new_message()}
    self.planner.update(sm, True, False, self.toggles)
    self.a_target, self.should_stop = float(self.planner.output_a_target), bool(self.planner.output_should_stop)
    # controlsd: where the planner is heading, from its published plan and the lead
    plan = log.LongitudinalPlan.new_message(speeds=[float(v) for v in self.planner.v_desired_trajectory])
    self.intent = lt.stop_intent(plan, radar_state.leadOne)

  def run(self, seconds):
    for _ in range(round(seconds / DT_CTRL)):
      v_ego, a_ego = self.kf.update(self.plant.v)
      v_ego = max(float(v_ego), 0.0)
      if self.n % 5 == 0:
        self.plan(v_ego, float(a_ego))
      gap = self.gap()
      self.log["lcs"].append(int(self.LoC.long_control_state))
      self.step(self.a_target, self.should_stop, v=v_ego, a=float(a_ego), pitch=self.pitch)
      self.log["v"].append(self.plant.v)
      self.log["a"].append(self.plant.a)
      self.log["a_target"].append(self.a_target)
      self.log["req"].append(self.msgs[-1].msg['aReqValue'] if self.msgs else 0.0)
      self.log["gap"].append(gap)
      self.n += 1
    return {k: np.array(x, dtype=float) for k, x in self.log.items()}


def first_below(signal, threshold):
  idx = np.where(signal < threshold)[0]
  return idx[0] * DT_CTRL if len(idx) else math.inf


def stop_metrics(log, i0=0):
  """From i0 to the first standstill: time, gap and decel at standstill, the most acceleration after the hardest braking
  (re-acceleration before the stop), and how much more the request braked than the planner outside the stopping state."""
  i_stop = i0 + int(np.argmax(log["v"][i0:] <= 0.0))
  assert log["v"][i_stop] == 0.0
  a = log["a"][i0:i_stop + 1]
  pid = log["lcs"][i0:i_stop + 1] == int(LongCtrlState.pid)
  return dict(t_stop=(i_stop - i0) * DT_CTRL, gap=log["gap"][i_stop], decel_at_stop=-log["a"][i_stop],
              re_accel=float(a[int(np.argmin(a)):].max()), overbrake=float(np.max((log["a_target"] - log["req"])[i0:i_stop + 1][pid])),
              onset_1=first_below(log["a"][i0:], -1.0), onset_15=first_below(log["a"][i0:], -1.5))


class TestClosedLoop:
  """The real planner's output is smooth: these check what the tuning does to real driving, against today."""

  def test_lead_brakes_then_stops(self):
    # a 15 m/s lead brakes at 3 m/s^2 for 2.5 s, then at 1 m/s^2 to a stop: the planner releases a firm braking, then stops
    m = {}
    for tuning in (False, True):
      drive = PlannerDrive(tuning, 15.0, lead_profile(28.0, 15.0, [(8.0, 0.0), (2.5, -3.0), (40.0, -1.0)]), v_cruise=20.0)
      m[tuning] = stop_metrics(drive.run(30.0), int(8.0 / DT_CTRL))
    today, tuned = m[False], m[True]
    print(f"\ntoday {today}\ntuned {tuned}")
    # the release follows the planner: no more over-braking, no re-acceleration before the stop
    assert tuned['overbrake'] <= today['overbrake'] + 0.05
    assert tuned['re_accel'] <= today['re_accel'] + 0.05
    assert tuned['t_stop'] <= today['t_stop'] + 0.75
    assert tuned['gap'] >= today['gap'] - 0.1
    assert tuned['decel_at_stop'] <= 0.6 < today['decel_at_stop']

  @pytest.mark.parametrize("v0, dist", [(10.0, 50.0), (15.0, 80.0), (20.0, 120.0)])
  def test_stopped_lead(self, v0, dist):
    # approaching stopped traffic: braking builds as early as today and the car stops (softly) as far from the lead
    m = {}
    for tuning in (False, True):
      drive = PlannerDrive(tuning, v0, lead_profile(dist, 0.0, [(30.0, 0.0)]), v_cruise=v0)
      m[tuning] = stop_metrics(drive.run(25.0))
    today, tuned = m[False], m[True]
    print(f"\ntoday {today}\ntuned {tuned}")
    assert tuned['onset_1'] <= today['onset_1'] + 0.05 and tuned['onset_15'] <= today['onset_15'] + 0.05
    assert tuned['gap'] >= today['gap'] - 0.1
    assert tuned['decel_at_stop'] <= 0.6 < today['decel_at_stop']

  @pytest.mark.parametrize("v1, decel", [(12.0, -2.0), (5.0, -2.5)])
  def test_lead_slows_down(self, v1, decel):
    # the lead slows from 25 m/s, then keeps its speed: no extra speed undershoot or re-acceleration against today
    m = {}
    for tuning in (False, True):
      drive = PlannerDrive(tuning, 25.0, lead_profile(42.0, 25.0, [(5.0, 0.0), ((v1 - 25.0) / decel, decel), (30.0, 0.0)]), v_cruise=28.0)
      log = drive.run(30.0)
      v = log["v"][500:]
      i_min = int(np.argmin(v))
      m[tuning] = (float(v.min()), float(log["a"][500:][i_min:].max()))
    print(f"\nv_min, re-acceleration: today {m[False]}, tuned {m[True]}")
    assert m[True][0] >= m[False][0] - 0.1
    assert m[True][1] <= m[False][1] + 0.05

  def test_noisy_following(self):
    # radar speed noise on a steady lead, through radard's filter and the MPC: about as smooth as today, no bias
    rms, bias = {}, {}
    for tuning in (False, True):
      drive = PlannerDrive(tuning, 20.0, lead_profile(35.0, 20.0, [(35.0, 0.0)]), v_cruise=25.0, vlead_noise=0.3, seed=1)
      log = drive.run(30.0)
      rms[tuning] = float(np.sqrt(np.mean((np.diff(log["a"][500:]) / DT_CTRL) ** 2)))
      bias[tuning] = float(np.mean(log["req"][500:] - log["a_target"][500:]))
    print(f"\nRMS jerk in the car today {rms[False]:.4f} tuned {rms[True]:.4f} m/s^3; mean(request - planner) today {bias[False]:+.4f} " +
          f"tuned {bias[True]:+.4f}")
    assert rms[True] <= rms[False] * 1.05 + 1e-3
    assert abs(bias[True]) <= 0.02


# *** follow-up: braking the car does not deliver, standstill chatter, the eased stop whatever vEgoStopping ***

def route_gain(v, decel):
  """A delivered fraction of the braking asked for that changes with speed and braking: 0.67 near standstill, ~0.88 at
  3-15 m/s, falling to 0.78 in hard braking above 20 m/s."""
  low = float(np.interp(v, [0.0, 0.5, 1.5, 3.0, 10.0, 20.0], [0.67, 0.72, 0.88, 0.90, 0.88, 0.87]))
  high = float(np.interp(decel, [0.3, 1.0, 1.5, 2.0, 3.0], [0.86, 0.86, 0.84, 0.80, 0.78]))
  return float(np.interp(v, [15.0, 20.0], [low, min(low, high)]))


class GainPlant(Plant):
  """The Plant, delivering only gain of the braking (gain: a constant, or a function of speed and braking)."""
  def __init__(self, v=0.0, a=0.0, dead=0.2, tau=0.3, push=0.0, gain=1.0):
    self.gain = gain
    super().__init__(v, a, dead, tau, push)

  def g(self, a_ctrl):
    if a_ctrl >= 0.0:
      return 1.0
    return self.gain(self.v, -a_ctrl) if callable(self.gain) else self.gain

  def delivered(self, a_ctrl):
    return self.g(a_ctrl) * a_ctrl

  def hold(self, v, a):
    super().hold(v, a)
    a_ctrl = a - self.push
    if a_ctrl < 0.0:
      a_ctrl /= self.g(a_ctrl)
    self.a_ctrl = self.req = self.car_req = a_ctrl
    self.buf = [a_ctrl] * len(self.buf)


LAG = dict(dead=0.2, tau=0.3)
FAST = dict(dead=0.1, tau=0.2)  # 0.1 s dead time + 0.2 s lag
GAIN_PLANTS = {
  "0.85": dict(gain=0.85, **LAG),
  "speed": dict(gain=route_gain, **LAG),
  "0.85 fast": dict(gain=0.85, **FAST),
  "speed fast": dict(gain=route_gain, **FAST),
}


def no_brake_compensation(mp):
  mp.setattr(lt, "BRAKE_GAIN_MAX", 1.0)


def planner_stop(tuning, v0, dist, plant=None, v_stopping=None, seconds=25.0, lead=None, **toggles):
  """PlannerDrive towards stopped traffic (or lead) on a GainPlant; returns stop_metrics (plus the peak deceleration in
  the last second before standstill and the time from 1 m/s to standstill), the log and the drive."""
  drive = PlannerDrive(tuning, v0, lead if lead is not None else lead_profile(dist, 0.0, [(30.0, 0.0)]), v_cruise=v0)
  drive.plant = GainPlant(v0, **(plant if plant is not None else LAG))
  if v_stopping is not None:
    drive.toggles.vEgoStopping = v_stopping
  for name, value in toggles.items():
    setattr(drive.toggles, name, value)
  log = drive.run(seconds)
  m = stop_metrics(log)
  i_stop = int(np.argmax(log["v"] <= 0.0))
  m["peak_last_1s"] = float(-log["a"][max(i_stop - 100, 0):i_stop + 1].min())
  m["t_from_1ms"] = (i_stop - int(np.argmax(log["v"] < 1.0))) * DT_CTRL
  return m, log, drive


class TestBrakeCompensation:
  @pytest.mark.parametrize("v0, dist", [(10.0, 50.0), (15.0, 80.0), (20.0, 120.0)])
  def test_stop_gap_restored(self, monkeypatch, v0, dist):
    # stopped traffic ahead and a car that delivers less braking than asked for: the stop ends within 0.5 m of where it
    # does with a car that delivers all of it (same lag), starts braking as early and ends as softly
    reference = {lag: planner_stop(True, v0, dist, dict(gain=1.0, **kw))[0]['gap'] for lag, kw in (("lag", LAG), ("fast", FAST))}
    print(f"\n{v0} m/s, gain 1.0: gap {reference['lag']:.2f} m (0.1+0.2 s lag {reference['fast']:.2f} m)")
    for name, plant in GAIN_PLANTS.items():
      tuned = planner_stop(True, v0, dist, plant)[0]
      today = planner_stop(False, v0, dist, plant)[0]
      with monkeypatch.context() as mp:
        no_brake_compensation(mp)
        uncorrected = planner_stop(True, v0, dist, plant)[0]
      ref = reference["fast" if "fast" in name else "lag"]
      print(f"{name:10s}: gap today {today['gap']:5.2f} uncorrected {uncorrected['gap']:5.2f} corrected {tuned['gap']:5.2f} m; " +
            f"decel at standstill {today['decel_at_stop']:.2f} / {uncorrected['decel_at_stop']:.2f} / {tuned['decel_at_stop']:.2f}; " +
            f"onset 1 m/s^2 {uncorrected['onset_1']:.2f} / {tuned['onset_1']:.2f} s, 1.5 m/s^2 {uncorrected['onset_15']:.2f} / {tuned['onset_15']:.2f} s; " +
            f"peak last 1 s {uncorrected['peak_last_1s']:.2f} / {tuned['peak_last_1s']:.2f}")
      assert tuned['gap'] >= ref - 0.55, name
      assert tuned['gap'] >= uncorrected['gap'] + 1.5, name
      assert tuned['onset_1'] <= uncorrected['onset_1'] + 0.05 and tuned['onset_15'] <= uncorrected['onset_15'] + 0.05, name
      assert tuned['re_accel'] <= max(uncorrected['re_accel'], 0.0) + 0.05, name  # no re-acceleration before the stop
      assert tuned['decel_at_stop'] <= 0.6 and tuned['peak_last_1s'] <= uncorrected['peak_last_1s'] + 0.05, name

  def test_hard_braking_shortfall_capped(self, monkeypatch):
    # 0.78 delivered: the correction would need more than BRAKE_EXTRA_MAX in hard braking, so the stop is only partly
    # restored, but no longer ends at (or past) the lead
    plant = dict(gain=0.78, **LAG)
    for v0, dist in ((10.0, 50.0), (20.0, 120.0)):
      tuned = planner_stop(True, v0, dist, plant)[0]
      with monkeypatch.context() as mp:
        no_brake_compensation(mp)
        uncorrected = planner_stop(True, v0, dist, plant)[0]
      print(f"0.78 at {v0} m/s: gap uncorrected {uncorrected['gap']:.2f} corrected {tuned['gap']:.2f} m")
      assert tuned['gap'] >= 2.5 and tuned['gap'] >= uncorrected['gap'] + 3.0

  def test_full_delivery_unchanged(self, monkeypatch):
    # a car that delivers what it is asked for: nothing is learnt, the requests are (practically) today's tuning
    drive = planner_stop(True, 15.0, 80.0)[2]
    with monkeypatch.context() as mp:
      no_brake_compensation(mp)
      reference = planner_stop(True, 15.0, 80.0)[2]
    requests = np.array([m.msg['aReqValue'] for m in drive.msgs])
    expected = np.array([m.msg['aReqValue'] for m in reference.msgs])
    assert drive.controller.long_tuning.brakes.gain <= 1.01
    assert np.max(np.abs(requests - expected)) <= 0.02

  def test_bounds(self):
    # a car with very weak brakes: never more than BRAKE_EXTRA_MAX (or BRAKE_GAIN_MAX times) the braking of the command,
    # never less braking than it, nothing added to positive accelerations, within panda's limits
    drive = Drive(v=10.0, plant=GainPlant(10.0, gain=0.5))
    tuning = drive.controller.long_tuning
    sequence = [-0.2] * 100 + [-1.0] * 300 + [-2.5] * 300 + [-3.5] * 100 + [-0.6] * 200 + [-0.05] * 100 + [0.8] * 100
    gains = []
    for a_target in sequence:
      msg = drive.step(a_target, v=10.0)
      drive.plant.v = 10.0
      actual, sent = tuning.actual_accel, tuning.sent_accel
      assert sent <= actual + 1e-9
      assert sent >= min(actual, max(actual - lt.BRAKE_EXTRA_MAX, actual * lt.BRAKE_GAIN_MAX, ACCEL_MIN)) - 1e-9
      if actual >= -lt.BRAKE_FADE[0]:
        assert sent == actual
      if msg is not None:
        assert ACCEL_MIN <= msg['aReqValue'] <= ACCEL_MAX
      gains.append(tuning.brakes.gain)
    assert max(gains) == pytest.approx(lt.BRAKE_GAIN_MAX)

  def test_nothing_added_for_hard_braking_at_a_crawl(self):
    brakes = lt.BrakeCompensation()
    brakes.trim = 0.25
    assert brakes.gain == pytest.approx(1.25)

    def full(accel):
      return max(accel * (1.0 + 0.25 * np.interp(-accel, lt.BRAKE_FADE, [0.0, 1.0])), accel - lt.BRAKE_EXTRA_MAX, ACCEL_MIN)

    # route 00000138: radar's low speed override took traffic crossing ahead as the lead, the planner asked -3.05 at
    # 1.1 m/s and -3.5 was sent. Now the command as is
    assert brakes.correct(-3.05, 1.1) == pytest.approx(-3.05)
    # all of it as before for hard braking at speed, and for ordinary braking at a crawl (stopping's StopAccel included)
    for v in (3.0, 10.0, 25.0):
      for accel in np.linspace(-3.5, -0.1, 35):
        assert brakes.correct(accel, v) == pytest.approx(full(accel))
    for accel in np.linspace(-2.0, -0.1, 20):
      assert brakes.correct(accel, 0.5) == pytest.approx(full(accel))
    # in between, never more than before, never less braking than the command
    for v in np.linspace(0.0, 4.0, 41):
      for accel in np.linspace(-3.5, -0.1, 35):
        assert full(accel) - 1e-9 <= brakes.correct(accel, v) <= accel + 1e-9

  def test_reset(self):
    # disengage, gas override (brake press disengages) and switching the toggle drop what was learnt
    def learnt():
      drive = Drive(v=10.0, plant=GainPlant(10.0, gain=0.8))
      for _ in range(400):
        drive.step(-1.5, v=10.0)
        drive.plant.v = 10.0
      assert drive.controller.long_tuning.brakes.gain >= 1.15
      return drive

    for how in ("disengage", "override", "toggle"):
      drive = learnt()
      tuning = drive.controller.long_tuning
      if how == "toggle":
        drive.toggles.hyundai_long_tuning = False
        drive.step(-1.5, v=10.0)
        drive.toggles.hyundai_long_tuning = True
      else:
        drive.step(-1.5, v=10.0, enabled=how != "disengage", override=how == "override")
      drive.step(-1.5, v=10.0)
      assert tuning.brakes.gain == 1.0 and tuning.brakes.trim == 0.0 and tuning.brakes.delivered == 1.0, how
      assert tuning.sent_accel == tuning.actual_accel, how

  def test_frozen_at_low_speed_and_in_the_hold(self):
    # learnt in steady braking at speed, then the car brakes to a stop: nothing changes below BRAKE_TRIM_SPEED or in the
    # hold at standstill, and nothing is added there
    drive = Drive(v=12.0, plant=GainPlant(12.0, gain=0.8))
    tuning = drive.controller.long_tuning
    for _ in range(300):
      drive.step(-1.5, v=12.0)
      drive.plant.hold(12.0, -1.2)
    gains, holds = [], []
    for _ in range(2000):
      v = drive.plant.v
      drive.step(-1.0 if v > 1.0 else -0.6, should_stop=v < 0.6)
      if v < lt.BRAKE_TRIM_SPEED:
        gains.append((tuning.brakes.gain, tuning.brakes.trim, tuning.brakes.delivered))
      if tuning.hold:
        holds.append((tuning.sent_accel, tuning.actual_accel))
    assert gains and all(g == gains[0] for g in gains)
    assert gains[0][0] > 1.1
    assert holds and all(sent == actual for sent, actual in holds)

  def test_cooperates_with_the_eased_stop(self, monkeypatch):
    # the eased stop adds back the braking the car does not deliver (its shortfall term): with the correction it only
    # sees what is left over, so the shortfall is not added twice
    def shortfalls(plant):
      drive = PlannerDrive(True, 15.0, lead_profile(80.0, 0.0, [(30.0, 0.0)]), v_cruise=15.0)
      drive.plant = GainPlant(15.0, **plant)
      out = []
      for _ in range(2000):
        drive.run(DT_CTRL)
        if drive.controller.long_tuning.easing.active and drive.plant.v > 0.0:
          out.append(drive.controller.long_tuning.easing.shortfall)
      return max(out)

    corrected = shortfalls(GAIN_PLANTS["0.85"])
    with monkeypatch.context() as mp:
      no_brake_compensation(mp)
      uncorrected = shortfalls(GAIN_PLANTS["0.85"])
    print(f"\nlargest shortfall in the eased stop: uncorrected {uncorrected:.3f}, corrected {corrected:.3f} m/s^2")
    assert uncorrected >= 0.1 and corrected <= 0.03

  @pytest.mark.parametrize("push", [0.3, 0.9])
  def test_grade_at_cruise(self, monkeypatch, push):
    # downhill at cruise, no lead. Planner braking above BRAKE_LEARN_ACCEL is never corrected (byte-identical); on a
    # steep grade the planner cannot hold the speed with its braking: the correction helps it, without oscillating
    def cruise():
      drive = PlannerDrive(True, 20.0, None, v_cruise=20.0)
      drive.plant = GainPlant(20.0, push=push)
      drive.plant.hold(20.0, 0.0)
      log = drive.run(30.0)
      v, a = log["v"][500:], log["a"][500:]
      return drive, float(np.sqrt(np.mean((v - 20.0) ** 2))), float(np.sqrt(np.mean((np.diff(a) / DT_CTRL) ** 2)))

    drive, err, jerk = cruise()
    with monkeypatch.context() as mp:
      no_brake_compensation(mp)
      reference, err0, jerk0 = cruise()
    print(f"\npush {push}: speed error RMS uncorrected {err0:.2f} corrected {err:.2f} m/s, jerk RMS {jerk0:.3f} / {jerk:.3f} m/s^3")
    if push < 0.5:
      assert [m.raw for m in drive.msgs] == [m.raw for m in reference.msgs]
    assert err <= err0 + 0.01
    # relative: the correction scales the planner's braking (and its small fluctuations) by up to BRAKE_GAIN_MAX, and the
    # trim moves with the error: about 1.5x of a jerk RMS that stays below 0.1 m/s^3
    assert jerk <= 1.6 * jerk0 + 0.01

  @staticmethod
  def grade_pitch(push):
    # CC.orientationNED's pitch (> 0 uphill) of the grade that pushes the car with push m/s^2
    return -math.asin(push / 9.81)

  @pytest.mark.parametrize("pitch", [True, False])
  def test_downhill_then_flat(self, pitch):
    # 15 s of braking down a long downhill (+0.5 m/s^2 the car does not cancel), then braking on the flat. With the pitch
    # (CC.orientationNED) the grade stays out of the delivered fraction: nothing extra is learnt from it, and only the
    # trim helps on the downhill while it lasts. Without it (locationd not running) the grade is learnt as before
    drive = Drive(v=15.0, plant=GainPlant(15.0, gain=1.0))
    tuning = drive.controller.long_tuning

    def phase(frames, a_target, push):
      drive.plant.push = push
      out = []
      for _ in range(frames):
        drive.step(a_target, v=15.0, pitch=self.grade_pitch(push) if pitch else None)
        drive.plant.v = 15.0
        out.append((tuning.sent_accel - tuning.actual_accel, drive.plant.a))
      return np.array(out)

    downhill = phase(1500, -1.0, 0.5)
    learnt = tuning.brakes.learnt_gain
    flat = []
    for _ in range(3):
      phase(1000, 0.0, 0.0)
      flat.append(phase(300, -1.0, 0.0))
    flat = np.concatenate(flat)
    print(f"\npitch {pitch}: learnt on the downhill {learnt:.3f}, extra braking there {-downhill[-1, 0]:.2f}; on the flat " +
          f"extra braking up to {-flat[:, 0].min():.2f}, the car at {flat[:, 1].min():+.2f} m/s^2 for -1.0")
    assert -downhill[-1, 0] >= 0.25  # the trim helps on the downhill
    if pitch:
      assert learnt <= 1.02
      assert -flat[:, 0].min() <= 0.02 and flat[:, 1].min() >= -1.02
    else:
      assert learnt >= 1.2 and -flat[:, 0].min() >= 0.2

  @pytest.mark.parametrize("delivered", [0.88, 1.0])
  def test_learnt_gain_under_grade_and_noise(self, delivered):
    # braking events at 8-20 m/s and -0.6..-2 m/s^2 for 200 s, on a road whose grade changes (+-0.3 m/s^2), aEgo noise
    # 0.1 m/s^2: the learnt gain stays close to 1 / the delivered fraction (the trim, not the learnt gain, follows the
    # grade); what is added never exceeds 0.5 m/s^2, never less braking than the command
    rng = np.random.default_rng(1)
    drive = Drive(v=15.0, plant=GainPlant(15.0, gain=delivered))
    tuning = drive.controller.long_tuning
    learnt, extra = [], []
    frame = 0
    while frame < 20000:
      v = rng.uniform(8.0, 20.0)
      for seconds, a_target in ((rng.uniform(5.0, 10.0), 0.0), (rng.uniform(3.0, 6.0), -rng.uniform(0.6, 2.0))):
        for _ in range(round(seconds / DT_CTRL)):
          push = 0.3 * math.sin(2 * math.pi * frame * DT_CTRL / 60.0)
          drive.plant.push = push
          drive.step(a_target, v=v, a_ego_noise=rng.normal(0.0, 0.1), pitch=self.grade_pitch(push))
          drive.plant.v = v
          frame += 1
          assert tuning.sent_accel <= tuning.actual_accel + 1e-9
          extra.append(tuning.actual_accel - tuning.sent_accel)
          if a_target < 0.0 and frame > 3000:
            learnt.append(tuning.brakes.learnt_gain)
    p5, p95 = np.percentile(learnt, [5, 95])
    print(f"\ndelivered {delivered}: learnt gain p5 {p5:.3f} p95 {p95:.3f} (1 / delivered {1 / delivered:.3f}); extra braking up to {max(extra):.2f}")
    assert 1 / delivered - 0.04 <= p5 and p95 <= 1 / delivered + 0.04
    assert max(extra) <= 0.5 + 1e-6

  def test_added_braking_not_slower_than_the_command(self):
    # a car delivering 0.77 (the correction learnt), then a firm braking step: what is added for the shortfall reaches
    # the car as fast as the command does (JerkLowerLimit stays at today's 5 m/s^3 until the car's own request of it has
    # caught up), not at the 0.5 m/s^3 the command alone would leave once the car's request of it caught up
    for step in (-1.0, -2.0, -3.0):
      drive = Drive(v=20.0, plant=GainPlant(20.0, gain=0.77))
      for _ in range(2000):
        drive.step(-1.5, v=20.0)
        drive.plant.v = 20.0
      for _ in range(300):
        drive.step(0.0, v=20.0)
        drive.plant.v = 20.0
      drive.plant.hold(20.0, 0.0)
      rows = []
      for _ in range(150):
        drive.step(step, v=20.0)
        drive.plant.v = 20.0
        rows.append((drive.msgs[-1].msg['aReqValue'], drive.plant.car_req, drive.msgs[-1].msg['JerkLowerLimit']))
      rows = np.array(rows)
      lagging = np.where(rows[:, 1] > rows[-1, 0] + 0.05)[0]
      caught_up = (lagging[-1] + 1) * DT_CTRL
      print(f"step to {step}: sent {rows[-1, 0]:+.2f}, the car's request within 0.05 m/s^2 of it after {caught_up:.2f} s")
      assert rows[-1, 0] <= step - 0.2  # corrected
      assert caught_up <= -rows[-1, 0] / 5.0 + 0.06  # at 5 m/s^3
      assert np.all(rows[:lagging[-1], 2] >= 5.0)


class StandstillDrive(PlannerDrive):
  """At standstill behind a stopped lead closer than the planner's stop distance, with radar speed noise on it."""
  def __init__(self, tuning, v_stopping, gap=5.0, vlead_noise=0.3, seed=1):
    super().__init__(tuning, 0.0, lead_profile(gap, 0.0, [(40.0, 0.0)]), v_cruise=15.0, vlead_noise=vlead_noise, seed=seed)
    self.toggles.vEgoStopping = v_stopping


class TestStandstill:
  @pytest.mark.parametrize("v_stopping, noise, seed", [(0.05, 0.3, 1), (0.05, 0.3, 2), (0.5, 1.0, 2)])
  def test_no_chatter(self, v_stopping, noise, seed):
    # longcontrol follows the planner's shouldStop frame by frame (nothing latches the stopping state on CAN-FD openpilot
    # longitudinal): radar noise on the stopped lead flips it stopping <-> starting. Today every flip releases StopReq
    # and sends startAccel/longcontrol's ramp; with the tuning the car stays in the hold
    flips, stop_req_flips, requests = {}, {}, {}
    for tuning in (False, True):
      drive = StandstillDrive(tuning, v_stopping, vlead_noise=noise, seed=seed)
      log = drive.run(17.0)
      lcs = log["lcs"][200:]
      msgs = [m.msg for m in drive.msgs[100:]]
      stop_req = np.array([m['StopReq'] for m in msgs])
      flips[tuning] = int(np.sum(lcs[1:] != lcs[:-1]))
      stop_req_flips[tuning] = int(np.sum(stop_req[1:] != stop_req[:-1]))
      requests[tuning] = np.array([m['aReqValue'] for m in msgs])
      if tuning:
        assert drive.plant.s == 0.0 and all(stop_req)
    print(f"\nvEgoStopping {v_stopping}: longcontrol flips {flips[True]}, StopReq flips today {stop_req_flips[False]} tuned " +
          f"{stop_req_flips[True]}, aReqValue today {requests[False].min():+.2f}..{requests[False].max():+.2f} tuned " +
          f"{requests[True].min():+.2f}..{requests[True].max():+.2f}")
    assert flips[True] >= 10 and stop_req_flips[False] >= 10
    assert stop_req_flips[True] == 0 and np.all(requests[True] == 0.0)

  def test_genuine_start_not_delayed(self, monkeypatch):
    # a genuine start goes at most 0.16 s (START_CONFIRM_TIME, here aligned with the 20 Hz updates: 0.14 s) later than
    # without the confirmation, still sooner than today
    def start_time(drive):
      speeds = stop_and_go(drive)["go"]
      return int(np.argmax(np.array(speeds) > 0.01)) * DT_CTRL

    tuned = start_time(Drive())
    today = start_time(Drive(tuning=False))
    with monkeypatch.context() as mp:
      mp.setattr(lt, "START_CONFIRM_FRAMES", 0)
      unconfirmed = start_time(Drive())
    print(f"\nthe car moves {today:.2f} s (today), {unconfirmed:.2f} s (unconfirmed), {tuned:.2f} s (tuned) after the planner goes")
    assert tuned - unconfirmed <= 0.17 and tuned <= today

  @pytest.mark.parametrize("radar", [True, False])
  def test_flips_keep_stop_req_timing_and_hold(self, radar):
    # shouldStop flipping off for 1-2 planner cycles during the stop and at standstill: StopReq comes when it would
    # without the flips, the eased stop goes on, and the hold at standstill stays
    def stop(flips):
      drive = Drive(radar=radar, plant=Plant(1.5, -1.0))
      for _ in range(100):
        drive.step(-1.0, v=1.5)
        drive.plant.hold(1.5, -1.0)
      targets = []
      for i in range(800):
        should_stop = not (flips and i % 60 in range(30, 30 + 5 * (1 + i // 60 % 2)))
        drive.step(-1.0 if should_stop else 0.5, should_stop=should_stop)
        if drive.controller.long_tuning.easing.active:
          targets.append(drive.controller.long_tuning.easing.target_distance)
      return drive, targets

    clean, _ = stop(False)
    flipped, targets = stop(True)
    first = [next(m.frame for m in d.msgs if m.msg['StopReq']) for d in (clean, flipped)]
    assert first[0] == first[1]
    assert len(set(targets)) == 1  # never restarted
    after = [m for m in flipped.msgs if m.frame >= first[1]]
    assert all(m.msg['StopReq'] for m in after)
    assert all(m.msg['aReqValue'] <= 0.0 for m in after)
    assert flipped.plant.s == pytest.approx(clean.plant.s, abs=0.01) and flipped.plant.v == 0.0

  @staticmethod
  def held(phase=0, intent=0.0):
    # standing in the hold (StopReq, 0 m/s^2) behind something, the 20 Hz updates at the given phase
    drive = Drive(plant=Plant(0.0))
    drive.intent = intent
    for _ in range(200 + phase):
      drive.step(-0.5, should_stop=True)
    assert drive.msgs[-1].msg['StopReq'] and drive.controller.long_tuning.hold
    return drive

  @pytest.mark.parametrize("phase", range(5))
  def test_start_confirmed_after_16_frames(self, phase):
    # longcontrol out of the stopping state for 3 planner cycles (15 frames) is a flip: the tuning stays in the stopping
    # state (StopReq, the hold); a 16th frame confirms the start, whatever the phase of the 20 Hz updates
    for frames in (15, 16):
      drive = self.held(phase)
      tuning = drive.controller.long_tuning
      n_held = len(drive.msgs)
      states = []  # (longcontrol's state in carControl, the tuning's)
      for i in range(frames + 100):
        lcs = drive.LoC.long_control_state  # what this frame's carControl carries (see Drive.step)
        drive.step(1.0, should_stop=i >= frames)
        states.append((lcs, tuning.lcs_frame_last))
      out = [i for i, (lcs, _) in enumerate(states) if lcs != LongCtrlState.stopping]
      assert len(out) == frames and out[-1] - out[0] == frames - 1  # one run of that many frames
      confirmed = [i for i, (_, state) in enumerate(states) if state != LongCtrlState.stopping]
      if frames == 15:
        assert confirmed == []
        assert all(m.msg['StopReq'] and m.msg['aReqValue'] == 0.0 for m in drive.msgs[n_held:])
        assert drive.plant.s == 0.0
      else:
        assert confirmed == [out[-1]]  # the 16th frame
        assert drive.msgs[-1].msg['StopReq']  # stopped again at once: the planner is not heading on (intent 0)

  @pytest.mark.parametrize("phase", range(5))
  def test_stop_flip_after_confirmed_start(self, phase):
    # set off (the start confirmed), then the planner flips back to stopping for 1-3 cycles while it is heading on (a
    # slow departure, CC.actuators.speed above START_INTENT): the start goes on; a stop that lasts counts, and so does
    # any flip when the planner is not heading on
    def depart(intent, stop_frames):
      drive = self.held(phase, intent=intent)
      for _ in range(30):
        drive.step(0.5)
      n_msgs = len(drive.msgs)
      assert not drive.msgs[-1].msg['StopReq']
      for _ in range(stop_frames):
        drive.step(-0.01, should_stop=True)
      for _ in range(100):
        drive.step(0.5)
      return drive, drive.msgs[n_msgs:]

    for stop_frames in (5, 10, 15):
      drive, msgs = depart(1.0, stop_frames)
      assert not any(m.msg['StopReq'] for m in msgs), stop_frames
      assert drive.plant.v > 0.05
      drive, msgs = depart(0.0, stop_frames)
      assert any(m.msg['StopReq'] for m in msgs), stop_frames
    drive, msgs = depart(1.0, 30)
    assert any(m.msg['StopReq'] for m in msgs)

  def test_start_debounce_ends_once_moving(self):
    drive = self.held(intent=1.0)
    tuning = drive.controller.long_tuning
    for _ in range(30):
      drive.step(0.5)
    assert tuning.setting_off
    while drive.plant.v <= 1.05:
      drive.step(1.0)
    drive.step(1.0)
    assert not tuning.setting_off
    drive.step(-0.5, should_stop=True)
    drive.step(-0.5, should_stop=True)  # the first frame of the stopping state in carControl
    assert tuning.lcs_frame_last == LongCtrlState.stopping

  @pytest.mark.parametrize("seed", [1, 2])
  @pytest.mark.parametrize("lead", ["accelerates 0.3", "crawls 0.6"])
  def test_slow_noisy_departure(self, monkeypatch, lead, seed):
    # at standstill behind a lead that sets off slowly, radar noise on it, vEgoStopping 0.5: the planner flickers
    # between stopping and starting for seconds. Today StopReq follows every flip; with the tuning it is released once,
    # and a flip back no longer stops the car again once the start is confirmed
    def depart(tuning, debounce=True):
      t0 = 6.0
      segments = [(t0, 0.0), (10.0, 0.3), (30.0, 0.0)] if lead == "accelerates 0.3" else [(t0, 0.0), (0.05, 12.0), (30.0, 0.0)]
      drive = PlannerDrive(tuning, 0.0, lead_profile(5.0, 0.0, segments), v_cruise=15.0, vlead_noise=0.3, seed=seed)
      drive.toggles.vEgoStopping = 0.5
      with monkeypatch.context() as mp:
        if not debounce:
          mp.setattr(lt, "START_SETTLED_SPEED", -1.0)
        log = drive.run(t0 + 8.0)
      i0 = round(t0 / DT_CTRL)
      stop_req = np.array([m.msg['StopReq'] for m in drive.msgs if m.frame >= i0])
      moving = np.where(log["v"][i0:] > 0.1)[0]
      return (moving[0] * DT_CTRL if len(moving) else math.inf), int(np.sum(stop_req[1:] != stop_req[:-1]))

    (today, flips_today), (tuned, flips), (no_debounce, _) = depart(False), depart(True), depart(True, debounce=False)
    print(f"\nlead {lead}, seed {seed}: 0.1 m/s after {today:.2f} s today ({flips_today} StopReq flips), {tuned:.2f} s tuned " +
          f"({flips}), {no_debounce:.2f} s without the start debounce")
    assert flips == 1 and flips_today >= 5
    if lead == "accelerates 0.3":
      assert tuned <= today + 0.2
    else:
      # the first start the planner holds for 4 cycles comes later than today's first pulse: still later than today
      assert tuned <= today + 0.85 and tuned <= no_debounce - 0.25


V_STOPPINGS = [0.05, 0.1, 0.25, 0.5, 1.0]


class TestStopAnticipation:
  @pytest.mark.parametrize("plant", ["1.0", "0.85"])
  @pytest.mark.parametrize("v_stopping", V_STOPPINGS)
  def test_ending_whatever_vego_stopping(self, v_stopping, plant):
    # steady braking, then released to 0.3-0.6 m/s^2 at standstill, whatever vEgoStopping: no long creep to the stop
    # (small vEgoStopping), no hard ramp (large one); the stop never ends much closer than today's, and the MPC keeps
    # its gap
    kw = dict(gain=float(plant), **LAG)
    today, _, _ = planner_stop(False, 15.0, 80.0, kw, v_stopping)
    tuned, _, _ = planner_stop(True, 15.0, 80.0, kw, v_stopping)
    print(f"\nvEgoStopping {v_stopping} gain {plant}: decel at standstill today {today['decel_at_stop']:.2f} tuned " +
          f"{tuned['decel_at_stop']:.2f}, peak in the last 1 s {today['peak_last_1s']:.2f} / {tuned['peak_last_1s']:.2f}, " +
          f"1 m/s to standstill {today['t_from_1ms']:.2f} / {tuned['t_from_1ms']:.2f} s, gap {today['gap']:.2f} / " +
          f"{tuned['gap']:.2f} m (extra distance {today['gap'] - tuned['gap']:+.2f} m)")
    assert 0.3 <= tuned['decel_at_stop'] <= 0.6
    assert tuned['peak_last_1s'] <= 0.95
    assert tuned['t_from_1ms'] <= 2.0
    assert today['gap'] - tuned['gap'] <= 0.45
    assert tuned['gap'] >= 4.8

  @pytest.mark.parametrize("v_stopping", [0.05, 0.5])
  def test_ending_whatever_stopping_ramp(self, v_stopping):
    # stopAccel/stoppingDecelRate (FrogPilot's Advanced Longitudinal Tuning) no longer shape the ending
    results = []
    for stop_accel, rate in ((-2.0, 0.8), (-0.5, 0.2), (-4.0, 3.0), (-3.5, 12.0)):
      m = planner_stop(True, 15.0, 80.0, None, v_stopping, stopAccel=stop_accel, stoppingDecelRate=rate)[0]
      results.append((m['decel_at_stop'], m['peak_last_1s'], m['gap']))
    print(f"\nvEgoStopping {v_stopping}: (decel at standstill, peak last 1 s, gap) {results}")
    for decel, peak, gap in results:
      assert abs(decel - results[0][0]) <= 0.05 and abs(peak - results[0][1]) <= 0.1 and abs(gap - results[0][2]) <= 0.1

  @pytest.mark.parametrize("plant", ["1.0", "0.85"])
  @pytest.mark.parametrize("name", ["crawl 0.5", "crawl 1.0", "crawl 2.0", "creep and stop"])
  def test_no_false_anticipation(self, name, plant):
    # behind a lead crawling at 0.5-2 m/s, and in creep-and-stop traffic, the stop is not anticipated
    if name == "creep and stop":
      segments = [(2.0, 0.0)]
      for k in range(4):
        segments += [(2.0, 0.6), (1.5, 0.0), (2.0, -0.6), (2.0 + k, 0.0)]
      v0, lead = 0.0, lead_profile(9.0, 0.0, segments)
    else:
      v0, lead = 8.0, lead_profile(40.0, float(name.split()[1]), [(40.0, 0.0)])
    drive = PlannerDrive(True, v0, lead, v_cruise=15.0)
    drive.plant = GainPlant(v0, gain=float(plant))
    drive.toggles.vEgoStopping = 0.05
    anticipated = []
    for _ in range(3000):
      drive.run(DT_CTRL)
      anticipated.append(drive.controller.long_tuning.easing.anticipated)
    assert not any(anticipated)
    if name != "creep and stop":
      assert min(drive.log["v"][1000:]) > 0.0

  def test_aborted_when_the_planner_goes_on(self):
    # anticipated, then the lead moves off: the planner asks for acceleration and gets it; then a sudden braking
    # demand during the anticipated stop goes through as fast as today
    for demand in (0.3, -2.5):
      drive = Drive(plant=Plant(1.6, -0.6))
      tuning = drive.controller.long_tuning
      for _ in range(100):
        drive.step(-0.6, v=1.6)
        drive.plant.hold(1.6, -0.6)
      for _ in range(150):
        drive.step(-0.6)
        if tuning.easing.anticipated:
          break
      assert tuning.easing.anticipated and drive.plant.v > 0.5
      msgs = [drive.step(demand)]
      assert not tuning.easing.active  # dropped on the first frame of the new demand
      msgs += [drive.step(demand) for _ in range(59)]
      msgs = [m['aReqValue'] for m in msgs if m is not None]
      if demand > 0.0:
        assert not tuning.easing.active
        assert msgs[-1] >= 0.25 and drive.plant.v > 0.0
      else:
        # passed through at once and never held back (a firm braking demand may be anticipated again, but the
        # anticipated stop never brakes less than the planner)
        assert msgs[1] <= -0.6 - 0.1 * 5 and max(msgs[2:]) <= demand + 0.011

  def test_stop_intent(self):
    # controlsd's CC.actuators.speed with the toggle on: the speed the plan ends at, or a close lead's if higher
    def lead(status=True, d_rel=10.0, v_lead_k=0.0):
      return log.RadarState.LeadData.new_message(status=status, dRel=d_rel, vLeadK=v_lead_k)

    def plan(*speeds):
      return log.LongitudinalPlan.new_message(speeds=[float(v) for v in speeds])

    assert lt.stop_intent(plan(), lead(False)) == 0.0
    assert lt.stop_intent(plan(3.0, 1.0, 0.2), lead(False)) == pytest.approx(0.2)
    assert lt.stop_intent(plan(3.0, 0.0), lead(v_lead_k=0.6)) == pytest.approx(0.6)
    assert lt.stop_intent(plan(3.0, 0.8), lead(v_lead_k=0.6)) == pytest.approx(0.8)
    assert lt.stop_intent(plan(3.0, 0.0), lead(d_rel=25.0, v_lead_k=5.0)) == 0.0  # not what the car stops behind
    assert lt.stop_intent(plan(3.0, 0.0), lead(status=False, v_lead_k=5.0)) == 0.0
    assert lt.stop_intent(plan(3.0, -0.2), lead(False)) == 0.0
    assert lt.stop_intent(plan(3.0, float("nan")), lead(False)) == 0.0

  def test_intent_gates_anticipation(self):
    # the same braking towards a stop: anticipated while the planner heads for standstill (CC.actuators.speed at most
    # 0.3 m/s), not while it heads on; dropped once it heads on faster than 0.4 m/s, kept in between
    def approach(intent, frames=150):
      drive = Drive(plant=Plant(1.6, -0.6))
      drive.intent = intent
      for _ in range(100):
        drive.step(-0.6, v=1.6)
        drive.plant.hold(1.6, -0.6)
      for _ in range(frames):
        drive.step(-0.6)
        if drive.controller.long_tuning.easing.anticipated:
          break
      return drive

    assert not approach(0.35).controller.long_tuning.easing.anticipated
    drive = approach(0.25)  # (CC.actuators.speed is a float32: not at the thresholds themselves)
    tuning = drive.controller.long_tuning
    assert tuning.easing.anticipated
    drive.intent = 0.38
    for _ in range(5):
      drive.step(-0.6)
    assert tuning.easing.anticipated
    drive.intent = 0.45
    drive.step(-0.6)
    assert not tuning.easing.active  # dropped on the first frame
    for _ in range(20):
      msg = drive.step(-0.6)
      assert not tuning.easing.active
      if msg is not None:
        assert msg['aReqValue'] <= -0.6 + 0.011  # the planner's braking, as is

  @pytest.mark.parametrize("plant", ["1.0", "0.85"])
  @pytest.mark.parametrize("v_stopping", [0.05, 0.1])
  @pytest.mark.parametrize("v_end, decel", [(0.5, 1.5), (0.5, 2.5), (0.3, 2.5)])
  def test_lead_brakes_to_crawl(self, v_end, decel, v_stopping, plant):
    # 10 m/s behind a lead that brakes down to a crawl and keeps crawling: the planner's braking, the speed and aEgo
    # look like before a stop until the planner lets go, but the planner is not heading for standstill (its plan's end,
    # the lead): the stop is never anticipated, and behind a 0.5 m/s lead a car that brakes as asked never stands still.
    # (Braking down to 0.3 m/s at 1.5 m/s^2 the plan itself ends at or below 0.3 m/s: that one is still anticipated)
    lead = lead_profile(30.0, 10.0, [(2.0, 0.0), ((10.0 - v_end) / decel, -decel), (40.0, 0.0)])
    drive = PlannerDrive(True, 10.0, lead, v_cruise=15.0)
    drive.plant = GainPlant(10.0, gain=float(plant))
    drive.toggles.vEgoStopping = v_stopping
    anticipated = []
    for _ in range(1600):
      drive.run(DT_CTRL)
      anticipated.append(drive.controller.long_tuning.easing.anticipated)
    assert not any(anticipated)
    if v_end == 0.5 and plant == "1.0":
      assert min(drive.log["v"][200:]) > 0.2
