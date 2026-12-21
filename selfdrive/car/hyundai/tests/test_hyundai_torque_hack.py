from types import SimpleNamespace

import numpy as np
import pytest

from cereal import car, custom
from openpilot.common.numpy_fast import clip
from openpilot.common.params import Params
from panda import Panda
from openpilot.selfdrive.car import apply_driver_steer_torque_limits
from openpilot.selfdrive.car.hyundai.interface import CarInterface
from openpilot.selfdrive.car.hyundai.values import CAR, CANFD_STEER_TORQUE_SCALE, TORQUE_HACK_STEER_DELTA_DOWN_V, TORQUE_HACK_STEER_DELTA_UP_V, \
                                                   TORQUE_HACK_STEER_MAX_BP, CarControllerParams, torque_hack_steer_deltas, \
                                                   torque_hack_steer_max
from openpilot.selfdrive.car.tests.test_car_interfaces import TOGGLES
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.vehicle_model import VehicleModel
from openpilot.selfdrive.locationd import torqued

# The panda's "Taco Bell Run" limits (panda/board/safety/safety_hyundai_canfd.h): the low speed set while both wheel
# speeds are under 13 m/s, else the high speed set
PANDA_LOW_SPEED = 13.
PANDA_LIMITS = {
  "low": {"max_steer": 384, "max_rate_up": 10, "max_rate_down": 3, "driver_torque_allowance": 350},
  "high": {"max_steer": 330, "max_rate_up": 2, "max_rate_down": 3, "driver_torque_allowance": 350},
}

# stock CAN FD limits, which nothing here may change with the hack off
STOCK = {"STEER_MAX": 270, "STEER_TORQUE_SCALE": 270, "STEER_DRIVER_ALLOWANCE": 250, "STEER_THRESHOLD": 250, "STEER_DELTA_UP": 2,
         "STEER_DELTA_DOWN": 3, "STEER_DRIVER_MULTIPLIER": 2, "STEER_DRIVER_FACTOR": 1}

SPEEDS = np.arange(0., 40., 0.05)


def toggles(hack):
  return SimpleNamespace(taco_tune_hacks=hack)


def make_CP(candidate=CAR.HYUNDAI_IONIQ_5):
  return CarInterface.get_non_essential_params(candidate, TOGGLES)


class TestTorqueHackLimits:
  @pytest.mark.parametrize("frogpilot_toggles", [None, toggles(False)])
  def test_stock_without_hack(self, frogpilot_toggles):
    CP = make_CP()
    for v in SPEEDS:
      params = CarControllerParams(CP, v, frogpilot_toggles)
      assert {k: getattr(params, k) for k in STOCK} == STOCK

  def test_non_canfd_cars_unaffected(self):
    CP = make_CP(CAR.HYUNDAI_SONATA)
    for v in (0., 10., 30.):
      assert vars(CarControllerParams(CP, v, toggles(True))) == vars(CarControllerParams(CP, v, toggles(False)))

  def test_stock_torque_scale(self):
    # an actuators.steer of 1.0 is stock's 270 at every speed, so the controllers' and the learner's torque values still fit
    CP = make_CP()
    for v in SPEEDS:
      assert CarControllerParams(CP, v, toggles(True)).STEER_TORQUE_SCALE == CANFD_STEER_TORQUE_SCALE == 270

  def test_same_torque_as_stock_up_to_stock_limit(self):
    CP = make_CP()
    for v in (3., 10., 25.):
      hack, stock = CarControllerParams(CP, v, toggles(True)), CarControllerParams(CP, v, toggles(False))
      for request in np.linspace(-1., 1., 401):
        assert round(request * hack.STEER_TORQUE_SCALE) == round(request * stock.STEER_TORQUE_SCALE)

  def test_ceiling(self):
    ceilings = [torque_hack_steer_max(v) for v in SPEEDS]
    assert all(isinstance(c, int) for c in ceilings)
    assert all(c == 384 for v, c in zip(SPEEDS, ceilings, strict=True) if v <= 9.)
    assert all(c == 330 for v, c in zip(SPEEDS, ceilings, strict=True) if v >= 11.)
    # blended: no step bigger than the change in speed calls for
    assert all(0 <= a - b <= 2 for a, b in zip(ceilings, ceilings[1:], strict=False))

  def test_within_panda_limits(self):
    # openpilot is down to the high speed ceiling at 11 m/s, before the panda can switch at 13 m/s
    assert TORQUE_HACK_STEER_MAX_BP[-1] < PANDA_LOW_SPEED
    CP = make_CP()
    for v in SPEEDS:
      params = CarControllerParams(CP, v, toggles(True))
      limits = PANDA_LIMITS["low" if v < TORQUE_HACK_STEER_MAX_BP[-1] else "high"]
      assert params.STEER_MAX <= limits["max_steer"]
      assert params.STEER_DELTA_UP <= limits["max_rate_up"]
      assert params.STEER_DELTA_DOWN >= limits["max_rate_down"]
      assert params.STEER_DRIVER_ALLOWANCE <= limits["driver_torque_allowance"]

  def test_as_smooth_as_stock_at_speed(self):
    # from 11 m/s only the ceiling differs from stock: same torque scale and ramp rates
    CP = make_CP()
    for v in SPEEDS[SPEEDS >= TORQUE_HACK_STEER_MAX_BP[-1]]:
      hack, stock = CarControllerParams(CP, v, toggles(True)), CarControllerParams(CP, v, toggles(False))
      for key in ("STEER_TORQUE_SCALE", "STEER_DELTA_UP", "STEER_DELTA_DOWN", "STEER_DRIVER_MULTIPLIER", "STEER_DRIVER_FACTOR", "STEER_STEP"):
        assert getattr(hack, key) == getattr(stock, key), key

  def test_low_speed_ramp(self):
    # below 11 m/s the torque may ramp faster than stock's, at most 5 per frame (half the hack's original 10, which with
    # the ceiling as the torque scale let the torque swing back and forth in hard turns), never slower than stock's, and
    # no faster as the speed rises
    CP = make_CP()
    assert TORQUE_HACK_STEER_DELTA_UP_V == [5, 2] and TORQUE_HACK_STEER_DELTA_DOWN_V == [5, 3]
    last = None
    for v in SPEEDS:
      hack, stock = CarControllerParams(CP, v, toggles(True)), CarControllerParams(CP, v, toggles(False))
      assert (hack.STEER_DELTA_UP, hack.STEER_DELTA_DOWN) == torque_hack_steer_deltas(v)
      assert all(isinstance(d, int) for d in torque_hack_steer_deltas(v))
      assert stock.STEER_DELTA_UP <= hack.STEER_DELTA_UP <= 5
      assert stock.STEER_DELTA_DOWN <= hack.STEER_DELTA_DOWN <= 5
      if v <= TORQUE_HACK_STEER_MAX_BP[0]:
        assert (hack.STEER_DELTA_UP, hack.STEER_DELTA_DOWN) == (5, 5)
      if last is not None:
        assert hack.STEER_DELTA_UP <= last[0] and hack.STEER_DELTA_DOWN <= last[1]
      last = (hack.STEER_DELTA_UP, hack.STEER_DELTA_DOWN)
      for key in ("STEER_TORQUE_SCALE", "STEER_DRIVER_MULTIPLIER", "STEER_DRIVER_FACTOR", "STEER_STEP"):
        assert getattr(hack, key) == getattr(stock, key), key

  @staticmethod
  def ramp(params, requests):
    applied, last = [], 0
    for request in requests:
      apply = apply_driver_steer_torque_limits(int(round(request * params.STEER_TORQUE_SCALE)), last, 0, params)
      apply = clip(apply, -params.STEER_MAX, params.STEER_MAX)
      applied.append(apply)
      last = apply
    return np.array(applied)

  def test_low_speed_turn_in(self):
    # a tight turn at low speed asks for the ceiling at once (route 00000138: 1.42 at 2.3 m/s, while stock's ramp had the
    # applied torque at half of it): the hack gets there within 0.8 s, stock's ramp would take 1.9 s
    CP = make_CP()
    hack = self.ramp(CarControllerParams(CP, 3., toggles(True)), np.full(300, 384 / 270))
    stock_ramp = self.ramp(CarControllerParams(CP, 3., toggles(False)), np.full(300, 384 / 270))
    assert np.argmax(hack >= 384) <= 80
    assert np.all(np.diff(stock_ramp[:135]) == 2)  # stock (and the hack until this change): 2 per frame
    # and lets go of it as quickly at the end of the turn
    release = self.ramp(CarControllerParams(CP, 3., toggles(True)), np.r_[np.full(100, 384 / 270), np.zeros(200)])
    assert np.argmax(release[100:] == 0) <= 80

  def test_torque_changes_within_ramp(self):
    # the same requests, through the car controller's limits: the hack's torque never moves faster per frame than its ramp
    # rates (stock's from 11 m/s), and is the same as stock's while stock is not at its limit and both ramp alike
    CP = make_CP()
    rng = np.random.default_rng(0)
    for v in (3., 10., 25.):
      hack_params, stock_params = CarControllerParams(CP, v, toggles(True)), CarControllerParams(CP, v, toggles(False))
      hack_last = stock_last = 0
      requests = np.clip(np.cumsum(rng.normal(0., 0.04, 3000)) + 0.4 * np.sin(np.arange(3000) / 9.), -1.6, 1.6)
      for request in requests:
        hack = apply_driver_steer_torque_limits(int(round(request * hack_params.STEER_TORQUE_SCALE)), hack_last, 0, hack_params)
        hack = clip(hack, -hack_params.STEER_MAX, hack_params.STEER_MAX)
        stock = apply_driver_steer_torque_limits(int(round(request * stock_params.STEER_TORQUE_SCALE)), stock_last, 0, stock_params)
        assert abs(hack - hack_last) <= max(hack_params.STEER_DELTA_UP, hack_params.STEER_DELTA_DOWN)
        if v >= TORQUE_HACK_STEER_MAX_BP[-1]:
          assert abs(hack - hack_last) <= max(stock_params.STEER_DELTA_UP, stock_params.STEER_DELTA_DOWN)
          if abs(stock) < stock_params.STEER_MAX and abs(stock_last) < stock_params.STEER_MAX and hack_last == stock_last:
            assert hack == stock
        hack_last, stock_last = hack, stock


class TestTorqueHackPanda:
  """Every steering message the car controller's limits allow, the panda (built from this tree) accepts"""

  @pytest.fixture
  def panda(self):
    try:
      from panda.tests.libpanda import libpanda_py
      from panda.tests.safety.common import CANPackerPanda
    except (ImportError, OSError):
      pytest.skip("libpanda is not built")
    return libpanda_py.libpanda, CANPackerPanda("hyundai_canfd")

  @pytest.mark.parametrize("hack", [True, False])
  @pytest.mark.parametrize("seed", range(4))
  def test_commands_pass_panda(self, panda, hack, seed):
    safety, packer = panda
    param = Panda.FLAG_HYUNDAI_CAMERA_SCC | Panda.FLAG_HYUNDAI_EV_GAS | Panda.FLAG_HYUNDAI_LONG
    if hack:
      param |= Panda.FLAG_HYUNDAI_TACO_TUNE_HACK
    assert safety.set_safety_hooks(Panda.SAFETY_HYUNDAI_CANFD, param) == 0
    safety.init_tests()
    safety.set_controls_allowed(True)

    rng = np.random.default_rng(seed)
    CP = make_CP()
    frames = 6000
    # speed sweeps through the blend and both switch points, up to 20 m/s and back
    speeds = 10. + 10. * np.sin(np.linspace(0., 4. * np.pi, frames) - np.pi / 2)
    request, driver_torque, apply_last, sent = 0., 0., 0, 0
    peak = {"low": 0, "high": 0}
    for frame, v in enumerate(speeds):
      safety.set_timer(frame * 10000)

      # wheels differ a little, as in a turn
      spread = rng.uniform(-0.03, 0.03)
      wheel_kph = [v * 3.6 * f for f in (1 + spread, 1 - spread, 1 + spread, 1 - spread)]
      assert safety.safety_rx_hook(packer.make_can_msg_panda("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{i}": s for i, s in enumerate(wheel_kph, 1)}))

      # every 10 s, hold full force for 2.5 s with hands off, to reach the ceiling at every speed
      hold = (frame // 250) % 4 == 0
      hold_sign = 1. if (frame // 1000) % 2 == 0 else -1.

      # the driver's hands: mostly light, sometimes taking over
      if hold:
        driver_torque = rng.normal(0., 3.)
      else:
        driver_torque = clip(driver_torque + rng.normal(0., 15.), -600, 600) if rng.random() < 0.98 else rng.uniform(-600, 600)
      assert safety.safety_rx_hook(packer.make_can_msg_panda("MDPS", 0, {"STEERING_COL_TORQUE": driver_torque}))
      driver_torque_can = round(driver_torque)

      # requests beyond the ceiling, oscillating and stepping
      request = clip(request + rng.normal(0., 0.05), -1.6, 1.6) if rng.random() < 0.99 else rng.uniform(-1.6, 1.6)
      request_osc = hold_sign * 1.6 if hold else request + 0.3 * np.sin(frame / 7.)

      params = CarControllerParams(CP, v, toggles(hack))
      new_steer = int(round(request_osc * params.STEER_TORQUE_SCALE))
      apply_steer = apply_driver_steer_torque_limits(new_steer, apply_last, driver_torque_can, params)
      if hack:
        apply_steer = clip(apply_steer, -params.STEER_MAX, params.STEER_MAX)

      msg = packer.make_can_msg_panda("LFA", 0, {"TORQUE_REQUEST": apply_steer, "STEER_REQ": 1})
      assert safety.safety_tx_hook(msg), f"frame {frame}: {v=:.2f} {apply_steer=} {apply_last=} {driver_torque_can=}"
      apply_last = apply_steer
      sent += 1
      speed_range = "low" if v < 9. else "high" if v >= 11. else None
      if speed_range:
        peak[speed_range] = max(peak[speed_range], abs(apply_steer))

    assert sent == frames
    # the drive reached each ceiling, so the panda checked the hack's full range
    assert peak == ({"low": 384, "high": 330} if hack else {"low": 270, "high": 270})


class TestTorqueHackLateralControl:
  def make_controller(self):
    CP = make_CP()
    CI = object.__new__(CarInterface)  # only its torque <-> lateral acceleration mapping is used
    return CP, LatControlTorque(CP, CI, 0.01)

  def run(self, controller, CP, frogpilot_toggles, v, curvatures):
    VM = VehicleModel(CP)
    params = SimpleNamespace(angleOffsetDeg=0., roll=0.)
    outputs = []
    for curvature in curvatures:
      CS = car.CarState(vEgo=v, vEgoRaw=v, steeringAngleDeg=0., steeringPressed=False)
      controller.update_steer_max(CS, frogpilot_toggles)
      steer, _, _ = controller.update(True, CS, VM, params, False, curvature, False, 0.2, None, None, frogpilot_toggles)
      outputs.append(steer)
    return np.array(outputs)

  def test_stock_without_hack(self):
    CP, controller = self.make_controller()
    for v in (2., 10., 30.):
      controller.update_steer_max(car.CarState(vEgoRaw=v), toggles(False))
      assert controller.steer_max == 1.0

  def test_ceiling_follows_speed(self):
    CP, controller = self.make_controller()
    for v in SPEEDS:
      controller.update_steer_max(car.CarState(vEgoRaw=float(v)), toggles(True))
      assert controller.steer_max == pytest.approx(torque_hack_steer_max(v) / 270)
      assert controller.pid.pos_limit == pytest.approx(controller.lateral_accel_from_torque(controller.steer_max, controller.torque_params))

  def test_same_as_stock_within_stock_limit(self):
    # gentle curves: the hack changes nothing
    v = 20.
    curvatures = 0.002 * np.sin(np.linspace(0., 6. * np.pi, 600))
    CP, hack = self.make_controller()
    _, stock = self.make_controller()
    out_hack = self.run(hack, CP, toggles(True), v, curvatures)
    out_stock = self.run(stock, CP, toggles(False), v, curvatures)
    assert np.abs(out_stock).max() < 1.0
    np.testing.assert_allclose(out_hack, out_stock)

  def test_more_than_stock_in_hard_turns(self):
    v = 5.
    curvatures = np.full(300, 0.2)  # a tight turn at low speed
    CP, hack = self.make_controller()
    _, stock = self.make_controller()
    out_hack = self.run(hack, CP, toggles(True), v, curvatures)
    out_stock = self.run(stock, CP, toggles(False), v, curvatures)
    assert np.abs(out_stock).max() == pytest.approx(1.0)
    assert np.abs(out_hack).max() == pytest.approx(384 / 270)


class TestTorqueHackLearner:
  def fpcp(self, flag):
    FPCP = custom.FrogPilotCarParams.new_message()
    FPCP.safetyConfigs = [custom.FrogPilotCarParams.SafetyConfig.new_message()]
    FPCP.safetyConfigs[-1].safetyParam = Panda.FLAG_HYUNDAI_TACO_TUNE_HACK if flag else 0
    return FPCP

  def test_torque_hack_active(self):
    CP = make_CP()
    CP.safetyConfigs = [car.CarParams.SafetyConfig(safetyModel=car.CarParams.SafetyModel.hyundaiCanfd)]
    assert torqued.torque_hack_active(CP, self.fpcp(True))
    assert not torqued.torque_hack_active(CP, self.fpcp(False))
    # the flag's bit means something else on other cars
    CP.safetyConfigs = [car.CarParams.SafetyConfig(safetyModel=car.CarParams.SafetyModel.toyota)]
    assert not torqued.torque_hack_active(CP, self.fpcp(True))
    CP.safetyConfigs = []
    assert not torqued.torque_hack_active(CP, self.fpcp(True))

  def test_versions(self):
    assert torqued.learner_version(False) == torqued.VERSION
    assert torqued.learner_version(True) != torqued.VERSION
    assert torqued.TorqueEstimator(make_CP()).version == torqued.VERSION
    assert torqued.TorqueEstimator(make_CP(), torque_hack=True).version == torqued.learner_version(True)

  def cache(self, CP, torque_hack, version=None):
    estimator = torqued.TorqueEstimator(CP, torque_hack=torque_hack)
    for i in range(200):
      estimator.filtered_points.add_point(0.25 if i % 2 else -0.25, 0.5 if i % 2 else -0.5)
    msg = estimator.get_msg(with_points=True)
    msg.liveTorqueParameters.decay = 123.
    if version is not None:
      msg.liveTorqueParameters.version = version
    params = Params()
    params.put("CarParamsPrevRoute", CP.to_bytes())
    params.put("LiveTorqueParameters", msg.to_bytes())

  @staticmethod
  def restored(estimator):
    return estimator.decay == 123.

  @pytest.mark.parametrize("hack", [False, True])
  def test_restored_with_same_hack_state(self, hack):
    CP = make_CP()
    self.cache(CP, hack)
    assert self.restored(torqued.TorqueEstimator(CP, torque_hack=hack))

  @pytest.mark.parametrize("hack", [False, True])
  def test_toggling_hack_starts_from_scratch(self, hack):
    CP = make_CP()
    self.cache(CP, hack)
    estimator = torqued.TorqueEstimator(CP, torque_hack=not hack)
    assert not self.restored(estimator)
    assert estimator.decay == torqued.MIN_FILTER_DECAY
    assert len(estimator.filtered_points) == 0
    assert estimator.filtered_params['latAccelFactor'].x == CP.lateralTuning.torque.latAccelFactor

  @pytest.mark.parametrize("hack", [False, True])
  def test_old_caches_dropped(self, hack):
    # values learned with the hack's old torque scale (or before this change) are not restored
    CP = make_CP()
    self.cache(CP, hack, version=1)
    assert not self.restored(torqued.TorqueEstimator(CP, torque_hack=hack))
