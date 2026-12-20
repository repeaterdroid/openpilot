import numpy as np
from abc import abstractmethod, ABC

from openpilot.selfdrive.car.hyundai.values import torque_hack_steer_max_ratio

MIN_LATERAL_CONTROL_SPEED = 0.3  # m/s


class LatControl(ABC):
  def __init__(self, CP, CI, dt):
    self.dt = dt
    self.sat_limit = CP.steerLimitTimer
    self.sat_time = 0.
    self.sat_check_min_speed = 10.

    # we define the steer torque scale as [-1.0...1.0]
    self.steer_max = 1.0

  @abstractmethod
  def update(self, active: bool, CS, VM, params, steer_limited_by_safety: bool, desired_curvature: float, curvature_limited: bool, lat_delay: float, llk, model_data, frogpilot_toggles):
    pass

  def reset(self):
    self.sat_time = 0.

  def update_steer_max(self, CS, frogpilot_toggles):
    # FrogPilot "Taco Bell Run" Torque Hack (Hyundai CAN FD): torque above stock's, up to the car's ceiling at this speed,
    # on stock's torque scale. Same speed as the car controller's ceiling
    steer_max = torque_hack_steer_max_ratio(CS.vEgoRaw) if frogpilot_toggles.taco_tune_hacks else 1.0
    if steer_max != self.steer_max:
      self.steer_max = steer_max
      self.update_limits()

  def update_limits(self):
    pass

  def _check_saturation(self, saturated, CS, steer_limited_by_safety, curvature_limited):
    # Saturated only if control output is not being limited by car torque/angle rate limits
    if (saturated or curvature_limited) and CS.vEgo > self.sat_check_min_speed and not steer_limited_by_safety and not CS.steeringPressed:
      self.sat_time += self.dt
    else:
      self.sat_time -= self.dt
    self.sat_time = np.clip(self.sat_time, 0.0, self.sat_limit)
    return self.sat_time > (self.sat_limit - 1e-3)
