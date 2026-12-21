import types

import numpy as np
import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import STOP_DISTANCE
from openpilot.selfdrive.modeld.constants import ModelConstants

from openpilot.frogpilot.controls.frogpilot_planner import FrogPilotPlanner
from openpilot.frogpilot.controls.lib.conditional_experimental_mode import ConditionalExperimentalMode

T_IDXS = np.array(ModelConstants.T_IDXS)


def model_velocities(v_ego, stop_in=None):
  if stop_in is None:
    return np.full(len(T_IDXS), v_ego)
  return np.clip(v_ego * (1 - T_IDXS / stop_in), 0, None)


def make_cem(lead, v_ego, base_t_follow=1.5, standstill=False):
  planner = types.SimpleNamespace(lead_one=lead, model_length=v_ego * 10, frogpilot_following=types.SimpleNamespace(base_t_follow=base_t_follow))
  # Relevance from the planner itself, so these cases are the ones the car would see
  planner.lead_relevant = bool(FrogPilotPlanner.is_lead_relevant(planner, lead, standstill, v_ego))
  return ConditionalExperimentalMode(planner)


def run(cem, v_ego, velocities, seconds, traffic_mode=False):
  """Feed the same frame for `seconds`; return the time of the first stop-light detection or None"""
  sm = {
    "frogpilotCarState": types.SimpleNamespace(trafficModeEnabled=traffic_mode),
    "modelV2": types.SimpleNamespace(velocity=types.SimpleNamespace(t=T_IDXS.tolist(), x=list(velocities))),
  }
  for i in range(int(round(seconds / DT_MDL))):
    cem.stop_sign_and_light(v_ego, sm)
    if cem.stop_light_detected:
      return (i + 1) * DT_MDL
  return None


def lead(d_rel, v_lead, a_lead=0.0, status=True):
  return types.SimpleNamespace(status=status, dRel=d_rel, vLead=v_lead, aLeadK=a_lead)


def test_no_lead_unchanged():
  v_ego = 20.0
  cem = make_cem(lead(0, 0, status=False), v_ego)
  t = run(cem, v_ego, model_velocities(v_ego, stop_in=6), 5)
  assert t is not None and 1.0 < t < 2.0


def test_far_lead_keeping_speed_does_not_hide_stop_light():
  # Route 137 red light: a lead about 66 m ahead at our speed went through the light
  v_ego = 19.9
  cem = make_cem(lead(66.1, 19.5, -0.1), v_ego)
  assert cem.frogpilot_planner.lead_relevant  # the old rule blocked this case
  assert not cem.lead_explains_slowdown(v_ego)
  t = run(cem, v_ego, model_velocities(v_ego, stop_in=6), 5)
  assert t is not None and 1.0 < t < 2.0


@pytest.mark.parametrize("gap_s", [0.5, 1.5, 2.4])
def test_close_lead_still_hides_stop_light(gap_s):
  # Within the following time (1.5 s) plus 1 s: the model may be slowing for the lead, leave it to the lead logic
  v_ego = 20.0
  cem = make_cem(lead(STOP_DISTANCE + v_ego * gap_s, v_ego), v_ego)
  assert cem.frogpilot_planner.lead_relevant
  assert cem.lead_explains_slowdown(v_ego)
  assert run(cem, v_ego, model_velocities(v_ego, stop_in=6), 5) is None


def test_far_lead_braking_hard_still_hides_stop_light():
  v_ego = 20.0
  cem = make_cem(lead(70, 20, -1.5), v_ego)  # projected 12.5 m/s <= 70% of 20
  assert cem.frogpilot_planner.lead_relevant
  assert cem.lead_explains_slowdown(v_ego)
  assert run(cem, v_ego, model_velocities(v_ego, stop_in=6), 5) is None


def test_far_lead_much_slower_still_hides_stop_light():
  v_ego = 20.0
  cem = make_cem(lead(80, 13), v_ego)
  assert cem.frogpilot_planner.lead_relevant
  assert cem.lead_explains_slowdown(v_ego)
  assert run(cem, v_ego, model_velocities(v_ego, stop_in=6), 5) is None


def test_far_lead_without_model_slowdown_never_detects():
  v_ego = 20.0
  cem = make_cem(lead(70, 20), v_ego)
  assert run(cem, v_ego, model_velocities(v_ego), 10) is None


def test_low_speed_uses_cruising_speed_floor():
  # Crawling at 3 m/s: a lead 15 m ahead is inside 6 m + 5 m/s * 2.5 s, so it still hides the signal
  v_ego = 3.0
  cem = make_cem(lead(15, 3), v_ego)
  assert cem.frogpilot_planner.lead_relevant
  assert cem.lead_explains_slowdown(v_ego)
  assert run(cem, v_ego, model_velocities(v_ego, stop_in=3), 5) is None


def test_unknown_following_time_is_conservative():
  # Before the first following update base_t_follow is 0: fall back to the longest following time
  v_ego = 20.0
  cem = make_cem(lead(60, 20), v_ego, base_t_follow=0)
  assert cem.frogpilot_planner.lead_relevant
  assert cem.lead_explains_slowdown(v_ego)  # 60 m <= 6 + 20 * (3 + 1), but > 6 + 20 * (1.5 + 1)
  cem.frogpilot_planner.frogpilot_following.base_t_follow = 1.5
  assert not cem.lead_explains_slowdown(v_ego)


def test_standstill_relevant_lead_still_hides_stop_light():
  cem = make_cem(lead(8, 0), 0.0, standstill=True)
  assert cem.frogpilot_planner.lead_relevant
  assert cem.lead_explains_slowdown(0.0)


def test_traffic_mode_disables_detection():
  v_ego = 20.0
  cem = make_cem(lead(70, 20), v_ego)
  assert run(cem, v_ego, model_velocities(v_ego, stop_in=6), 5, traffic_mode=True) is None
