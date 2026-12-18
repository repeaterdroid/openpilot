import json
import math
import random

import pytest

from cereal import car, custom, messaging
from opendbc.can.packer import CANPacker
from opendbc.can.parser import CANParser
from opendbc.can.tests.test_packer_parser import can_list_to_can_capnp
from openpilot.common.params import Params
from panda import Panda
from openpilot.selfdrive.car import gen_empty_fingerprint
from openpilot.selfdrive.car.car_helpers import interfaces
from openpilot.selfdrive.car.hyundai import hyundaicanfd, interface as hyundai_interface
from openpilot.selfdrive.car.hyundai.fingerprints import FW_VERSIONS
from openpilot.selfdrive.car.hyundai.hyundaicanfd import CanBus
from openpilot.selfdrive.car.hyundai.radar_interface import RADAR_TRACKS_210, RADAR_TRACKS_3A5, RadarInterface, get_radar_tracks_flags, \
                                                            radar_lat_sign, radar_track_addrs
from openpilot.selfdrive.car.hyundai.values import CAR, CANFD_CAR, CANFD_RADAR_SCC_CAR, DBC, HyundaiFlags, RADAR_TRACKS_PLATFORMS
from openpilot.selfdrive.car.tests.test_car_interfaces import TOGGLES
from openpilot.selfdrive.controls.radard import RadarD

from openpilot.frogpilot.common import frogpilot_variables
from openpilot.frogpilot.selfdrive.modeld.classic.constants import ModelConstants

Ecu = car.CarParams.Ecu

FW_RIGHT = b'\xf1\x00NX4__               1.00 1.00 99110-N9100         '
FW_LEFT = b'\xf1\x00CV1_ RDR -----      1.00 1.01 99110-CV000         '
FW_IONIQ_5 = FW_VERSIONS[CAR.HYUNDAI_IONIQ_5][(Ecu.fwdRadar, 0x7d0, None)][0]  # b'\xf1\x00NE1_ RDR -----      1.00 1.00 99110-GI000 ...'
FW_NO_TRACKS = b'\xf1\x00JK1_ SCC FHCUP      1.00 1.02 99110-AR200         '

# known-good radar frames (sunnypilot/opendbc ccnc-port-radar-tracks, opendbc/can/tests/test_checksums.py)
REAL_FRAMES = [
  (RADAR_TRACKS_210, 0x210, "0da6690a412630ff79e0fcba3f05c0f90000000b2420410671b101d3bf0080fc"),
  (RADAR_TRACKS_210, 0x214, "af99c522440100005f78fb4e35f21f007100000000000000ff0f000000000000"),
  (RADAR_TRACKS_3A5, 0x3AF, "d19ba383061f4d8004b8ee8303c7800000541f03cd271608"),
  (RADAR_TRACKS_3A5, 0x3C0, "fb29791225ff3081a2400d313ffadffd016c98a728a0aa06"),
]


# sunnypilot's pure python HKG CAN-FD checksum, the reference the C++ parser must match
def _crc16_xmodem_table():
  table = []
  for i in range(256):
    crc = i << 8
    for _ in range(8):
      crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    table.append(crc)
  return table


CRC16_XMODEM = _crc16_xmodem_table()


def hkg_can_fd_checksum(address: int, d: bytes) -> int:
  crc = 0
  for i in range(2, len(d)):
    crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ d[i]]) & 0xFFFF
  crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ ((address >> 0) & 0xFF)]) & 0xFFFF
  crc = ((crc << 8) ^ CRC16_XMODEM[(crc >> 8) ^ ((address >> 8) & 0xFF)]) & 0xFFFF
  return crc ^ {8: 0x5F29, 16: 0x041D, 24: 0x819D, 32: 0x9F5B}[len(d)]


def radar_fw(version):
  return [car.CarParams.CarFw(ecu="fwdRadar", fwVersion=version, address=0x7d0)] if version is not None else []


def tracks_fingerprint(tracks=None, size=None):
  # LFA steering harness: A-CAN is bus 1
  fingerprint = gen_empty_fingerprint()
  if tracks is not None:
    fingerprint[1].update(dict.fromkeys(radar_track_addrs(tracks), size or tracks.msg_size))
  return fingerprint


def get_params(candidate, fingerprint, car_fw, experimental_long=False, set_car_fw=True):
  CarInterface, _, _ = interfaces[candidate]
  CP = CarInterface.get_params(candidate, fingerprint, car_fw, experimental_long, TOGGLES, docs=False)
  if set_car_fw:  # as car_helpers.get_car does
    CP.carFw = car_fw
  return CP


def can_strings(msgs, t):
  # the parser treats a message seen at logMonoTime 0 as never seen: start at 1 s
  return [can_list_to_can_capnp(msgs, logMonoTime=int((t + 1.0) * 1e9))]


class TestRadarTrackDBC:
  @pytest.mark.parametrize("tracks, addr, frame", REAL_FRAMES)
  def test_real_frames(self, tracks, addr, frame):
    # the prebuilt C++ parser picks the HKG CAN-FD CRC by the "hyundai_canfd" DBC prefix: real frames pass, corrupted ones are dropped
    dat = bytes.fromhex(frame)
    assert len(dat) == tracks.msg_size
    assert hkg_can_fd_checksum(addr, dat) == int.from_bytes(dat[:2], "little")

    name = f"RADAR_TRACK_{addr:x}"
    parser = CANParser(tracks.dbc, [(name, 0)], 1)
    assert addr in parser.update_strings(can_strings([[addr, 0, dat, 1]], 1.0))
    values = dict(parser.vl[name])

    bad = bytearray(dat)
    bad[10] ^= 0x01
    assert addr not in parser.update_strings(can_strings([[addr, 0, bytes(bad), 1]], 1.05))
    assert parser.vl[name] == values

    # every set bit belongs to a signal: packing the parsed values gives back the frame, CRC included
    values.pop("CHECKSUM")
    assert CANPacker(tracks.dbc).make_can_msg(name, 1, values)[2] == dat

  def test_real_frame_values(self):
    parser = CANParser(RADAR_TRACKS_210.dbc, [("RADAR_TRACK_210", 0)], 1)
    parser.update_strings(can_strings([[0x210, 0, bytes.fromhex(REAL_FRAMES[0][2]), 1]], 1.0))
    vl = parser.vl["RADAR_TRACK_210"]
    assert (vl["1_STATE_ALT"], vl["2_STATE_ALT"]) == (2, 3)  # measured, coasted
    assert (round(vl["1_LONG_DIST"], 2), round(vl["1_LAT_DIST"], 2), round(vl["1_REL_SPEED"], 2)) == (6.05, -2.5, -0.7)
    assert (round(vl["2_LONG_DIST"], 2), round(vl["2_LAT_DIST"], 2), round(vl["2_REL_SPEED"], 2)) == (18.45, 1.35, -0.45)

  @pytest.mark.parametrize("tracks", [RADAR_TRACKS_210, RADAR_TRACKS_3A5])
  def test_packer_checksum_matches_reference(self, tracks):
    packer = CANPacker(tracks.dbc)
    rnd = random.Random(0)
    signals = ["CYCLE_COUNTER"] + [f"{slot}{sig}" for slot in tracks.slots for sig in (tracks.state, "LONG_DIST", "LAT_DIST", "REL_SPEED")]
    for addr in radar_track_addrs(tracks):
      for _ in range(20):
        values = {sig: rnd.randint(0, 3) for sig in signals}
        values["CYCLE_COUNTER"] = rnd.randint(0, 255)
        dat = packer.make_can_msg(f"RADAR_TRACK_{addr:x}", 1, values)[2]
        assert len(dat) == tracks.msg_size
        assert int.from_bytes(dat[:2], "little") == hkg_can_fd_checksum(addr, dat)

  @pytest.mark.parametrize("tracks", [RADAR_TRACKS_210, RADAR_TRACKS_3A5])
  def test_round_trip_and_can_valid(self, tracks):
    packer = CANPacker(tracks.dbc)
    messages = [(f"RADAR_TRACK_{addr:x}", 20) for addr in radar_track_addrs(tracks)]
    parser = CANParser(tracks.dbc, messages, 1)
    slot = tracks.slots[-1]
    values = {f"{slot}{tracks.state}": tracks.valid_states[0], f"{slot}LONG_DIST": 42.5, f"{slot}LAT_DIST": -3.25, f"{slot}REL_SPEED": -4.56}

    # the cycle counter repeats and skips on some radars: it must not invalidate the bus
    for i, cycle_counter in enumerate([0, 0, 0, 7, 7, 200, 3, 3, 3, 3, 90, 91]):
      msgs = [packer.make_can_msg(name, 1, {**values, "CYCLE_COUNTER": cycle_counter}) for name, _ in messages]
      updated = parser.update_strings(can_strings(msgs, i * 0.05))
      assert updated == set(radar_track_addrs(tracks))
      assert parser.can_valid

    for name, _ in messages:
      assert parser.vl[name][f"{slot}{tracks.state}"] == tracks.valid_states[0]
      assert parser.vl[name][f"{slot}LONG_DIST"] == pytest.approx(42.5)
      assert parser.vl[name][f"{slot}LAT_DIST"] == pytest.approx(-3.25)
      assert parser.vl[name][f"{slot}REL_SPEED"] == pytest.approx(-4.56)

    # a frame with a bad CRC is dropped; the family going silent invalidates the bus
    bad = bytearray(packer.make_can_msg(messages[0][0], 1, values)[2])
    bad[0] ^= 0xFF
    assert parser.update_strings(can_strings([[tracks.start_addr, 0, bytes(bad), 1]], 0.65)) == set()
    for i in range(10):
      parser.update_strings(can_strings([], 0.7 + i * 0.1))
    assert not parser.can_valid


class TestRadarTrackDetection:
  def test_lat_sign(self):
    for version, sign in ((FW_RIGHT, -1.0), (FW_LEFT, 1.0), (FW_IONIQ_5, 1.0), (FW_NO_TRACKS, 0.0), (b'', 0.0)):
      assert radar_lat_sign(radar_fw(version)) == sign, version
    assert radar_lat_sign([]) == 0.0
    # only the front radar's FW is used
    assert radar_lat_sign([car.CarParams.CarFw(ecu="fwdCamera", fwVersion=FW_LEFT, address=0x7c4)]) == 0.0

  def test_known_radar_fw(self):
    # every known radar FW of a listed platform gives a LAT_DIST sign
    for platform in RADAR_TRACKS_PLATFORMS:
      for fw in FW_VERSIONS[platform][(Ecu.fwdRadar, 0x7d0, None)]:
        assert radar_lat_sign(radar_fw(fw)) != 0.0, (platform, fw)
    assert radar_lat_sign(radar_fw(FW_IONIQ_5)) == 1.0

  def test_flags(self):
    partial = tracks_fingerprint()
    partial[1][RADAR_TRACKS_210.start_addr] = 32
    cases = [
      (CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210)[1], FW_IONIQ_5, HyundaiFlags.CANFD_RADAR_TRACKS),
      (CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_3A5)[1], FW_IONIQ_5,
       HyundaiFlags.CANFD_RADAR_TRACKS | HyundaiFlags.CANFD_RADAR_TRACKS_3A5),
      (CAR.HYUNDAI_IONIQ_5, tracks_fingerprint()[1], FW_IONIQ_5, 0),
      (CAR.HYUNDAI_IONIQ_5, partial[1], FW_IONIQ_5, 0),
      (CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210, size=24)[1], FW_IONIQ_5, 0),  # wrong frame length
      (CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_3A5, size=32)[1], FW_IONIQ_5, 0),
      (CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210)[1], None, 0),  # no radar FW, no LAT_DIST sign
      (CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210)[1], FW_NO_TRACKS, 0),
      (CAR.HYUNDAI_STARIA_4TH_GEN, tracks_fingerprint(RADAR_TRACKS_210)[1], FW_LEFT, 0),  # not route-verified
      (CAR.GENESIS_GV70_1ST_GEN, tracks_fingerprint(RADAR_TRACKS_3A5)[1], FW_LEFT, 0),
    ]
    for candidate, fingerprint, fw, flags in cases:
      assert get_radar_tracks_flags(candidate, fingerprint, radar_fw(fw)) == flags, (candidate, fw)

  @pytest.mark.parametrize("candidate", sorted(CANFD_CAR))
  def test_detection_all_canfd(self, candidate):
    # only listed camera SCC platforms pick their family from the A-CAN fingerprint
    for tracks in (RADAR_TRACKS_210, RADAR_TRACKS_3A5):
      CP = get_params(candidate, tracks_fingerprint(tracks), radar_fw(FW_LEFT))
      RI = RadarInterface(CP)
      expected = tracks if CP.flags & HyundaiFlags.CANFD_CAMERA_SCC and candidate in RADAR_TRACKS_PLATFORMS else None
      assert RI.tracks == expected
      assert bool(CP.flags & HyundaiFlags.CANFD_RADAR_TRACKS) == (expected is not None)
      assert CP.radarUnavailable == (expected is None)
      assert (RI.rcp is not None) == (expected is not None)

  def test_hda2_ignored(self):
    car_fw = radar_fw(FW_IONIQ_5) + [car.CarParams.CarFw(ecu="adas", fwVersion=b'\xf1\x00NE1 ADAS', address=0x730)]
    CP = get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210), car_fw, experimental_long=True)
    assert CP.flags & HyundaiFlags.CANFD_HDA2
    assert not CP.flags & (HyundaiFlags.CANFD_CAMERA_SCC | HyundaiFlags.CANFD_RADAR_TRACKS | HyundaiFlags.CANFD_RADAR_TRACKS_3A5)
    assert CP.radarUnavailable

  def test_other_platforms_unchanged(self):
    # a radar track fingerprint and radar FW change nothing except on listed camera SCC platforms
    for candidate in sorted(CAR):
      for experimental_long in (False, True):
        CP = get_params(candidate, gen_empty_fingerprint(), [], experimental_long, set_car_fw=False)
        for tracks in (RADAR_TRACKS_210, RADAR_TRACKS_3A5):
          CP_tracks = get_params(candidate, tracks_fingerprint(tracks), radar_fw(FW_LEFT), experimental_long, set_car_fw=False)
          if CP_tracks.flags & HyundaiFlags.CANFD_RADAR_TRACKS:
            assert candidate in RADAR_TRACKS_PLATFORMS and CP_tracks.flags & HyundaiFlags.CANFD_CAMERA_SCC
            mask = HyundaiFlags.CANFD_RADAR_TRACKS | HyundaiFlags.CANFD_RADAR_TRACKS_3A5
            CP_tracks.flags &= ~mask.value
            CP_tracks.radarUnavailable = True
          assert str(CP_tracks.to_dict()) == str(CP.to_dict()), candidate  # str: nan == nan


class TestCameraSccLongitudinal:
  @pytest.mark.parametrize("tracks", [None, RADAR_TRACKS_210])
  def test_ioniq_5(self, tracks):
    for experimental_long in (False, True):
      CP = get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(tracks), radar_fw(FW_IONIQ_5), experimental_long)
      assert CP.flags & HyundaiFlags.CANFD_CAMERA_SCC
      assert bool(CP.flags & HyundaiFlags.CANFD_RADAR_TRACKS) == (tracks is not None)
      assert not CP.flags & HyundaiFlags.CANFD_RADAR_TRACKS_3A5
      assert CP.radarUnavailable == (tracks is None)
      assert CP.experimentalLongitudinalAvailable
      assert CP.openpilotLongitudinalControl == experimental_long
      assert CP.pcmCruise == (not experimental_long)
      # radar tracks need no safety change
      CP_no_tracks = get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(), radar_fw(FW_IONIQ_5), experimental_long)
      assert CP.safetyConfigs[-1].safetyParam == CP_no_tracks.safetyConfigs[-1].safetyParam

  @pytest.mark.parametrize("candidate", [CAR.HYUNDAI_IONIQ_6, CAR.HYUNDAI_KONA_EV_2ND_GEN])
  def test_no_radar_disable(self, candidate):
    # CANFD_NO_RADAR_DISABLE: alpha long only where no ECU is disabled (camera SCC), not with HDA II
    assert candidate in CANFD_CAR and candidate.config.flags & HyundaiFlags.CANFD_NO_RADAR_DISABLE
    CP = get_params(candidate, gen_empty_fingerprint(), [], experimental_long=True)
    assert CP.flags & HyundaiFlags.CANFD_CAMERA_SCC
    assert CP.experimentalLongitudinalAvailable and CP.openpilotLongitudinalControl and not CP.pcmCruise
    assert CP.safetyConfigs[-1].safetyParam & Panda.FLAG_HYUNDAI_LONG

    hda2_fw = [car.CarParams.CarFw(ecu="adas", fwVersion=b'\xf1\x00ADAS', address=0x730)]
    CP = get_params(candidate, gen_empty_fingerprint(), hda2_fw, experimental_long=True)
    assert CP.flags & HyundaiFlags.CANFD_HDA2
    assert not CP.experimentalLongitudinalAvailable and not CP.openpilotLongitudinalControl

    # docs (no FW, documented with HDA II) are unchanged
    CarInterface, _, _ = interfaces[candidate]
    CP = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], False, TOGGLES, docs=True)
    assert not CP.experimentalLongitudinalAvailable

  @pytest.mark.parametrize("hda2, disabled", [(False, False), (True, True)])
  def test_init_disables_no_ecu_on_camera_scc(self, monkeypatch, hda2, disabled):
    calls = []
    monkeypatch.setattr(hyundai_interface, "disable_ecu", lambda *args, **kwargs: calls.append(kwargs))
    car_fw = [car.CarParams.CarFw(ecu="adas", fwVersion=b'\xf1\x00ADAS', address=0x730)] if hda2 else []
    CP = get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210), radar_fw(FW_IONIQ_5) + car_fw, experimental_long=True)
    assert CP.openpilotLongitudinalControl
    hyundai_interface.CarInterface.init(CP, None, None)
    assert bool(calls) == disabled


class TestRadarInterface:
  @staticmethod
  def setup_radar(candidate, tracks, fw):
    CP = get_params(candidate, tracks_fingerprint(tracks), radar_fw(fw))
    RI = RadarInterface(CP)
    assert RI.tracks == tracks
    assert RI.trigger_msg == tracks.start_addr + tracks.msg_count - 1
    return RI, CANPacker(tracks.dbc)

  @staticmethod
  def cycle(RI, packer, tracks, t, state, addrs=None, slot_addr_offset=4, lat_dist=-1.5):
    slot = tracks.slots[-1]
    msgs = []
    for addr in (addrs if addrs is not None else radar_track_addrs(tracks)):
      values = {f'{slot}{tracks.state}': state, f'{slot}LONG_DIST': 30.0, f'{slot}LAT_DIST': lat_dist,
                f'{slot}REL_SPEED': -2.0} if addr == tracks.start_addr + slot_addr_offset else {}
      msgs.append(packer.make_can_msg(f"RADAR_TRACK_{addr:x}", 1, values))
    return RI.update(can_strings(msgs, t))

  @pytest.mark.parametrize("candidate, tracks, fw, y_rel", [(CAR.HYUNDAI_TUCSON_4TH_GEN, RADAR_TRACKS_210, FW_RIGHT, 1.5),
                                                            (CAR.HYUNDAI_IONIQ_5, RADAR_TRACKS_210, FW_IONIQ_5, -1.5),
                                                            (CAR.HYUNDAI_IONIQ_5, RADAR_TRACKS_3A5, FW_IONIQ_5, -1.5),
                                                            (CAR.KIA_EV6, RADAR_TRACKS_3A5, FW_LEFT, -1.5)])
  def test_tracks(self, candidate, tracks, fw, y_rel):
    RI, packer = self.setup_radar(candidate, tracks, fw)
    measured, coasted = tracks.valid_states

    rrs = [self.cycle(RI, packer, tracks, i * 0.05, measured) for i in range(3)]
    assert all(len(rr.points) == 1 and len(rr.errors) == 0 for rr in rrs)
    pt = rrs[-1].points[0]
    assert (round(pt.dRel, 2), round(pt.yRel, 2), round(pt.vRel, 2)) == (30.0, y_rel, -2.0)
    assert pt.measured and math.isnan(pt.aRel) and math.isnan(pt.yvRel)
    assert {rr.points[0].trackId for rr in rrs} == {pt.trackId}

    # coasted kept as an estimate, empty and tentative dropped, a returning track gets a new id
    rr = self.cycle(RI, packer, tracks, 0.15, coasted)
    assert len(rr.points) == 1 and not rr.points[0].measured and rr.points[0].trackId == pt.trackId
    assert len(self.cycle(RI, packer, tracks, 0.2, 0).points) == 0
    assert len(self.cycle(RI, packer, tracks, 0.25, 1).points) == 0
    rr = self.cycle(RI, packer, tracks, 0.3, measured)
    assert len(rr.points) == 1 and rr.points[0].trackId != pt.trackId

  def test_both_slots_and_ids(self):
    RI, packer = self.setup_radar(CAR.HYUNDAI_IONIQ_5, RADAR_TRACKS_210, FW_IONIQ_5)
    msgs = []
    for addr in radar_track_addrs(RADAR_TRACKS_210):
      i = addr - RADAR_TRACKS_210.start_addr
      msgs.append(packer.make_can_msg(f"RADAR_TRACK_{addr:x}", 1, {
        "1_STATE_ALT": 2, "1_LONG_DIST": 10.0 + i, "1_LAT_DIST": 0.5, "1_REL_SPEED": 1.0,
        "2_STATE_ALT": 3, "2_LONG_DIST": 100.0 + i, "2_LAT_DIST": -0.5, "2_REL_SPEED": -1.0,
      }))
    rr = RI.update(can_strings(msgs, 0.0))
    assert len(rr.points) == 32
    assert len({p.trackId for p in rr.points}) == 32
    assert sorted(round(p.dRel, 2) for p in rr.points) == [10.0 + i for i in range(16)] + [100.0 + i for i in range(16)]
    assert len(rr.points) <= ModelConstants.RADAR_TRACKS_LEN

  @pytest.mark.parametrize("corrupt", [False, True])
  def test_missing_frame_held_one_cycle(self, corrupt):
    tracks = RADAR_TRACKS_210
    RI, packer = self.setup_radar(CAR.HYUNDAI_IONIQ_5, tracks, FW_IONIQ_5)
    addrs = list(radar_track_addrs(tracks))
    track_addr = tracks.start_addr + 4  # the default slot address of cycle()
    pt = self.cycle(RI, packer, tracks, 0.0, 2, lat_dist=-1.5).points[0]
    assert pt.measured

    def cycle_without_track_frame(t):
      # the track's frame is lost, or arrives with a bad CRC and is dropped by the parser
      others = [addr for addr in addrs if addr != track_addr]
      msgs = [packer.make_can_msg(f"RADAR_TRACK_{addr:x}", 1, {}) for addr in others]
      if corrupt:
        slot = tracks.slots[-1]
        bad = bytearray(packer.make_can_msg(f"RADAR_TRACK_{track_addr:x}", 1, {f"{slot}STATE_ALT": 2, f"{slot}LONG_DIST": 99.0})[2])
        bad[10] ^= 0x01
        msgs.insert(4, [track_addr, 0, bytes(bad), 1])
      return RI.update(can_strings(msgs, t))

    # one lost frame: the track is held with its last values and id, as an estimate
    rr = cycle_without_track_frame(0.05)
    assert len(rr.errors) == 0 and len(rr.points) == 1
    held = rr.points[0]
    assert (held.trackId, round(held.dRel, 2), round(held.yRel, 2)) == (pt.trackId, 30.0, -1.5) and not held.measured

    # the frame comes back: measured again, same track
    rr = self.cycle(RI, packer, tracks, 0.1, 2, lat_dist=-1.0)
    assert len(rr.points) == 1 and rr.points[0].measured and rr.points[0].trackId == pt.trackId
    assert round(rr.points[0].yRel, 2) == -1.0

    # lost for a second cycle in a row: dropped, long before the parser reports canError, and a new id when it returns
    assert len(cycle_without_track_frame(0.15).points) == 1
    rr = cycle_without_track_frame(0.2)
    assert len(rr.errors) == 0 and len(rr.points) == 0
    rr = self.cycle(RI, packer, tracks, 0.25, 2)
    assert len(rr.points) == 1 and rr.points[0].measured and rr.points[0].trackId != pt.trackId

  def test_trigger(self):
    RI, packer = self.setup_radar(CAR.HYUNDAI_IONIQ_5, RADAR_TRACKS_210, FW_IONIQ_5)
    addrs = list(radar_track_addrs(RADAR_TRACKS_210))
    # nothing until the last address of the family arrives, then one output for the cycle
    assert self.cycle(RI, packer, RADAR_TRACKS_210, 0.0, 2, addrs=addrs[:8]) is None
    assert self.cycle(RI, packer, RADAR_TRACKS_210, 0.01, 2, addrs=addrs[8:-1]) is None
    rr = self.cycle(RI, packer, RADAR_TRACKS_210, 0.02, 2, addrs=addrs[-1:])
    assert rr is not None and len(rr.points) == 1
    assert RI.update(can_strings([], 0.03)) is None
    # other buses are ignored
    msgs = [packer.make_can_msg(f"RADAR_TRACK_{addr:x}", 0, {}) for addr in addrs]
    assert RI.update(can_strings(msgs, 0.05)) is None

  def test_can_error(self):
    RI, packer = self.setup_radar(CAR.HYUNDAI_IONIQ_5, RADAR_TRACKS_210, FW_IONIQ_5)
    assert len(self.cycle(RI, packer, RADAR_TRACKS_210, 0.0, 2).points) == 1
    # only the trigger message keeps arriving: the other tracks time out
    rr = None
    for i in range(1, 30):
      rr = self.cycle(RI, packer, RADAR_TRACKS_210, i * 0.05, 2, addrs=[RADAR_TRACKS_210.start_addr + 15])
    assert list(rr.errors) == ["canError"]
    assert len(rr.points) == 0
    # recovers
    for i in range(30, 40):
      rr = self.cycle(RI, packer, RADAR_TRACKS_210, i * 0.05, 2)
    assert len(rr.errors) == 0 and len(rr.points) == 1

  def test_car_interfaces_contract(self):
    # selfdrive/car/tests/test_car_interfaces.py calls _update with only the trigger and expects a fault on empty CAN
    RI, _ = self.setup_radar(CAR.HYUNDAI_IONIQ_5, RADAR_TRACKS_3A5, FW_IONIQ_5)
    RI.update([])
    assert RI._update([RI.trigger_msg]) is not None
    rr = RI.update([messaging.new_message('can', 1).to_bytes() for _ in range(5)])
    assert rr is None or len(rr.errors) > 0

  def test_no_tracks(self):
    # camera SCC without tracks and the CAN-FD carParams of a replay without carFw: no parser, empty 20 Hz output
    for CP in (get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(), radar_fw(FW_IONIQ_5)),
               get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210), [])):
      RI = RadarInterface(CP)
      assert RI.tracks is None and RI.rcp is None
      outputs = [RI.update([]) for _ in range(10)]
      assert sum(rr is not None for rr in outputs) == 2

    CP = get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210), radar_fw(FW_IONIQ_5))
    CP.carFw = []
    assert RadarInterface(CP).rcp is None

  def test_mando_radar_unchanged(self):
    # CAN cars with the Mando radar keep their 0x500 parser and trigger
    fingerprint = gen_empty_fingerprint()
    fingerprint[1][0x500] = 8
    CP = get_params(CAR.HYUNDAI_SONATA, fingerprint, radar_fw(FW_LEFT))
    RI = RadarInterface(CP)
    assert not CP.radarUnavailable and RI.tracks is None
    assert RI.trigger_msg == 0x51f and RI.rcp is not None and RI.rcp.dbc_name == DBC[CAR.HYUNDAI_SONATA]["radar"].encode()


class TestCarController:
  @staticmethod
  def run(car_fw, frames=20):
    candidate = CAR.HYUNDAI_IONIQ_5
    CarInterface, CarController, CarState = interfaces[candidate]
    CP = get_params(candidate, tracks_fingerprint(RADAR_TRACKS_210), radar_fw(FW_IONIQ_5) + car_fw, experimental_long=True)
    FPCP = CarInterface.get_frogpilot_params(candidate, tracks_fingerprint(RADAR_TRACKS_210), car_fw, CP, TOGGLES)
    CI = CarInterface(CP, FPCP, CarController, CarState)

    CC = car.CarControl.new_message(enabled=True, latActive=True, longActive=True)
    CC.hudControl.leadDistanceBars = 2
    CC.hudControl.leadVisible = True
    sends = []
    for i in range(frames):
      CI.update(CC, [], TOGGLES)
      sends.extend(CI.apply(CC.as_reader(), int(i * 1e7), TOGGLES)[1])
    return CP, sends

  def test_camera_scc_no_fca_message(self):
    CP, sends = self.run([])
    assert CP.flags & HyundaiFlags.CANFD_CAMERA_SCC and CP.openpilotLongitudinalControl
    addrs = {addr for addr, _, _, _ in sends}
    assert 0x160 not in addrs  # the camera's ADRV_0x160 (FCA) is forwarded instead
    assert {0x12a, 0x1a0, 0x1e0} <= addrs
    assert addrs <= {0x12a, 0x1a0, 0x1e0}  # only LFA, SCC_CONTROL, LFAHDA_CLUSTER on camera SCC long

    parser = CANParser("hyundai_canfd", [("SCC_CONTROL", 0)], CanBus(CP).ECAN)
    parser.update_strings([can_list_to_can_capnp([s for s in sends if s[0] == 0x1a0], msgtype='sendcan')], sendcan=True)
    vl = parser.vl["SCC_CONTROL"]
    assert vl["ZEROS_6"] == 0x100
    assert vl["TARGET_DISTANCE"] == pytest.approx(204.6)
    assert vl["ObjGap"] == 0
    assert vl["DISTANCE_SETTING"] == 2

  def test_hda2_long_still_sends_adrv(self):
    CP, sends = self.run([car.CarParams.CarFw(ecu="adas", fwVersion=b'\xf1\x00ADAS', address=0x730)])
    assert CP.flags & HyundaiFlags.CANFD_HDA2 and CP.openpilotLongitudinalControl
    assert 0x160 in {addr for addr, _, _, _ in sends}

    parser = CANParser("hyundai_canfd", [("SCC_CONTROL", 0)], CanBus(CP).ECAN)
    parser.update_strings([can_list_to_can_capnp([s for s in sends if s[0] == 0x1a0], msgtype='sendcan')], sendcan=True)
    assert parser.vl["SCC_CONTROL"]["ZEROS_6"] == 0
    assert parser.vl["SCC_CONTROL"]["TARGET_DISTANCE"] == 0


class TestSccControlDBC:
  @pytest.fixture
  def old_dbc(self, tmp_path):
    # the SCC_CONTROL layout before the ObjGap split and the TARGET_DISTANCE rename
    from opendbc import DBC_PATH
    with open(f"{DBC_PATH}/hyundai_canfd.dbc", encoding="utf-8") as f:
      dbc = f.read()
    new = (' SG_ ZEROS_5 : 77|3@1+ (1,0) [0|7] "" XXX\n SG_ ObjGap : 80|3@1+ (1,0) [0|7] "" XXX\n' +
           ' SG_ ZEROS_11 : 83|5@1+ (1,0) [0|31] "" XXX\n')
    assert dbc.count(new) == 1 and dbc.count(" SG_ TARGET_DISTANCE : 192|11@1+") == 1
    dbc = dbc.replace(new, ' SG_ ZEROS_5 : 77|11@1+ (1,0) [0|2047] "" XXX\n').replace(" SG_ TARGET_DISTANCE : ", " SG_ NEW_SIGNAL_15 : ")
    path = tmp_path / "hyundai_canfd.dbc"
    path.write_text(dbc, encoding="utf-8")
    return str(path)

  def test_acc_cancel_unchanged(self, old_dbc):
    # camera SCC cancel copies the camera's SCC_CONTROL bits 77-87 as before the split
    CP = get_params(CAR.HYUNDAI_IONIQ_5, gen_empty_fingerprint(), [])
    CAN = CanBus(CP)
    new_packer, old_packer = CANPacker("hyundai_canfd"), CANPacker(old_dbc)
    new_parser = CANParser("hyundai_canfd", [("SCC_CONTROL", 0)], CAN.CAM)
    old_parser = CANParser(old_dbc, [("SCC_CONTROL", 0)], CAN.CAM)
    old_fields = ["COUNTER", "CHECKSUM", "NEW_SIGNAL_1", "MainMode_ACC", "ACCMode", "ZEROS_9", "CRUISE_STANDSTILL", "ZEROS_5",
                  "DISTANCE_SETTING", "VSetDis"]

    rnd = random.Random(1)
    for i in range(50):
      camera = bytearray(rnd.getrandbits(8) for _ in range(32))
      camera[2] = i % 256  # COUNTER
      camera[:2] = hkg_can_fd_checksum(0x1a0, bytes(camera)).to_bytes(2, "little")
      frame = can_strings([[0x1a0, 0, bytes(camera), CAN.CAM]], i * 0.02)
      assert 0x1a0 in new_parser.update_strings(frame) and 0x1a0 in old_parser.update_strings(frame)

      new = hyundaicanfd.create_acc_cancel(new_packer, CP, CAN, dict(new_parser.vl["SCC_CONTROL"]))
      old_values = {s: old_parser.vl["SCC_CONTROL"][s] for s in old_fields}
      old_values.update({"ACCMode": 4, "aReqRaw": 0.0, "aReqValue": 0.0})
      old = old_packer.make_can_msg("SCC_CONTROL", CAN.ECAN, old_values)
      assert new == old

  def test_acc_control_unchanged_without_camera_scc(self, old_dbc):
    hud = car.CarControl.HUDControl.new_message(leadDistanceBars=3)
    CAN = CanBus(None, True, gen_empty_fingerprint())
    for enabled, accel, override in ((True, 1.2, False), (True, -2.0, False), (False, 0.0, False), (True, 0.5, True)):
      args = (CAN, enabled, 0.0, accel, False, override, 65.0, hud)
      assert hyundaicanfd.create_acc_control(CANPacker("hyundai_canfd"), *args) == \
             hyundaicanfd.create_acc_control(CANPacker(old_dbc), *args)


class FakeSubMaster(dict):
  def __init__(self, v_ego):
    super().__init__(modelV2=messaging.new_message('modelV2').modelV2, carState=car.CarState.new_message(vEgo=v_ego),
                     frogpilotPlan=custom.FrogPilotPlan.new_message())
    self.seen = {'modelV2': False, 'carState': True, 'frogpilotPlan': True}
    self.logMonoTime = {'modelV2': 0, 'carState': 0, 'frogpilotPlan': 0}
    self.recv_frame = {'carState': 0}

  def all_checks(self):
    return True


class FakePubMaster:
  def __init__(self):
    self.sent = {}

  def send(self, name, msg):
    self.sent[name] = msg


class TestFrogPilotIntegration:
  def test_radard_publishes_live_tracks(self):
    CP = get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(RADAR_TRACKS_210), radar_fw(FW_IONIQ_5), experimental_long=True)
    RI = RadarInterface(CP)
    RD = RadarD(CP.radarTimeStep, RI.delay)
    sm, pm = FakeSubMaster(20.0), FakePubMaster()
    packer = CANPacker(RADAR_TRACKS_210.dbc)

    for i in range(5):
      msgs = [packer.make_can_msg(f"RADAR_TRACK_{addr:x}", 1, {
        "1_STATE_ALT": 2, "1_LONG_DIST": 25.0, "1_LAT_DIST": 1.0, "1_REL_SPEED": -3.0,
      } if addr == 0x213 else {}) for addr in radar_track_addrs(RADAR_TRACKS_210)]
      rr = RI.update(can_strings(msgs, i * 0.05))
      assert rr is not None
      sm.logMonoTime['carState'] = sm.recv_frame['carState'] = i + 1
      RD.update(sm, rr)
      RD.publish(pm, 0.0)

    assert pm.sent['radarState'].valid
    assert len(pm.sent['radarState'].radarState.radarErrors) == 0
    live_tracks = pm.sent['liveTracks']
    assert live_tracks.valid and len(live_tracks.liveTracks) == 1
    track = live_tracks.liveTracks[0]
    # classic_modeld feeds [dRel, yRel, vRel] of each liveTracks entry to radar models
    assert (round(track.dRel, 2), round(track.yRel, 2), round(track.vRel, 2)) == (25.0, 1.0, -3.0)

  @pytest.fixture
  def frogpilot_params(self, monkeypatch, tmp_path):
    # FrogPilotVariables writes the toggles to module-level stores made at import (/dev/shm/params, /dev/shm/params_default,
    # /cache/params), which the per-test OPENPILOT_PREFIX does not isolate: point every store at this test's tmp_path
    stores = {name: Params(str(tmp_path / name)) for name in ("params", "params_cache", "params_default", "params_memory")}
    for name, store in stores.items():
      monkeypatch.setattr(frogpilot_variables, name, store)
    monkeypatch.setattr(frogpilot_variables, "Params", lambda path=None: Params(path) if path else stores["params"])
    return stores

  @pytest.mark.parametrize("tracks", [None, RADAR_TRACKS_210])
  def test_has_radar_toggle(self, frogpilot_params, tracks):
    CP = get_params(CAR.HYUNDAI_IONIQ_5, tracks_fingerprint(tracks), radar_fw(FW_IONIQ_5), experimental_long=True)
    frogpilot_params["params"].put("CarParamsPersistent", CP.to_bytes())

    toggles = frogpilot_variables.FrogPilotVariables().frogpilot_toggles
    assert toggles.has_radar == (tracks is not None)
    assert toggles.openpilot_longitudinal
    # the toggles published for other processes went to this test's store
    assert json.loads(frogpilot_params["params_memory"].get("FrogPilotToggles"))["has_radar"] == (tracks is not None)


def test_radar_track_platforms():
  assert CAR.HYUNDAI_IONIQ_5 in RADAR_TRACKS_PLATFORMS
  assert RADAR_TRACKS_PLATFORMS <= CANFD_CAR
  # tracks need camera SCC: a radar SCC platform could never use them
  assert not RADAR_TRACKS_PLATFORMS & CANFD_RADAR_SCC_CAR
