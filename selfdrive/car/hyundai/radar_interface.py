import math
from typing import NamedTuple

from cereal import car
from opendbc.can.parser import CANParser
from openpilot.selfdrive.car.interfaces import RadarInterfaceBase
from openpilot.selfdrive.car.hyundai.hyundaicanfd import CanBus
from openpilot.selfdrive.car.hyundai.values import DBC, HyundaiFlags, RADAR_TRACKS_PLATFORMS

Ecu = car.CarParams.Ecu

RADAR_START_ADDR = 0x500
RADAR_MSG_COUNT = 32


# Front radar object tracks on A-CAN of camera SCC CAN-FD cars (ported from sunnypilot)
class RadarTracks(NamedTuple):
  dbc: str
  start_addr: int
  msg_count: int
  msg_size: int
  slots: tuple[str, ...]  # signal prefix of each track in a message
  state: str
  valid_states: tuple[int, ...]  # measured, coasted


RADAR_TRACKS_210 = RadarTracks("hyundai_canfd_radar_210_21f_generated", 0x210, 16, 32, ("1_", "2_"), "STATE_ALT", (2, 3))
RADAR_TRACKS_3A5 = RadarTracks("hyundai_canfd_radar_3a5_3c4_generated", 0x3A5, 32, 24, ("",), "STATE", (3, 4))
RADAR_TRACKS_FREQ = 20  # Hz
# a frame missing from a cycle (dropped, or failed its checksum) keeps its tracks as estimates for this many cycles, so one
# lost frame does not restart radard's lead filter; after that they are dropped, well before the parser's ~0.5 s canError
RADAR_TRACKS_MAX_HELD_CYCLES = 1


def radar_track_addrs(tracks: RadarTracks) -> range:
  return range(tracks.start_addr, tracks.start_addr + tracks.msg_count)


def has_radar_tracks(fingerprint: dict[int, int], tracks: RadarTracks) -> bool:
  # every address of the family, with its exact CAN FD frame length
  return all(fingerprint.get(addr) == tracks.msg_size for addr in radar_track_addrs(tracks))


def radar_lat_sign(car_fw) -> float:
  # LAT_DIST direction is per radar: "NX4__ ..." radars are positive right, "CV1_ RDR ..." radars positive left.
  # openpilot's yRel is positive left, so this is the factor from LAT_DIST to yRel, or 0 if unknown
  for fw in car_fw:
    if fw.ecu != Ecu.fwdRadar or not fw.fwVersion.startswith(b"\xf1\x00"):
      continue
    tokens = fw.fwVersion[2:].split()
    if len(tokens) > 1 and tokens[1] == b"RDR":
      return 1.0
    if tokens and tokens[0].endswith(b"__"):
      return -1.0
  return 0.0


def get_radar_tracks_flags(candidate: str, fingerprint: dict[int, int], car_fw) -> int:
  # fingerprint is the A-CAN bus
  if candidate not in RADAR_TRACKS_PLATFORMS or not radar_lat_sign(car_fw):
    return 0
  if has_radar_tracks(fingerprint, RADAR_TRACKS_210):
    return HyundaiFlags.CANFD_RADAR_TRACKS.value
  if has_radar_tracks(fingerprint, RADAR_TRACKS_3A5):
    return HyundaiFlags.CANFD_RADAR_TRACKS.value | HyundaiFlags.CANFD_RADAR_TRACKS_3A5.value
  return 0


def get_radar_tracks(CP) -> RadarTracks | None:
  if not (CP.flags & HyundaiFlags.CANFD_RADAR_TRACKS):
    return None
  return RADAR_TRACKS_3A5 if CP.flags & HyundaiFlags.CANFD_RADAR_TRACKS_3A5 else RADAR_TRACKS_210


def get_radar_tracks_can_parser(CP, tracks: RadarTracks) -> CANParser:
  messages = [(f"RADAR_TRACK_{addr:x}", RADAR_TRACKS_FREQ) for addr in radar_track_addrs(tracks)]
  return CANParser(tracks.dbc, messages, CanBus(CP).ACAN)

# POC for parsing corner radars: https://github.com/commaai/openpilot/pull/24221/

def get_radar_can_parser(CP):
  if DBC[CP.carFingerprint]['radar'] is None:
    return None

  messages = [(f"RADAR_TRACK_{addr:x}", 50) for addr in range(RADAR_START_ADDR, RADAR_START_ADDR + RADAR_MSG_COUNT)]
  return CANParser(DBC[CP.carFingerprint]['radar'], messages, 1)


class RadarInterface(RadarInterfaceBase):
  def __init__(self, CP):
    super().__init__(CP)
    self.updated_messages = set()
    self.trigger_msg = RADAR_START_ADDR + RADAR_MSG_COUNT - 1
    self.track_id = 0

    self.radar_off_can = CP.radarUnavailable

    self.tracks = get_radar_tracks(CP)
    self.held_cycles: dict[int, int] = {}  # per track address: consecutive cycles its frame was missing
    self.lat_sign = radar_lat_sign(CP.carFw) if self.tracks is not None else 0.0
    if self.tracks is not None and self.lat_sign:
      self.trigger_msg = self.tracks.start_addr + self.tracks.msg_count - 1
      self.rcp = get_radar_tracks_can_parser(CP, self.tracks)
    else:
      self.tracks = None
      self.rcp = get_radar_can_parser(CP)

  def update(self, can_strings):
    if self.radar_off_can or (self.rcp is None):
      return super().update(None)

    vls = self.rcp.update_strings(can_strings)
    self.updated_messages.update(vls)

    if self.trigger_msg not in self.updated_messages:
      return None

    rr = self._update(self.updated_messages)
    self.updated_messages.clear()

    return rr

  def _update(self, updated_messages):
    ret = car.RadarData.new_message()
    if self.rcp is None:
      return ret

    if self.tracks is not None:
      return self._update_radar_tracks(ret, self.tracks, updated_messages)

    errors = []

    if not self.rcp.can_valid:
      errors.append("canError")
    ret.errors = errors

    for addr in range(RADAR_START_ADDR, RADAR_START_ADDR + RADAR_MSG_COUNT):
      msg = self.rcp.vl[f"RADAR_TRACK_{addr:x}"]

      if addr not in self.pts:
        self.pts[addr] = car.RadarData.RadarPoint.new_message()
        self.pts[addr].trackId = self.track_id
        self.track_id += 1

      valid = msg['STATE'] in (3, 4)
      if valid:
        azimuth = math.radians(msg['AZIMUTH'])
        self.pts[addr].measured = True
        self.pts[addr].dRel = math.cos(azimuth) * msg['LONG_DIST']
        self.pts[addr].yRel = 0.5 * -math.sin(azimuth) * msg['LONG_DIST']
        self.pts[addr].vRel = msg['REL_SPEED']
        self.pts[addr].aRel = msg['REL_ACCEL']
        self.pts[addr].yvRel = float('nan')

      else:
        del self.pts[addr]

    ret.points = list(self.pts.values())
    return ret

  def _update_radar_tracks(self, ret, tracks: RadarTracks, updated_messages):
    if not self.rcp.can_valid:
      ret.errors = ["canError"]
      return ret

    for addr in radar_track_addrs(tracks):
      keys = [addr * len(tracks.slots) + i for i in range(len(tracks.slots))]

      # the parser keeps a missing or corrupted frame's last values, which are not a current measurement
      if addr not in updated_messages:
        self.held_cycles[addr] = self.held_cycles.get(addr, 0) + 1
        for key in keys:
          if self.held_cycles[addr] > RADAR_TRACKS_MAX_HELD_CYCLES:
            self.pts.pop(key, None)
          elif key in self.pts:
            self.pts[key].measured = False
        continue
      self.held_cycles[addr] = 0

      msg = self.rcp.vl[f"RADAR_TRACK_{addr:x}"]
      for key, slot in zip(keys, tracks.slots, strict=True):
        # a track that drops out gets a new trackId when it comes back
        state = msg[f"{slot}{tracks.state}"]
        if state not in tracks.valid_states:
          self.pts.pop(key, None)
          continue

        if key not in self.pts:
          self.pts[key] = car.RadarData.RadarPoint.new_message()
          self.pts[key].trackId = self.track_id
          self.track_id += 1

        # coasted tracks are the radar's prediction, not a measurement
        self.pts[key].measured = state == tracks.valid_states[0]
        self.pts[key].dRel = msg[f"{slot}LONG_DIST"]
        self.pts[key].yRel = self.lat_sign * msg[f"{slot}LAT_DIST"]
        self.pts[key].vRel = msg[f"{slot}REL_SPEED"]
        # REL_ACCEL scale and REL_LAT_SPEED sign are not confirmed
        self.pts[key].aRel = float('nan')
        self.pts[key].yvRel = float('nan')

    ret.points = list(self.pts.values())
    return ret
