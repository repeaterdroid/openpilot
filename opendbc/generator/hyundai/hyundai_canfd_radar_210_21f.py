#!/usr/bin/env python3
import os

# Front radar object tracks on A-CAN of Hyundai/Kia/Genesis CAN-FD cars, 0x210-0x21F family (two tracks per 32-byte message).
# Layout ported from sunnypilot/opendbc (hkg-canfd-radar-tracks, hyundai_radar_210_21f.py).
#
# The "hyundai_canfd" file prefix makes the CAN parser validate CHECKSUM with the HKG CAN-FD CRC
# (CRC-16/XMODEM over bytes 2.., then the CAN address as data ID, then a length-dependent XOR),
# which matches known-good radar frames. The 8-bit cycle counter is deliberately not named COUNTER:
# some radars repeat and skip it while frames arrive every cycle, so it must not be counter-checked.

if __name__ == "__main__":
  dbc_name = os.path.basename(__file__).replace(".py", ".dbc")
  hyundai_path = os.path.dirname(os.path.realpath(__file__))
  with open(os.path.join(hyundai_path, dbc_name), "w", encoding='utf-8') as f:
    f.write("""
VERSION ""


NS_ :
    NS_DESC_
    CM_
    BA_DEF_
    BA_
    VAL_
    CAT_DEF_
    CAT_
    FILTER
    BA_DEF_DEF_
    EV_DATA_
    ENVVAR_DATA_
    SGTYPE_
    SGTYPE_VAL_
    BA_DEF_SGTYPE_
    BA_SGTYPE_
    SIG_TYPE_REF_
    VAL_TABLE_
    SIG_GROUP_
    SIG_VALTYPE_
    SIGTYPE_VALTYPE_
    BO_TX_BU_
    BA_DEF_REL_
    BA_REL_
    BA_DEF_DEF_REL_
    BU_SG_REL_
    BU_EV_REL_
    BU_BO_REL_
    SG_MUL_VAL_

BS_:

BU_: XXX
    """)

    # two tracks per message, 32 total
    for a in range(0x210, 0x210 + 16):
      f.write(f"""
BO_ {a} RADAR_TRACK_{a:x}: 32 RADAR
 SG_ CHECKSUM : 0|16@1+ (1,0) [0|65535] "" XXX
 SG_ CYCLE_COUNTER : 16|8@1+ (1,0) [0|255] "" XXX
 SG_ 1_STATE_ALT : 25|2@0+ (1,0) [0|3] "" XXX
 SG_ 1_MOTION_STATE : 29|3@0+ (1,0) [0|4] "" XXX
 SG_ 1_TRACK_QUALITY : 38|7@0+ (1,0) [0|127] "" XXX
 SG_ 1_AGE : 47|8@0+ (1,0) [0|255] "" XXX
 SG_ 1_COAST_AGE : 51|4@0+ (1,0) [0|15] "" XXX
 SG_ 1_STATE : 54|3@0+ (1,0) [0|7] "" XXX
 SG_ 1_RCS : 63|8@0- (1,0) [-128|127] "" XXX
 SG_ 1_LONG_DIST : 64|12@1+ (0.05,0) [0|204.75] "m" XXX
 SG_ 1_LAT_DIST : 76|12@1- (0.05,0) [-102.4|102.35] "m" XXX
 SG_ 1_REL_SPEED : 88|14@1- (0.01,0) [-81.92|81.91] "m/s" XXX
 SG_ 1_NEW_SIGNAL_4 : 102|2@1+ (1,0) [0|2] "" XXX
 SG_ 1_REL_LAT_SPEED : 104|13@1- (0.01,0) [-40.96|40.95] "m/s" XXX
 SG_ 1_REL_ACCEL : 118|10@1- (0.05,0) [-25.6|25.55] "m/s^2" XXX
 SG_ 1_NEW_SIGNAL_18 : 129|2@0+ (1,0) [0|1] "" XXX
 SG_ 1_OBJECT_ID : 135|6@0+ (1,0) [0|63] "" XXX
 SG_ 2_NEW_SIGNAL_18 : 137|2@0+ (1,0) [0|1] "" XXX
 SG_ 2_OBJECT_ID : 143|6@0+ (1,0) [0|63] "" XXX
 SG_ 2_STATE_ALT : 153|2@0+ (1,0) [0|3] "" XXX
 SG_ 2_MOTION_STATE : 157|3@0+ (1,0) [0|4] "" XXX
 SG_ 2_TRACK_QUALITY : 166|7@0+ (1,0) [0|127] "" XXX
 SG_ 2_AGE : 175|8@0+ (1,0) [0|255] "" XXX
 SG_ 2_COAST_AGE : 179|4@0+ (1,0) [0|15] "" XXX
 SG_ 2_STATE : 182|3@0+ (1,0) [0|7] "" XXX
 SG_ 2_RCS : 191|8@0- (1,0) [-128|127] "" XXX
 SG_ 2_LONG_DIST : 192|12@1+ (0.05,0) [0|204.75] "m" XXX
 SG_ 2_LAT_DIST : 204|12@1- (0.05,0) [-102.4|102.35] "m" XXX
 SG_ 2_REL_SPEED : 216|14@1- (0.01,0) [-81.92|81.91] "m/s" XXX
 SG_ 2_NEW_SIGNAL_4 : 230|2@1+ (1,0) [0|2] "" XXX
 SG_ 2_REL_LAT_SPEED : 232|13@1- (0.01,0) [-40.96|40.95] "m/s" XXX
 SG_ 2_REL_ACCEL : 246|10@1- (0.05,0) [-25.6|25.55] "m/s^2" XXX

VAL_ {a} 1_STATE_ALT 0 "EMPTY" 1 "TENTATIVE" 2 "MEASURED" 3 "COASTED" ;
VAL_ {a} 2_STATE_ALT 0 "EMPTY" 1 "TENTATIVE" 2 "MEASURED" 3 "COASTED" ;
VAL_ {a} 1_MOTION_STATE 0 "UNKNOWN" 1 "STATIONARY" 2 "MOVING" 3 "STOPPED" 4 "ONCOMING" ;
VAL_ {a} 2_MOTION_STATE 0 "UNKNOWN" 1 "STATIONARY" 2 "MOVING" 3 "STOPPED" 4 "ONCOMING" ;
VAL_ {a} 1_STATE 0 "EMPTY" 1 "TENTATIVE_1" 2 "TENTATIVE_2" 3 "MEASURED" 4 "COASTED" 7 "UNRESOLVED_TENTATIVE" ;
VAL_ {a} 2_STATE 0 "EMPTY" 1 "TENTATIVE_1" 2 "TENTATIVE_2" 3 "MEASURED" 4 "COASTED" 7 "UNRESOLVED_TENTATIVE" ;
""")
      f.write(f'CM_ SG_ {a} CHECKSUM "16-bit HKG CAN-FD checksum using the CAN address as the data ID.";\n')
      f.write(f'CM_ SG_ {a} CYCLE_COUNTER "8-bit transmit-cycle counter. Not named COUNTER: some radars repeat and skip it while frames ' +
              'arrive every cycle, so it is not counter-checked.";\n')
