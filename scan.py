"""Read-only health check of both arms. Writes nothing; nothing moves.

For each board: is it plugged in, which COM port, do servos 1-6 answer, and
their position, supply voltage, temperature and torque state. Also flags a
supply that doesn't match the arm (12 V follower, 5 V leader) and joints that
sit outside a saved calibration's range.

Usage::

    .venv\\Scripts\\python.exe scan.py
"""

from __future__ import annotations

import json
import sys

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

from config import (FOLLOWER_CALIB, FOLLOWER_SERIAL, JOINTS, LEADER_CALIB,
                    LEADER_SERIAL, find_port)

ARMS = [
    # name, serial, expected supply range (V), calibration file
    ("follower", FOLLOWER_SERIAL, (11.0, 12.8), FOLLOWER_CALIB),
    ("leader", LEADER_SERIAL, (4.5, 5.6), LEADER_CALIB),
]


def scan(name: str, serial: str, volts_ok: tuple[float, float], calib_path) -> bool:
    port = find_port(serial)
    if port is None:
        print(f"\n[{name}] NOT CONNECTED (USB serial {serial} not found)")
        return False
    print(f"\n[{name}] {port}  (USB serial {serial})")

    bus = FeetechMotorsBus(port, {j: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100)
                                  for i, j in enumerate(JOINTS, start=1)})
    bus._connect(handshake=False)
    bus.set_baudrate(bus.default_baudrate)
    try:
        missing = [j for j in JOINTS if bus.ping(bus.motors[j].id, num_retry=2) is None]
        if missing:
            print(f"  servos not answering: {missing}. Is the arm's power supply on? "
                  "Is the jumper on B (USB-SERVO)?")
            return False

        regs = {r: bus.sync_read(r, normalize=False, num_retry=3) for r in
                ("Present_Position", "Homing_Offset", "Present_Voltage",
                 "Present_Temperature", "Torque_Enable")}
        calib = json.loads(calib_path.read_text()) if calib_path.exists() else None

        print(f"  {'joint':<14}{'pos':>6}{'homing':>8}{'volts':>7}{'temp':>6}{'torque':>8}"
              + ("   calibrated range" if calib else ""))
        ok = True
        for j in JOINTS:
            pos = regs["Present_Position"][j]
            v = regs["Present_Voltage"][j] / 10
            line = (f"  {j:<14}{pos:>6}{regs['Homing_Offset'][j]:>8}{v:>7.1f}"
                    f"{regs['Present_Temperature'][j]:>6}{'on' if regs['Torque_Enable'][j] else 'off':>8}")
            if calib:
                c = calib[j]
                flag = ""
                if c["homing_offset"] != regs["Homing_Offset"][j]:
                    flag = "  <- servo homing differs from the file: recalibrate"
                elif not c["range_min"] <= pos <= c["range_max"]:
                    flag = "  <- outside range"
                line += f"   {c['range_min']}-{c['range_max']}{flag}"
            print(line)

        volts = [regs["Present_Voltage"][j] / 10 for j in JOINTS]
        lo, hi = volts_ok
        if not all(lo <= v <= hi for v in volts):
            ok = False
            print(f"  WARNING: supply reads {min(volts):.1f}-{max(volts):.1f} V, expected "
                  f"{lo}-{hi} V for the {name}. Wrong adapter?")
        hot = [j for j in JOINTS if regs["Present_Temperature"][j] >= 55]
        if hot:
            ok = False
            print(f"  WARNING: hot servos: {hot}")
        if calib is None:
            print(f"  no calibration yet at {calib_path}")
        return ok
    finally:
        bus.port_handler.closePort()   # no torque write on the way out


def main() -> int:
    results = [scan(*arm) for arm in ARMS]
    print("\nall good" if all(results) else "\nsee above")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
