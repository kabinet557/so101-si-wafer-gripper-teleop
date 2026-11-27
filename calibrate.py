r"""Re-record the follower's gripper range, keeping the body calibration.

You normally don't need this: the calibrations are in calibration/ and
install.ps1 puts them where lerobot looks. Use it after changing the gripper.

The servos store their own homing offsets, and re-running `lerobot-calibrate`
would rewrite all of them (on the original PC that would also break ../so101's
calibrations and datasets). So this starts from the existing calibration file
(wafer_*.json, or ../so101's arm0 / leader0 the first time) and:

  follower: keeps the five body joints, re-records the gripper's range by
            hand (or takes --grip-range), writes the new position limits to
            servo 6 -> wafer_follower.json
  leader:   copies the source as-is -> wafer_leader.json

It refuses unless the homing offsets in the servos match the source file,
i.e. unless that calibration still describes this arm. If they don't match,
the arm needs a full `lerobot-calibrate` (see README).

Recording the gripper: torque is off, so move the jaw by hand from fully
closed to fully open (and back) a couple of times while it records.

Usage::

    .venv\Scripts\python.exe calibrate.py follower --seconds 15
    .venv\Scripts\python.exe calibrate.py follower --grip-range 2860 3766
    .venv\Scripts\python.exe calibrate.py leader
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

from config import (CALIB_ROOT, FOLLOWER_CALIB, FOLLOWER_SERIAL, JOINTS, LEADER_CALIB,
                    LEADER_SERIAL, require_port)

SOURCES = {
    "follower": CALIB_ROOT / "robots" / "so_follower" / "arm0.json",
    "leader": CALIB_ROOT / "teleoperators" / "so_leader" / "leader0.json",
}
MIN_GRIP_SPAN = 300   # counts (~26 deg); less means the jaw wasn't moved through its range


def open_bus(port: str) -> FeetechMotorsBus:
    bus = FeetechMotorsBus(port, {j: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100)
                                  for i, j in enumerate(JOINTS, start=1)})
    bus._connect(handshake=False)
    bus.set_baudrate(bus.default_baudrate)
    return bus


def check_source(bus: FeetechMotorsBus, source: dict) -> None:
    homing = bus.sync_read("Homing_Offset", normalize=False, num_retry=3)
    bad = {j: (source[j]["homing_offset"], homing[j]) for j in JOINTS
           if source[j]["homing_offset"] != homing[j]}
    if bad:
        raise SystemExit(
            "the servos' homing offsets don't match the source calibration "
            f"(file, servo): {bad}.\nThis arm needs a full calibration instead: "
            "lerobot-calibrate (see README).")


def record_gripper(bus: FeetechMotorsBus, seconds: float) -> tuple[int, int]:
    torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=3)
    if any(torque.values()):
        raise SystemExit(f"torque is on ({torque}); this script only records a limp arm. "
                         "Power-cycle the follower or run scan.py after a teleop session ends.")
    print(f"RECORDING for {seconds:.0f}s: open and close the wafer gripper by hand, "
          "fully, two or three times.", flush=True)
    lo = hi = None
    t0 = last = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        try:
            pos = bus.read("Present_Position", "gripper", normalize=False, num_retry=2)
        except Exception:
            continue
        lo = pos if lo is None else min(lo, pos)
        hi = pos if hi is None else max(hi, pos)
        if time.perf_counter() - last >= 0.5:
            print(f"  t={time.perf_counter() - t0:4.1f}s  now {pos:5d}   min {lo:5d}   "
                  f"max {hi:5d}   span {hi - lo:5d}", flush=True)
            last = time.perf_counter()
        time.sleep(0.02)
    if lo is None or hi - lo < MIN_GRIP_SPAN:
        raise SystemExit(f"gripper only moved {0 if lo is None else hi - lo} counts; "
                         "nothing saved. Run again and move the jaw fully open and closed.")
    return lo, hi


def calibrate(arm: str, seconds: float, grip_range: tuple[int, int] | None = None) -> int:
    serial, target = ((FOLLOWER_SERIAL, FOLLOWER_CALIB) if arm == "follower"
                      else (LEADER_SERIAL, LEADER_CALIB))
    src_path = target if target.exists() else SOURCES[arm]
    if not src_path.exists():
        raise SystemExit(f"no calibration at {target} or {src_path}; run install.ps1, "
                         "or a full lerobot-calibrate")
    source = json.loads(src_path.read_text())
    port = require_port(serial, arm)

    bus = open_bus(port)
    try:
        check_source(bus, source)
        calib = json.loads(json.dumps(source))
        if arm == "follower":
            lo, hi = grip_range or record_gripper(bus, seconds)
            if not 0 <= lo < hi <= 4095 or hi - lo < MIN_GRIP_SPAN:
                raise SystemExit(f"bad gripper range {lo}-{hi}")
            old = source["gripper"]
            calib["gripper"]["range_min"], calib["gripper"]["range_max"] = lo, hi
            # Servo 6 clamps every goal to its own Min/Max_Position_Limit, so the
            # new range has to be written to it too. disable_torque also unlocks
            # the EEPROM; torque was already off.
            bus.disable_torque("gripper")
            bus.write("Min_Position_Limit", "gripper", lo, normalize=False, num_retry=3)
            bus.write("Max_Position_Limit", "gripper", hi, normalize=False, num_retry=3)
            got = (bus.read("Min_Position_Limit", "gripper", normalize=False, num_retry=3),
                   bus.read("Max_Position_Limit", "gripper", normalize=False, num_retry=3))
            if got != (lo, hi):
                raise SystemExit(f"servo 6 limits read back as {got}, wrote {(lo, hi)}")
            print(f"gripper range {old['range_min']}-{old['range_max']} -> {lo}-{hi}",
                  flush=True)
    finally:
        bus.port_handler.closePort()

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        backup = target.with_name(f"{target.stem}.{time.strftime('%Y%m%d_%H%M%S')}.json")
        target.rename(backup)
        print(f"previous calibration kept as {backup.name}", flush=True)
    target.write_text(json.dumps(calib, indent=4))
    print(f"saved {target}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arm", choices=["follower", "leader"])
    parser.add_argument("--seconds", type=float, default=15.0,
                        help="how long to record the gripper range (follower only)")
    parser.add_argument("--grip-range", type=int, nargs=2, metavar=("OPEN", "CLOSED"),
                        help="set the follower gripper's range directly (servo counts, low "
                             "high) instead of recording it, e.g. from end stops measured "
                             "by repeated holds")
    args = parser.parse_args()
    return calibrate(args.arm, args.seconds,
                     tuple(sorted(args.grip_range)) if args.grip_range else None)


if __name__ == "__main__":
    sys.exit(main())
