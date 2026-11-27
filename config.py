"""Which board is which, and where the calibrations live.

Boards are identified by the USB serial number of their CH343 chip, never by
COM number: Windows can renumber COM ports after a replug, and driving the
leader with the follower's calibration (or the reverse) is how arms get hurt.
"""

from __future__ import annotations

from pathlib import Path

from serial.tools import list_ports

# Waveshare Bus Servo Adapter (A) boards, by CH343 USB serial number.
# Same boards as ../so101 (see its CLAUDE.md, "Two arms, two boards").
FOLLOWER_SERIAL = "5A7C117062"   # black arm, wafer gripper, 12 V supply
LEADER_SERIAL = "5AE6082977"     # white arm, trigger handle, 5 V supply

# Calibration ids. lerobot stores them under
#   ~/.cache/huggingface/lerobot/calibration/{robots/so_follower,teleoperators/so_leader}/<id>.json
FOLLOWER_ID = "wafer_follower"
LEADER_ID = "wafer_leader"

CALIB_ROOT = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"
FOLLOWER_CALIB = CALIB_ROOT / "robots" / "so_follower" / f"{FOLLOWER_ID}.json"
LEADER_CALIB = CALIB_ROOT / "teleoperators" / "so_leader" / f"{LEADER_ID}.json"

# The wafer jaw closes toward the HIGH end of servo 6's travel (open ~2860,
# closed ~3766, measured 13 Oct), while the leader's trigger closes toward the
# LOW end. So the leader's gripper % is flipped before it drives the follower.
INVERT_GRIPPER = True

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def find_port(serial_number: str) -> str | None:
    """The COM port of the board with this USB serial number, or None."""
    for p in list_ports.comports():
        if (p.serial_number or "").upper() == serial_number.upper():
            return p.device
    return None


def require_port(serial_number: str, name: str) -> str:
    port = find_port(serial_number)
    if port is None:
        seen = ", ".join(f"{p.device} ({p.serial_number or 'no serial'})"
                         for p in list_ports.comports()) or "none"
        raise SystemExit(
            f"{name} board (USB serial {serial_number}) is not connected.\n"
            f"Serial ports seen: {seen}.\n"
            f"Check its USB-C cable is a data cable and is plugged in at both ends.")
    return port
