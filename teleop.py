r"""Leader -> follower teleoperation for the wafer-gripper arm.

`lerobot-teleoperate` would work, but on this rig it does three unsafe things
(measured in ../so101, see its CLAUDE.md): it lets the follower drive to a
stale Goal_Position left by an earlier session the moment torque comes on, its
first command jumps the follower to wherever the leader is at full speed, and
it closes the gripper at the 50% torque lerobot sets, which is a lot for a
silicon wafer. This script instead:

- finds both boards by USB serial number, not COM number;
- sets every follower goal to its present position *before* connecting, so
  torque-on holds the arm where it is;
- waits until the leader is posed like the follower (every joint within
  ENGAGE_DEG, held still ENGAGE_HOLD s) before the follower moves. The joint
  differences at that moment become this run's offsets, so nothing jumps;
- caps each joint's speed and keeps it inside its calibrated range;
- limits the gripper's torque (--grip-torque, default 25%);
- ignores a leader reading that jumps implausibly far in one cycle, and stops
  if the leader stops answering;
- on exit, ramps back to the start pose, then switches torque off.

Gripper: maps in % of each arm's calibrated range, flipped by default because
the wafer jaw closes the opposite way to the leader's trigger (config.py,
INVERT_GRIPPER). --no-invert-gripper turns that off.

Usage::

    .venv\Scripts\python.exe teleop.py --compare             # read both arms, move nothing
    .venv\Scripts\python.exe teleop.py --seconds 120         # teleoperate
"""

from __future__ import annotations

import argparse
import signal
import sys
import time

import numpy as np

# follower first: it sets the Ctrl+C environment variable before torch loads.
from follower import (BODY, close_quietly, connect as connect_follower, degree_limits,
                      make_follower, ramp_to, read_joints as read_follower)
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

from config import INVERT_GRIPPER, JOINTS, LEADER_CALIB, LEADER_ID, LEADER_SERIAL, require_port

RATE = 50.0                # Hz
MAX_SPEED_DEG = 60.0       # deg/s per body joint
MAX_SPEED_GRIP = 100.0     # % of range per second
ENGAGE_DEG = 25.0
ENGAGE_GRIP = 25.0         # %
ENGAGE_HOLD = 1.0          # s
ENGAGE_STILL = 2.0         # deg
ENGAGE_TIMEOUT = 120.0     # s
JUMP_REJECT_DEG = 15.0     # per 20 ms cycle; a hand doesn't move a joint that fast
JUMP_PERSIST = 5           # ...unless it persists this many cycles, then it's real
MAX_READ_FAILS = 25        # consecutive failed leader reads (0.5 s) -> stop
RETURN_SPEED = 30.0        # deg/s back to the start pose
PRINT_EVERY = 0.5


SHORT = {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow",
         "wrist_flex": "wflex", "wrist_roll": "roll", "gripper": "grip"}


def fmt(q: dict[str, float]) -> str:
    return "  ".join(f"{SHORT[j]} {q[j]:+7.1f}" for j in JOINTS)


def unwrap_roll(lead: dict[str, float], ref: float) -> dict[str, float]:
    """Shift the leader's wrist_roll by whole turns to land nearest `ref`.

    wrist_roll spans a full turn, and each arm's calibration puts its 0 deg
    somewhere different, so two wrists that look alike can read a whole turn
    apart (follower +149, leader -174 on 13 Oct: really 37 deg apart). Without
    this, the engage check never passes, and a leader reading that crosses the
    end of its turn would look like a 360 deg jump.
    """
    lead["wrist_roll"] += 360.0 * round((ref - lead["wrist_roll"]) / 360.0)
    return lead


# ---------------------------------------------------------------- connecting

def open_leader() -> SO101Leader:
    port = require_port(LEADER_SERIAL, "leader")
    if not LEADER_CALIB.exists():
        raise SystemExit(f"no leader calibration at {LEADER_CALIB}; run: calibrate.py leader")
    leader = SO101Leader(SO101LeaderConfig(port=port, id=LEADER_ID))
    leader.bus.connect()
    if not leader.is_calibrated:
        leader.bus.disconnect(disable_torque=False)
        raise SystemExit("the leader's servos don't match wafer_leader.json; run calibrate.py leader")
    return leader


def read_leader(leader: SO101Leader) -> dict[str, float] | None:
    try:
        return leader.bus.sync_read("Present_Position", num_retry=2)
    except Exception:
        return None


# ---------------------------------------------------------------- compare

def compare(seconds: float, invert_grip: bool) -> int:
    """Both arms side by side. Writes nothing; the follower stays limp."""
    leader = open_leader()
    robot = make_follower()
    robot.bus.connect()                    # no configure(): nothing written
    try:
        print(f"READING NOW for {seconds:.0f}s. Diff is follower - leader (deg; gripper %). "
              "Prints when something moves.", flush=True)
        seen = {"leader": {}, "follower": {}}
        printed = None
        t0 = last = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            lead = read_leader(leader)
            try:
                fol = read_follower(robot)
            except Exception:
                continue
            if lead is None:
                continue
            if invert_grip:
                lead["gripper"] = 100.0 - lead["gripper"]
            unwrap_roll(lead, fol["wrist_roll"])
            for name, q in (("leader", lead), ("follower", fol)):
                for j in JOINTS:
                    lo, hi = seen[name].get(j, (q[j], q[j]))
                    seen[name][j] = (min(lo, q[j]), max(hi, q[j]))
            now = time.perf_counter()
            moved = printed is None or max(
                max(abs(lead[j] - printed[0][j]), abs(fol[j] - printed[1][j])) for j in JOINTS) > 2.0
            if (moved and now - last >= 0.5) or now - last >= 5.0:
                diff = {j: fol[j] - lead[j] for j in JOINTS}
                print(f"t={now - t0:5.1f}s\n  leader   {fmt(lead)}\n"
                      f"  follower {fmt(fol)}\n  diff     {fmt(diff)}", flush=True)
                printed, last = (lead, fol), now
            time.sleep(0.05)
        print("\n=== range moved through during the run (min .. max) ===", flush=True)
        for name in ("leader", "follower"):
            print(f"  {name:<9}" + "  ".join(
                f"{SHORT[j]} {lo:+.0f}..{hi:+.0f}" for j, (lo, hi) in seen[name].items()),
                flush=True)
        return 0
    finally:
        robot.bus.port_handler.closePort()
        leader.bus.port_handler.closePort()


# ---------------------------------------------------------------- teleop

def wait_for_match(leader, f0, invert_grip) -> dict[str, float] | None:
    print(f"ENGAGE: pose the leader like the follower and hold still. The follower goes "
          f"live once every joint is within {ENGAGE_DEG:.0f} deg (gripper "
          f"{ENGAGE_GRIP:.0f}%) for {ENGAGE_HOLD}s.", flush=True)
    t0 = last = time.perf_counter()
    since = anchor = None
    while time.perf_counter() - t0 < ENGAGE_TIMEOUT:
        lead = read_leader(leader)
        if lead is None:
            time.sleep(0.02)
            continue
        if invert_grip:
            lead["gripper"] = 100.0 - lead["gripper"]
        unwrap_roll(lead, f0["wrist_roll"])
        diff = {j: lead[j] - f0[j] for j in JOINTS}
        ok = (all(abs(diff[j]) <= ENGAGE_DEG for j in BODY)
              and abs(diff["gripper"]) <= ENGAGE_GRIP)
        now = time.perf_counter()
        if ok and anchor and all(abs(lead[j] - anchor[j]) <= ENGAGE_STILL for j in JOINTS):
            if now - since >= ENGAGE_HOLD:
                return lead
        else:
            since, anchor = (now, lead) if ok else (None, None)
        if now - last >= 1.0:
            off = [f"{SHORT[j]} {diff[j]:+.0f}" for j in JOINTS
                   if abs(diff[j]) > (ENGAGE_GRIP if j == "gripper" else ENGAGE_DEG)]
            state = ("MATCHED - hold still" if ok
                     else "move the leader's: " + ", ".join(off))
            print(f"  [{now - t0:4.0f}s] {state}", flush=True)
            last = now
        time.sleep(0.02)
    print("the leader never matched the follower; nothing moved.", flush=True)
    return None


def teleop(seconds: float, grip_torque: int, roll_band: float | None, invert_grip: bool) -> int:
    leader = open_leader()
    leader.bus.disable_torque()            # the leader is moved by hand
    robot = connect_follower(grip_torque)
    try:
        f0 = read_follower(robot)
        print(f"follower holding at  {fmt(f0)}", flush=True)
        lead0 = wait_for_match(leader, f0, invert_grip)
        if lead0 is None:
            return 1

        limits = degree_limits()
        # Reference to the range limit for a joint resting past it, so the first
        # step lifts it onto the limit instead of leaving a dead band.
        ref = {j: float(np.clip(f0[j], *limits[j])) for j in BODY}
        offset = {j: ref[j] - lead0[j] for j in BODY}
        offset["gripper"] = 0.0
        if roll_band is not None:
            limits["wrist_roll"] = (f0["wrist_roll"] - roll_band, f0["wrist_roll"] + roll_band)
        cap = {j: MAX_SPEED_DEG / RATE for j in BODY}
        cap["gripper"] = MAX_SPEED_GRIP / RATE
        print(f"engaged. offsets (follower - leader) {fmt(offset)}", flush=True)

        cmd, accepted = dict(f0), dict(lead0)
        start = dict(f0)
        fails = suspect = jumps = clamps = 0
        period = 1.0 / RATE
        print(f"LIVE for {seconds:.0f}s (Ctrl+C to stop). Bring the leader back to the "
              "start pose before the end.", flush=True)
        t0 = last = time.perf_counter()
        warned = False
        try:
            while (elapsed := time.perf_counter() - t0) < seconds:
                loop = time.perf_counter()
                if not warned and seconds - elapsed < 10:
                    print("10 s left: bring the leader back to the start pose", flush=True)
                    warned = True
                lead = read_leader(leader)
                if lead is not None:
                    if invert_grip:
                        lead["gripper"] = 100.0 - lead["gripper"]
                    unwrap_roll(lead, accepted["wrist_roll"])
                    jump =max(abs(lead[j] - accepted[j]) for j in BODY)
                    if jump > JUMP_REJECT_DEG * 50.0 / RATE and suspect < JUMP_PERSIST:
                        suspect += 1
                        jumps += 1
                        lead = None
                    else:
                        suspect = 0
                        accepted = lead
                if lead is None:
                    fails += 1
                    if fails > MAX_READ_FAILS:
                        print("leader stopped answering; stopping", flush=True)
                        break
                    time.sleep(period)
                    continue
                fails = 0

                for j in JOINTS:
                    want = lead[j] + offset[j]
                    clipped = float(np.clip(want, *limits[j]))
                    clamps += abs(clipped - want) > 0.5
                    cmd[j] += float(np.clip(clipped - cmd[j], -cap[j], cap[j]))
                robot.send_action({f"{j}.pos": v for j, v in cmd.items()})

                if time.perf_counter() - last >= PRINT_EVERY:
                    print(f"t={elapsed:5.1f}s  cmd {fmt(cmd)}", flush=True)
                    last = time.perf_counter()
                time.sleep(max(0.0, period - (time.perf_counter() - loop)))
        except KeyboardInterrupt:
            print("\ninterrupted", flush=True)
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a 2nd Ctrl+C mid-return drops the arm
        print(f"rejected leader jumps {jumps}, range clamps {clamps}", flush=True)
        print("returning to the start pose", flush=True)
        ramp_to(robot, start, RETURN_SPEED, RATE)
        return 0
    finally:
        close_quietly(robot)               # torque off
        try:
            leader.bus.port_handler.closePort()
        except Exception:
            pass
        print("follower torque off, ports closed", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="read both arms, move nothing")
    parser.add_argument("--seconds", type=float, default=90.0)
    parser.add_argument("--grip-torque", type=int, default=250,
                        help="gripper torque limit, 0-1000 (1000 = full). Default 250. "
                             "Tune on scrap wafers.")
    parser.add_argument("--roll-band", type=float, default=None,
                        help="keep wrist_roll within this many deg of where it starts "
                             "(e.g. if a wrist camera is fitted). Default: no extra limit.")
    parser.add_argument("--invert-gripper", action=argparse.BooleanOptionalAction,
                        default=INVERT_GRIPPER,
                        help=f"flip the leader's gripper %% (default {INVERT_GRIPPER}, see config.py)")
    args = parser.parse_args()
    if not 0 < args.grip_torque <= 1000:
        parser.error("--grip-torque must be 1-1000")
    if args.compare:
        return compare(args.seconds, args.invert_gripper)
    return teleop(args.seconds, args.grip_torque, args.roll_band, args.invert_gripper)


if __name__ == "__main__":
    sys.exit(main())
