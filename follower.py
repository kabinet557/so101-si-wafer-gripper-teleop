r"""The follower arm, connected safely, for teleop and for closed-loop control.

Everything that commands the follower should go through here, so the hazards
found in ../so101 are handled in one place:

- **Stale goals.** lerobot's connect() ends by switching torque on, and a servo
  with torque on drives to its stored Goal_Position: whatever the last session
  left there (167 deg on wrist_roll was measured). `connect()` sets every goal
  to the present position first.
- **Connecting sags the arm.** configure() rewrites registers with torque off,
  so the arm drops a few cm and anything in the gripper falls. Connect once per
  task, never while holding a wafer.
- **Gripper force.** lerobot sets the jaw to 50% torque; `connect()` lowers the
  live limit (Torque_Limit) to `grip_torque` (default 25%).
- **Torque off = limp.** `close()` releases torque and the arm drops from
  wherever it is. `FollowerArm.home()` first.

Joint units are lerobot's: degrees for the five body joints (0 = midpoint of
each calibrated range), 0-100 % for the gripper (0 = open, 100 = closed on the
wafer jaw).

Closed-loop use::

    from follower import FollowerArm
    with FollowerArm() as arm:            # connects, holds where it is
        q = arm.read()                    # {"shoulder_pan": deg, ..., "gripper": %}
        arm.move_to({**q, "wrist_flex": q["wrist_flex"] + 10}, speed=20)
        for _ in range(100):              # streaming: each call moves at most
            arm.step(target)              #   max_speed/rate per joint
            time.sleep(1 / 50)
        arm.home()                        # back to where it started
                                          # torque off on exit
"""

from __future__ import annotations

import json
import os
import time

# Before torch loads (lerobot imports it): otherwise Intel OpenMP aborts the
# process on Ctrl+C and the arm is dropped wherever it is.
os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")

import numpy as np

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from config import FOLLOWER_CALIB, FOLLOWER_ID, FOLLOWER_SERIAL, JOINTS, require_port

BODY = JOINTS[:5]
LIMIT_MARGIN = 2.0        # deg kept clear of each calibrated end
DEFAULT_GRIP_TORQUE = 250  # of 1000


# Servo position-loop settings lerobot leaves on these servos (read 14 Oct).
STOCK_TUNING = {"P": 16, "D": 32, "start": 16}


class TunedFollower(SO101Follower):
    """SO101Follower whose configure() also sets per-joint servo tuning.

    lerobot's configure() writes the same P/I/D to every servo inside one
    torque-off window (the moment the arm sags on connect). This does the same
    writes, per joint, plus Minimum_Startup_Force, in that same window, so
    tuning costs no extra drop. These registers are EEPROM: they can only be
    written with torque off, i.e. at connect.

    Minimum_Startup_Force is written as ONE byte at address 24. lerobot's
    table calls it 2 bytes, and a community memory map puts a separate
    integral limit at 25; a 1-byte write leaves 25 alone either way.
    """

    tuning: dict = {}

    def configure(self) -> None:
        from lerobot.motors.feetech import OperatingMode
        with self.bus.torque_disabled():
            self.bus.configure_motors()
            for motor in self.bus.motors:
                tn = {**STOCK_TUNING, **self.tuning.get(motor, {})}
                self.bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
                self.bus.write("P_Coefficient", motor, int(tn["P"]))
                self.bus.write("I_Coefficient", motor, 0)
                self.bus.write("D_Coefficient", motor, int(tn["D"]))
                if motor == "gripper":
                    self.bus.write("Max_Torque_Limit", motor, 500)
                    self.bus.write("Protection_Current", motor, 250)
                    self.bus.write("Overload_Torque", motor, 25)
                mid = self.bus.motors[motor].id
                for _ in range(3):
                    _, err = self.bus.packet_handler.write1ByteTxRx(self.bus.port_handler, mid, 24,
                                                                    int(tn["start"]))
                    v, res, _ = self.bus.packet_handler.read1ByteTxRx(self.bus.port_handler, mid, 24)
                    if res == 0 and v == int(tn["start"]):
                        break

    def read_tuning(self) -> dict:
        """What the servos actually hold: {joint: {P, D, start}}."""
        out = {}
        ph, port = self.bus.packet_handler, self.bus.port_handler
        for motor, m in self.bus.motors.items():
            vals = {}
            for name, addr in (("P", 21), ("D", 22), ("start", 24)):
                v, res, _ = ph.read1ByteTxRx(port, m.id, addr)
                vals[name] = v if res == 0 else None
            out[motor] = vals
        return out


def make_follower(tuning: dict | None = None) -> SO101Follower:
    port = require_port(FOLLOWER_SERIAL, "follower")
    if not FOLLOWER_CALIB.exists():
        raise SystemExit(f"no follower calibration at {FOLLOWER_CALIB}; run install.ps1 "
                         "(copies calibration/) or calibrate.py follower")
    robot = TunedFollower(SO101FollowerConfig(port=port, id=FOLLOWER_ID))
    robot.tuning = tuning or {}
    return robot


def degree_limits(calib_path=FOLLOWER_CALIB) -> dict[str, tuple[float, float]]:
    """Each joint's safe range: body joints in lerobot degrees (0 = range
    midpoint) less LIMIT_MARGIN, gripper 0-100 %."""
    calib = json.loads(calib_path.read_text())
    out = {}
    for j in BODY:
        lo, hi = calib[j]["range_min"], calib[j]["range_max"]
        mid = (lo + hi) / 2
        out[j] = ((lo - mid) * 360 / 4095 + LIMIT_MARGIN, (hi - mid) * 360 / 4095 - LIMIT_MARGIN)
    out["gripper"] = (0.0, 100.0)
    return out


def align_goals_to_present(robot: SO101Follower) -> None:
    """Make every stored goal the present position, before lerobot connects.

    Writing Goal_Position also switches torque on, so each motor's previous
    torque state is put back afterwards.
    """
    bus = robot.bus
    bus.connect(handshake=False)
    try:
        was_on = bus.sync_read("Torque_Enable", normalize=False, num_retry=3)
        present = bus.sync_read("Present_Position", normalize=False, num_retry=3)
        bus.sync_write("Goal_Position", present, normalize=False)
        off = [m for m, on in was_on.items() if not on]
        if off:
            bus.sync_write("Torque_Enable", {m: 0 for m in off}, normalize=False)
    finally:
        bus.disconnect(disable_torque=False)


def read_joints(robot: SO101Follower) -> dict[str, float]:
    return robot.bus.sync_read("Present_Position", num_retry=3)


def connect(grip_torque: int = DEFAULT_GRIP_TORQUE, tuning: dict | None = None) -> SO101Follower:
    """Connect with stale goals cleared and the gripper's torque limited; the
    arm holds where it is. Retries, because the Feetech bus drops the odd
    status packet during configure(); a failed attempt releases the port."""
    for attempt in range(1, 4):
        robot = make_follower(tuning)
        try:
            align_goals_to_present(robot)
            robot.connect(calibrate=False)
            if not robot.is_calibrated:
                raise SystemExit("the follower's servos don't match wafer_follower.json; "
                                 "run calibrate.py follower")
            # configure() sets Max_Torque_Limit (EEPROM) to 50%, but the live
            # limit is the RAM copy, Torque_Limit; set that directly.
            robot.bus.write("Torque_Limit", "gripper", grip_torque, normalize=False, num_retry=5)
            q = read_joints(robot)
            robot.send_action({f"{j}.pos": v for j, v in q.items()})   # hold here
            return robot
        except SystemExit:
            close_quietly(robot)
            raise
        except Exception as e:
            close_quietly(robot)
            if "Missing motor IDs" in str(e):
                raise SystemExit("the follower's servos aren't answering: is its 12 V supply on?") from e
            print(f"follower connect attempt {attempt}/3 failed: {e}", flush=True)
            time.sleep(2.0)
    raise SystemExit("could not connect to the follower")


def close_quietly(robot) -> None:
    """Torque off and release the port, swallowing errors (used on failure paths)."""
    try:
        robot.disconnect()
        return
    except Exception:
        pass
    try:
        robot.bus.port_handler.closePort()
    except Exception:
        pass


def ramp_to(robot, target: dict[str, float], speed: float, rate: float = 50.0) -> None:
    """Every joint from where it is to `target`, smoothly, the furthest body
    joint moving at about `speed` deg/s (at least 1.5 s overall)."""
    start = read_joints(robot)
    goal = {**start, **target}
    dist = max(abs(start[j] - goal[j]) for j in BODY)
    n = max(1, int(max(1.5, dist / speed) * rate))
    for i in range(1, n + 1):
        a = i / n
        a = a * a * (3 - 2 * a)
        robot.send_action({f"{j}.pos": start[j] + (goal[j] - start[j]) * a for j in JOINTS})
        time.sleep(1.0 / rate)
    time.sleep(0.4)


class FollowerArm:
    """The follower for closed-loop control: clamped, speed-limited commands.

    `step()` is for streaming targets from a control loop: each call moves
    every joint at most max_speed/rate toward the target, inside its
    calibrated range. `move_to()` is a blocking point-to-point move.
    """

    def __init__(self, grip_torque: int = DEFAULT_GRIP_TORQUE, max_speed: float = 60.0,
                 max_grip_speed: float = 100.0, rate: float = 50.0):
        self.grip_torque, self.rate = grip_torque, rate
        self.cap = {j: max_speed / rate for j in BODY}
        self.cap["gripper"] = max_grip_speed / rate
        self.limits = degree_limits()
        self.robot: SO101Follower | None = None
        self.start: dict[str, float] = {}
        self.cmd: dict[str, float] = {}

    def connect(self) -> "FollowerArm":
        self.robot = connect(self.grip_torque)
        self.start = read_joints(self.robot)
        self.cmd = dict(self.start)
        return self

    def read(self) -> dict[str, float]:
        return read_joints(self.robot)

    def clamp(self, q: dict[str, float]) -> dict[str, float]:
        return {j: float(np.clip(q[j], *self.limits[j])) for j in q}

    def step(self, target: dict[str, float]) -> dict[str, float]:
        """One rate-limited, clamped step toward `target` (any subset of joints).
        Returns the command sent."""
        goal = self.clamp({**self.cmd, **target})
        for j in JOINTS:
            self.cmd[j] += float(np.clip(goal[j] - self.cmd[j], -self.cap[j], self.cap[j]))
        self.robot.send_action({f"{j}.pos": v for j, v in self.cmd.items()})
        return dict(self.cmd)

    def move_to(self, target: dict[str, float], speed: float = 30.0) -> None:
        goal = self.clamp({**self.read(), **target})
        ramp_to(self.robot, goal, speed, self.rate)
        self.cmd = self.read()

    def home(self, speed: float = 30.0) -> None:
        """Back to the pose it was in when connected."""
        self.move_to(self.start, speed)

    def close(self) -> None:
        if self.robot is not None:
            close_quietly(self.robot)
            self.robot = None

    def __enter__(self) -> "FollowerArm":
        return self.connect()

    def __exit__(self, *exc) -> None:
        self.close()
