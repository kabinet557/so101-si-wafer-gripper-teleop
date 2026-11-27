r"""The arms, real or simulated, behind one small interface.

Follower: connect() / read() / read_slow() / write(goals) / set_accel(v) / close()
Leader:   read() (joint degrees, gripper %), torque off, moved by hand.

Units are lerobot's: degrees for body joints (0 = mid calibrated range),
0-100 % for the gripper.
"""

from __future__ import annotations

import time

import numpy as np

from config import JOINTS

BODY = JOINTS[:5]
COUNT_DEG = 360.0 / 4096


class RealFollower:
    kind = "real"

    def __init__(self, grip_torque: int = 250):
        self.grip_torque = grip_torque
        self.robot = None
        self.tuning: dict = {}          # {joint: {P, D, start}}, applied at connect
        self.tuning_read: dict = {}

    def connect(self) -> None:
        import follower
        self.robot = follower.connect(self.grip_torque, self.tuning)
        try:
            self.tuning_read = self.robot.read_tuning()
        except Exception:
            self.tuning_read = {}

    def read(self) -> dict[str, float]:
        return self.robot.bus.sync_read("Present_Position", num_retry=2)

    def read_slow(self) -> dict[str, dict[str, float]]:
        bus = self.robot.bus
        return {"load": bus.sync_read("Present_Load", normalize=False, num_retry=1),
                "temp": bus.sync_read("Present_Temperature", normalize=False, num_retry=1),
                "volt": bus.sync_read("Present_Voltage", normalize=False, num_retry=1)}

    def write(self, goals: dict[str, float]) -> None:
        self.robot.send_action({f"{j}.pos": v for j, v in goals.items()})

    def set_accel(self, value: int) -> None:
        """Servo-side acceleration (register 41, RAM; 0-254). lerobot sets 254;
        24 measured ~25% smoother with less lag in ../so101."""
        for m in self.robot.bus.motors:
            self.robot.bus.write("Acceleration", m, int(value), normalize=False, num_retry=3)

    def ramp_to(self, target: dict[str, float], speed: float) -> None:
        import follower
        follower.ramp_to(self.robot, target, speed)

    def close(self) -> None:
        import follower
        if self.robot is not None:
            follower.close_quietly(self.robot)
            self.robot = None


class SimFollower:
    """A follower with the faults that matter for precision, for trying the
    console safely: P-only servos that sag under gravity, gear backlash, a
    speed limit, and 4096-count encoders. Magnitudes are illustrative."""

    kind = "sim"
    tuning: dict = {}
    tuning_read: dict = {}
    BACKLASH = np.array([0.5, 0.6, 0.5, 0.4, 0.3])        # deg, total play
    SAG = np.array([0.0, 1.6, 1.0, 0.4, 0.0])             # deg at full gravity load

    def __init__(self, start=(0.0, -30.0, 40.0, 60.0, 0.0), grip=100.0):
        self.motor = np.array(start, dtype=float)          # gearbox input side
        self.out = self.motor.copy()                       # output shaft (encoder)
        self.goal = self.motor.copy()
        self.grip, self.grip_goal = grip, grip
        self.accel = 254
        self.t = time.perf_counter()
        self.wafer_at = None          # set e.g. 85.0: the jaw can't close past 85 % (holding a wafer)
        from kinematics import SO101Kinematics
        self._kin = SO101Kinematics()

    def connect(self) -> None:
        self.t = time.perf_counter()

    def _advance(self) -> None:
        now = time.perf_counter()
        dt = min(0.1, now - self.t)
        self.t = now
        # Gravity: each joint sags in whichever direction lowers the tool, in
        # proportion to how much its rotation moves the tool vertically (a
        # stand-in for the gravity torque it carries).
        dz = self._kin.jacobian(self.out)[2]                  # m/rad
        target = self.goal - self.SAG * np.sign(dz) * np.clip(np.abs(dz) / 0.25, 0, 1)
        tau = 0.04 + 0.002 * (254 - self.accel) / 254 * 20
        step = (target - self.motor) * min(1.0, dt / tau)
        vmax = 300.0 * dt
        self.motor += np.clip(step, -vmax, vmax)
        half = self.BACKLASH / 2
        self.out = np.clip(self.out, self.motor - half, self.motor + half)
        self.grip += np.clip(self.grip_goal - self.grip, -150 * dt, 150 * dt)
        if self.wafer_at is not None:                      # jaw stalls on a wafer
            self.grip = min(self.grip, self.wafer_at)

    def read(self) -> dict[str, float]:
        self._advance()
        q = np.round(self.out / COUNT_DEG) * COUNT_DEG
        return {**dict(zip(BODY, q.tolist())), "gripper": float(round(self.grip, 1))}

    def read_slow(self):
        load = (np.abs(self.goal - self.out) * 40).astype(int)
        return {"load": dict(zip(JOINTS, [*load.tolist(), 0])),
                "temp": dict(zip(JOINTS, [30] * 6)), "volt": dict(zip(JOINTS, [120] * 6))}

    def write(self, goals: dict[str, float]) -> None:
        self.goal = np.array([goals[j] for j in BODY], dtype=float)
        self.grip_goal = float(goals.get("gripper", self.grip_goal))

    def set_accel(self, value: int) -> None:
        self.accel = int(value)

    def ramp_to(self, target: dict[str, float], speed: float) -> None:
        self.motor = np.array([target[j] for j in BODY], dtype=float)
        self.out = self.motor.copy()
        self.goal = self.motor.copy()

    def close(self) -> None:
        pass


class SimLeader:
    """A leader whose joints the test (or nobody) sets; starts posed like the
    sim follower, with small calibration-like offsets, trigger pulled in."""

    kind = "sim"

    def __init__(self, start=(0.0, -30.0, 40.0, 60.0, 0.0)):
        self.q = {**dict(zip(BODY, (np.array(start) + [2.0, -4.0, 3.0, -6.0, 5.0]).tolist())),
                  "gripper": 0.0}

    def connect(self) -> None:
        pass

    def read(self) -> dict[str, float]:
        return dict(self.q)

    def close(self) -> None:
        pass


class RealLeader:
    kind = "real"

    def __init__(self):
        self.leader = None

    def connect(self) -> None:
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
        from config import LEADER_CALIB, LEADER_ID, LEADER_SERIAL, require_port
        port = require_port(LEADER_SERIAL, "leader")
        if not LEADER_CALIB.exists():
            raise SystemExit(f"no leader calibration at {LEADER_CALIB}")
        lead = SO101Leader(SO101LeaderConfig(port=port, id=LEADER_ID))
        try:
            lead.bus.connect()
            if not lead.is_calibrated:
                raise SystemExit("the leader's servos don't match wafer_leader.json")
            lead.bus.disable_torque()
        except BaseException as e:
            # Release the port, or it stays open in this process and every
            # later attempt (and any other program) gets "Access is denied"
            # (14 Oct: a connect with the leader unpowered did exactly that).
            try:
                lead.bus.port_handler.closePort()
            except Exception:
                pass
            if "Missing motor IDs" in str(e):
                raise SystemExit("the leader's servos aren't answering: is its 5 V supply on?") from e
            raise
        self.leader = lead

    def read(self) -> dict[str, float] | None:
        try:
            return self.leader.bus.sync_read("Present_Position", num_retry=1)
        except Exception:
            return None

    def close(self) -> None:
        if self.leader is not None:
            try:
                self.leader.bus.port_handler.closePort()
            except Exception:
                pass
            self.leader = None
