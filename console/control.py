r"""The control loop, in two modes.

COARSE  The follower mirrors the leader joint for joint (the method teleop.py
        has used on the arm). Entering it, the follower holds until the
        leader is posed like it (every joint within ENGAGE_DEG, held still
        ENGAGE_HOLD s); the differences then become offsets, so nothing jumps.
        Speed-capped, range-clamped, implausible leader readings ignored.

FINE    Tool-space control from the keyboard (steps) and a game controller
        (analog velocity), with constraints. Each cycle (50 Hz):

          inputs      -> GOAL (tool position + wafer normal)
          constraints  axis locks, level lock, floor
          smoothing    a vector speed/acceleration limiter moves the SETPOINT
                       toward the goal in a straight line, then two
                       first-order low-pass stages (tau) -> COMMAND
          IK           position + normal -> 5 joints, warm-started; refuses
                       unreachable targets, joint jumps, and steps that run
                       fast into the straight-elbow edge of reach
          precision    optional droop correction: integrate each joint's
                       encoder error into its sent goal

        Everything done in FINE is RECORDED from the moment it is entered.
        REVERSE plays that recording backwards to where FINE started,
        gripper included (an open becomes a close), and never moves on while
        the jaw is still closing: it waits until the jaw reaches its command
        or stalls (on the wafer).

Safety: joint range clamp, gripper torque limit, controller-input dead-man
(velocity commands expire after 0.25 s), UI heartbeat, hold on any error.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import traceback
from dataclasses import asdict, dataclass

import numpy as np

import measure
from cartesian import Z_UP, ToolIK, angle_deg, rotate, unit
from config import JOINTS
from follower import degree_limits
from measure import Live, RunLog, Settled, append_tuning, load_tuning
import motion_model

BODY = JOINTS[:5]
RATE = 50.0
DT = 1.0 / RATE

# Near an awkward pose (elbow almost straight, arm fully folded) a small tool
# step needs big joint steps. Rather than refuse such steps, FINE slows the
# tool down so no joint exceeds JOINT_SPEED_MAX. An earlier guard refused
# steps by the IK's conditioning, but that measure is near zero everywhere
# when the wafer normal lies along the wrist-roll axis (it did, all session,
# on 14 Oct: 0.002-0.004), so it blocked moves in perfectly good poses.
JOINT_SPEED_MAX = 25.0        # deg/s, any joint, FINE
BRANCH_JUMP_DEG = 3.0         # a bigger one-cycle change is an IK branch flip: refuse

# COARSE engage / follow (same values as teleop.py)
ENGAGE_DEG, ENGAGE_GRIP, ENGAGE_HOLD, ENGAGE_STILL = 25.0, 25.0, 1.0, 2.0
COARSE_DEG_S, COARSE_GRIP_S = 60.0, 150.0
JUMP_REJECT_DEG, JUMP_PERSIST, MAX_READ_FAILS = 15.0, 5, 25


@dataclass
class Params:
    v_max: float = 10.0           # mm/s, FINE setpoint speed limit
    a_max: float = 60.0           # mm/s^2, FINE setpoint acceleration limit
    tau: float = 0.05             # s, each of the two smoothing stages
    w_max: float = 10.0           # deg/s, normal (tilt) rotation speed
    jog_step: float = 0.5         # mm per key press (Shift: /10)
    rot_step: float = 0.5         # deg per key press (Shift: /10)
    pad_speed: float = 2.0        # mm/s at full stick
    hold_speed: float = 2.0       # mm/s while a move key is held (Shift: /10)
    orbit_step: float = 0.5       # deg per orbit key press (Shift: /10)
    orbit_speed: float = 2.0      # deg/s orbiting while held / at full stick
    servo_accel: int = 24         # servo Acceleration register, 0-254
    droop_comp: bool = False      # integrate joint error into the sent goal
    ki: float = 1.5               # 1/s, droop integrator rate
    droop_deadband: float = 0.06  # deg, below one encoder count
    droop_limit: float = 4.0      # deg, max correction per joint
    approach_mm: float = 10.0     # saved-pose moves: arrive from this far above
    approach_speed: float = 3.0   # mm/s for the last approach_mm
    grip_speed: float = 40.0      # %/s in FINE (and reverse)
    rev_v: float = 4.0            # mm/s, reverse peak tool speed
    rev_a: float = 15.0           # mm/s^2, reverse peak acceleration
    rev_jv: float = 8.0           # deg/s, reverse peak speed of any joint
    lookahead: float = 0.10       # s, reverse commands this far ahead (servo lag)
    trigger_grip: bool = True     # COARSE: leader trigger drives the gripper
    motion_ff: bool = True        # FINE: feed-forward for servo lag + backlash (motion_model.py)
    # servo position-loop tuning for the gravity-loaded joints (lift, elbow,
    # wrist flex); EEPROM, applied at the next Connect. Stock = 16 / 32 / 16.
    tune_p: int = 16
    tune_d: int = 32
    tune_start: int = 16


class Controller:
    def __init__(self, follower, leader_factory=None):
        self.f = follower
        self.leader_factory = leader_factory
        self.leader = None
        self.p = Params()
        self.cmdq: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.snapshot: dict = {"connected": False}
        self.events: list[str] = []
        self.stop_flag = threading.Event()

        self.ik: ToolIK | None = None
        self.connected = False
        self.mode = "fine"            # "coarse" | "fine"
        self.source = "hold"          # FINE: hold | keys | pad | goto | test | reverse
        self.ui_seen = time.perf_counter()
        self.locks = {"f": None, "s": None, "z": None}   # reach (m), heading (rad), height (m)
        self.level = False
        self.floor = None
        self.flat_taught = False
        self.poses = self._load_json(measure.MEAS / "poses.json", {})
        self.waypoints: list = []
        self.test = None
        self.coarse: dict = {}
        self.rec: dict | None = None
        self.play: dict | None = None
        self.vel = np.zeros(3)
        self.vel_grip = 0.0
        self.vel_w = 0.0
        self.vel_until = 0.0
        self._e0 = 0.0
        self.ff = motion_model.FeedForward()
        self.ff_model = motion_model.load(measure.MEAS / 'motion_model.json')
        if self.ff_model:
            self.ff.load(self.ff_model)
        self.base_c = np.zeros(2)
        self.live = Live(RATE)
        self.settled = Settled()
        self.log: RunLog | None = None
        self.slow = {"load": {}, "temp": {}}
        self.warn = None
        self.hint = None
        self.loop_hz = 0.0
        self.trail_act: list = []
        self.trail_cmd: list = []
        self.grip_act = 0.0
        self._grip_hist: list = []

    # ------------------------------------------------------------ utilities
    @staticmethod
    def _load_json(path, default):
        try:
            return json.loads(path.read_text())
        except Exception:
            return default

    def event(self, msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.events = (self.events + [f"{stamp} {msg}"])[-40:]
        print(f"[console] {msg}", flush=True)

    def submit(self, cmd: dict) -> None:
        self.cmdq.put(cmd)

    # ------------------------------------------------------------ connect
    def _connect(self) -> None:
        if self.connected:
            return
        self.event(f"connecting {self.f.kind} follower (it may sag briefly)")
        self.f.tuning = {j: {"P": self.p.tune_p, "D": self.p.tune_d, "start": self.p.tune_start}
                         for j in ("shoulder_lift", "elbow_flex", "wrist_flex")}
        self.f.connect()
        tr = getattr(self.f, "tuning_read", {})
        if tr:
            self.event("servo tuning in effect: " + ", ".join(
                f"{j.split('_')[-1]} P{v.get('P')} D{v.get('D')} start{v.get('start')}" for j, v in tr.items()
                if j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")))
        self.ik = ToolIK(degree_limits())
        flat = self._load_json(measure.MEAS / "flat.json", None)
        if flat:
            self.ik.n_tool = np.array(flat["n_tool"])
            self.flat_taught = True
        q = self.f.read()
        self.f.set_accel(self.p.servo_accel)
        self.q_act = np.array([q[j] for j in BODY])
        # Start inside the IK's limits even if the arm rests a little past one
        # (13 Oct: elbow at 95.30 deg against a 94.88 limit, folded against
        # itself). Starting from the raw reading froze the console.
        self.q_cmd = np.clip(self.q_act, self.ik.lo, self.ik.hi)
        # Where the base turns: shoulder_pan's axis is 38.8 mm in front of the
        # model's origin. Everything "around the base" (sideways, orbit,
        # locks, the held normal turning with the arm) is measured from here;
        # measured from the origin, a 5 deg orbit came out 3.4 mm off (sim, 14 Oct).
        self.base_c = np.array(self.ik.kin.joints["shoulder_pan"]["T"][:2, 3], dtype=float)
        # +1 if positive shoulder_pan turns the arm anticlockwise seen from above
        self.pan_sign = 1.0 if self.ik.kin.jacobian_pose(self.q_cmd)[5, 0] > 0 else -1.0
        self.integ = np.zeros(5)
        self.q_sent = self.q_cmd.copy()
        self._sync_cartesian()
        self.grip_goal = self.grip_cmd = self.grip_act = float(q["gripper"])
        self.start_q = {**{j: float(self.q_act[i]) for i, j in enumerate(BODY)},
                        "gripper": self.grip_cmd}
        self.connected = True
        self.log = RunLog(self.f.kind)
        self._enter_fine(quiet=True)
        self.event(f"follower connected; FINE, holding. Run log: {self.log.path.name}")

    def _sync_cartesian(self) -> None:
        """Make the tool-space state agree with q_cmd (after COARSE moves)."""
        p, n = self.ik.fk(self.q_cmd)
        self.p_goal, self.p_sp, self.p_lp1, self.p_cmd = p.copy(), p.copy(), p.copy(), p.copy()
        self.v_sp = np.zeros(3)
        self.n_goal, self.n_cmd = n.copy(), n.copy()

    def _connect_leader(self) -> None:
        if self.leader is not None:
            return
        if self.leader_factory is None:
            self.event("no leader available")
            return
        lead = self.leader_factory()
        lead.connect()
        self.leader = lead
        self.event("leader connected (torque off)")

    def _release(self, return_home: bool) -> None:
        if not self.connected:
            return
        if return_home:
            self.event("returning to the start pose, then releasing torque")
            self.f.ramp_to(self.start_q, 20.0)
        self.f.close()
        self.connected = False
        if self.log:
            self.log.close()
        self.event("follower torque OFF (limp)")

    # ------------------------------------------------------------ modes
    def _enter_coarse(self) -> None:
        if self.leader is None:
            self._connect_leader()
            if self.leader is None:
                return
        self._stop_fine_motion()
        self.integ[:] = 0                      # fine-pose corrections don't apply to big moves
        self.mode = "coarse"
        self.coarse = {"phase": "engaging", "since": None, "anchor": None, "t0": time.perf_counter(),
                       "fails": 0, "suspect": 0}
        self.event("COARSE: pose the leader like the follower and hold it still")

    def _enter_fine(self, quiet=False) -> None:
        if self.mode == "coarse":
            self._sync_cartesian()
        self.mode = "fine"
        self.source = "hold"
        self.waypoints, self.test, self.play = [], None, None
        self.ff.reset(self.q_cmd)
        if not self.flat_taught:
            self.ik.hold_current(self.q_cmd)          # pin wrist roll (see cartesian.hold_current)
            _, n = self.ik.fk(self.q_cmd)
            self.n_cmd, self.n_goal = n.copy(), n.copy()
        if self.level:
            self.n_goal = Z_UP.copy()
        self._new_recording()
        if not quiet:
            self.event("FINE: keyboard / controller. Recording from here (Reverse returns here).")

    def _new_recording(self) -> None:
        self.rec = {"start": {"p": self.p_cmd.copy(), "n": self.n_cmd.copy(), "g": self.grip_cmd},
                    "s": [(0.0, self.p_cmd.copy(), self.n_cmd.copy(), self.grip_cmd, self.q_cmd.copy())],
                    "t0": time.perf_counter()}

    def _stop_fine_motion(self) -> None:
        self.waypoints, self.test = [], None
        if self.play:
            self._abort_reverse()
        self.vel[:] = 0
        self.vel_grip = 0.0
        self.vel_w = 0.0

    # ------------------------------------------------------------ commands
    def _handle(self, c: dict) -> None:
        t = c.get("type")
        self.ui_seen = time.perf_counter()
        if t == "heartbeat":
            return
        if t in ("jog", "tilt", "pose_goto", "test_ab", "hold", "reverse", "mode"):
            self.warn = None                      # a warning stays up until you act
        if t == "connect":
            return self._connect()
        if t == "connect_leader":
            return self._connect_leader()
        if t == "set":
            for k, v in c.get("values", {}).items():
                if hasattr(self.p, k):
                    typ = type(getattr(self.p, k))
                    setattr(self.p, k, typ(v) if typ is not bool else bool(v))
                    if k == "servo_accel" and self.connected:
                        self.f.set_accel(self.p.servo_accel)
                    if k == "droop_comp" and not v and self.connected:
                        self.integ[:] = 0
            return
        if t == "pose_delete":
            self.poses.pop(c["name"], None)
            return self._save_poses()
        if not self.connected:
            self.event(f"'{t}' ignored: follower not connected")
            return
        if t == "release":
            return self._release(bool(c.get("home", True)))
        if t == "mode":
            return self._enter_coarse() if c["mode"] == "coarse" else self._enter_fine()
        if t == "hold":
            if self.mode == "coarse":
                self._enter_fine()                # HOLD from coarse: stop following, stay put
            else:
                self._hold("hold")
            return
        if t in ("grip", "lock", "level", "teach_flat", "floor", "pose_save"):
            return self._handle_common(t, c)
        if self.mode != "fine":
            if t != "vel":                        # stick input in COARSE: just ignore it
                self.event(f"'{t}' needs FINE mode")
            return
        if t == "jog":
            step = self.p.jog_step * (0.1 if c.get("fine") else 1.0) / 1000.0 * float(c["sign"])
            self._interrupt_auto()
            self.source = "keys"
            self.p_goal = self._move_arm_frame(self.p_goal, c["axis"], step)
        elif t == "vel":
            v = np.asarray(c.get("v", [0, 0, 0]), dtype=float)   # [forward, sideways, up]
            if c.get("mmps"):                                     # held key: mm/s already
                v = np.clip(v, -self.p.v_max, self.p.v_max)
            else:                                                 # stick fraction -> mm/s
                v = np.clip(v, -1, 1) * self.p.pad_speed
            g = float(c.get("grip", 0.0))
            w = float(c.get("w", 0.0))                            # orbit around the base
            w = float(np.clip(w, -30, 30)) if c.get("mmps") else float(np.clip(w, -1, 1)) * self.p.orbit_speed
            if np.any(np.abs(v) > 1e-6) or abs(g) > 1e-6 or abs(w) > 1e-6:
                self._interrupt_auto()
                self.source = "pad"
            self.vel, self.vel_grip, self.vel_w = v, float(np.clip(g, -1, 1)) * self.p.grip_speed, w
            self.vel_until = time.perf_counter() + 0.25           # dead-man: refresh or stop
        elif t == "orbit":
            # Pure rotation about the base: only shoulder_pan turns, reach,
            # height and the wafer's tilt stay put (it swings with the arm:
            # no wrist yaw, and the jaw is horizontal, so its heading can't be
            # held fixed while orbiting).
            deg = self.p.orbit_step * (0.1 if c.get("fine") else 1.0) * float(c["sign"])
            self._interrupt_auto()
            self.source = "keys"
            self._e0 = self._arm_offset()
            a, phi, z = self._cyl(self.p_goal)
            self.p_goal = self._from_cyl(a, phi + math.radians(deg), z)
        elif t == "tilt":
            if self.level:
                self.event("tilt ignored: level lock is on")
                return
            deg = self.p.rot_step * (0.1 if c.get("fine") else 1.0) * float(c["sign"])
            radial = unit([self.p_cmd[0] - self.base_c[0], self.p_cmd[1] - self.base_c[1], 0.0])
            axis = np.cross(Z_UP, radial) if c["axis"] == "pitch" else radial
            self._interrupt_auto()
            self.source = "keys"
            self.n_goal = unit(rotate(self.n_goal, axis, deg))
        elif t == "pose_goto":
            self._interrupt_auto()
            self._goto(c["name"])
        elif t == "test_ab":
            self._start_test(c["a"], c["b"], int(c.get("cycles", 3)))
        elif t == "reverse":
            self._start_reverse(path_only=bool(c.get("path_only")))
        elif t == "preset":
            self._preset(c["name"])
        elif t == "fit_motion":
            self._fit_motion()
        elif t == "rec_reset":
            self._new_recording()
            self.event("recording restarted here (Reverse now returns here)")
        else:
            self.event(f"unknown command {t}")

    def _handle_common(self, t, c):
        if t == "grip":
            if self.mode == "coarse" and self.p.trigger_grip:
                self.event("gripper follows the leader trigger in COARSE")
                return
            self.grip_goal = float(np.clip(c["value"] if "value" in c
                                           else self.grip_goal + float(c["delta"]), 0, 100))
        elif t == "lock":
            self._set_lock(c["axis"], bool(c["on"]))
        elif t == "level":
            if c["on"] and not self.flat_taught:
                self.event("teach flat first: put the wafer flat on the surface, then 'Teach flat'")
                return
            self.level = bool(c["on"])
            if self.level and self.mode == "fine":
                self.n_goal = Z_UP.copy()
        elif t == "teach_flat":
            q = self.q_act.copy()
            self.ik.teach_flat(q)
            self.flat_taught = True
            measure.MEAS.mkdir(exist_ok=True)
            (measure.MEAS / "flat.json").write_text(json.dumps(
                {"n_tool": self.ik.n_tool.tolist(), "q": q.tolist(), "t": time.time()}, indent=2))
            self.n_goal = Z_UP.copy()
            _, self.n_cmd = self.ik.fk(self.q_cmd)
            if self.rec:
                # The recorded normals meant the old tool vector; recompute
                # them for the new one from each sample's joints, or Reverse
                # would try to follow an orientation that no longer exists.
                self.rec["s"] = [(ts, ps, self.ik.fk(qs)[1], gs, qs)
                                 for ts, ps, _, gs, qs in self.rec["s"]]
                self.rec["start"]["n"] = self.rec["s"][0][2]
            self.event("taught flat: this jaw orientation now counts as level")
        elif t == "floor":
            self.floor = None if c.get("clear") else float(self.p_cmd[2])
            self.event("floor cleared" if self.floor is None
                       else f"floor set at z = {self.floor * 1e3:.1f} mm")
        elif t == "pose_save":
            name = str(c["name"]).strip() or f"pose{len(self.poses) + 1}"
            self.poses[name] = {"p": self.p_cmd.tolist(), "n": self.n_cmd.tolist(),
                                "level": self.level, "grip": self.grip_goal,
                                "q": self.q_act.tolist(), "q_cmd": self.q_cmd.tolist(),
                                "t": time.time()}
            self._save_poses()
            self.event(f"saved pose '{name}'")

    # ---- the arm's own frame: forward (along the jaw's heading, i.e. radially
    # from the base: the jaw always lies in the arm's vertical plane), sideways
    # (around the base), up. Forward/back never turns the wafer; sideways
    # always yaws it with the base (no wrist yaw on the SO-101).
    def _arm_offset(self) -> float:
        """How far the tool point sits to the side of the arm's vertical plane
        (m, + = left). The plane is found from shoulder_lift's axis, which is
        always horizontal and perpendicular to it. With the stock tool point
        this is a few mm: enough that 'straight out from the base through the
        tool' turned the base 0.1 deg per 5 mm (sim, 14 Oct)."""
        J = self.ik.kin.jacobian_pose(self.q_cmd)
        a = J[3:, 1]
        h = np.cross(a, Z_UP)
        h = h[:2] / (np.linalg.norm(h[:2]) or 1.0)
        rel = self.p_cmd[:2] - self.base_c
        if np.dot(h, rel) < 0:
            h = -h
        return float(np.dot(rel, [-h[1], h[0]]))

    def _cyl(self, p):
        """(along the arm plane, plane azimuth, height) for point p, with the
        tool point's sideways offset e from the plane held at its current value."""
        e = self._e0
        x, y = p[0] - self.base_c[0], p[1] - self.base_c[1]
        r = max(float(np.hypot(x, y)), 1e-6)
        e = float(np.clip(e, -0.9 * r, 0.9 * r))
        return math.sqrt(r * r - e * e), math.atan2(y, x) - math.asin(e / r), float(p[2])

    def _from_cyl(self, a, phi, z):
        e = self._e0
        return np.array([self.base_c[0] + a * math.cos(phi) - e * math.sin(phi),
                         self.base_c[1] + a * math.sin(phi) + e * math.cos(phi), z])

    def _move_arm_frame(self, p, axis, d, refresh=True):
        """Move point p by d metres along 'f' (forward: along the arm's plane,
        so the base doesn't turn), 's' (sideways, + = left: an arc around the
        base, reach unchanged) or 'z'. 'x'/'y' are the base's fixed axes
        (kept for scripts)."""
        if refresh:
            self._e0 = self._arm_offset()
        if axis in ("x", "y"):
            q = p.copy()
            q["xy".index(axis)] += d
            return q
        r, th, z = self._cyl(p)
        if axis == "f":
            r += d
        elif axis == "s":
            th += d / max(r, 0.03)
        elif axis == "z":
            z += d
        return self._from_cyl(r, th, z)

    def _set_lock(self, axis, on):
        self._e0 = self._arm_offset()
        r, th, z = self._cyl(self.p_goal)
        self.locks[axis] = None if not on else {"f": r, "s": th, "z": z}[axis]

    def _apply_locks(self, p):
        if not any(v is not None for v in self.locks.values()):
            return p
        self._e0 = self._arm_offset()
        r, th, z = self._cyl(p)
        r = self.locks["f"] if self.locks["f"] is not None else r
        th = self.locks["s"] if self.locks["s"] is not None else th
        z = self.locks["z"] if self.locks["z"] is not None else z
        return self._from_cyl(r, th, z)

    def _preset(self, name):
        """One-click constraint sets for placing a wafer into a gap."""
        if name in ("slide", "lower"):
            if not self.flat_taught:
                self.event("teach flat first (wafer flat on a surface, then 'Teach flat')")
                return
            self.level = True
            self.n_goal = Z_UP.copy()
        free = {"slide": ["f"], "lower": ["z"], "free": ["f", "s", "z"]}[name]
        for ax in ("f", "s", "z"):
            self._set_lock(ax, ax not in free)
        self.event({"slide": "SLIDE: level, height and sideways locked: only forward/back moves",
                    "lower": "LOWER: level, forward and sideways locked: only up/down moves",
                    "free": "all axes free"}[name])

    def _fit_motion(self):
        """Refit the feed-forward from the latest real run logs (incl. this one)."""
        if self.log:
            self.log.f.flush()
        files = sorted(measure.RUNS.glob("*.csv"), key=lambda f: f.stat().st_mtime)[-8:]
        files = [f for f in files if f.name.endswith(f"_{self.f.kind}.csv")]
        model = motion_model.fit_runs(files)
        if not model["joints"]:
            self.event("motion model: not enough moving data in the run logs yet")
            return
        measure.MEAS.mkdir(exist_ok=True)
        motion_model.save(model, measure.MEAS / "motion_model.json")
        self.ff = motion_model.FeedForward()
        self.ff.load(model)
        self.ff.reset(self.q_cmd)
        self.ff_model = model
        self.event("motion model fitted from " + str(len(model["files"])) + " runs: " + ", ".join(
            f"{j.split('_')[-1]} {c['lag_s'] * 1000:.0f} ms/{c['dir_deg']:.2f} deg" for j, c in model["joints"].items()))

    def _save_poses(self):
        measure.MEAS.mkdir(exist_ok=True)
        (measure.MEAS / "poses.json").write_text(json.dumps(self.poses, indent=2))

    def _interrupt_auto(self):
        """New manual input: stop any automatic move (keep what reverse did)."""
        if self.play:
            self._abort_reverse()
        if self.waypoints or self.test:
            self.event("automatic move cancelled")
        self.waypoints, self.test = [], None

    def _hold(self, why: str):
        self._interrupt_auto()
        self.vel[:] = 0
        self.vel_grip = 0.0
        self.vel_w = 0.0
        v = np.linalg.norm(self.v_sp) / 1000.0
        if v > 1e-6:
            stop = v * v / (2 * self.p.a_max / 1000.0)
            self.p_goal = self.p_sp + unit(self.v_sp) * stop
        else:
            self.p_goal = self.p_sp.copy()
        self.n_goal = self.n_cmd.copy() if not self.level else Z_UP.copy()
        was = self.source
        self.source = "hold"
        if why != "hold" and (was != "hold" or why != getattr(self, "_last_hold", None)):
            self.event(f"HOLD: {why}")
        self._last_hold = why

    # ------------------------------------------------------------ saved poses / test
    def _goto(self, name: str, quiet=False):
        pose = self.poses.get(name)
        if pose is None:
            self.event(f"no pose '{name}'")
            return False
        tgt = np.array(pose["p"])
        if self.level or pose.get("level"):
            n = Z_UP.copy()
        elif "q_cmd" in pose:              # the held direction may have changed since saving
            n = self.ik.fk(np.array(pose["q_cmd"]))[1]
        else:
            n = np.array(pose["n"])
        a = self.p.approach_mm / 1000.0
        cur = self.p_sp.copy()
        high = max(cur[2], tgt[2] + a)
        above = np.array([tgt[0], tgt[1], high])
        final = [(np.array([tgt[0], tgt[1], tgt[2] + a]), n, self.p.v_max),
                 (tgt, n, self.p.approach_speed)]
        routes = [[(np.array([cur[0], cur[1], high]), n, self.p.v_max), (above, n, self.p.v_max)]
                  + final, [(above, n, self.p.v_max)] + final]
        for route in routes:
            if self._path_ok(cur, [w[0] for w in route], n):
                break
        else:
            self.event(f"no safe path to '{name}': it passes the edge of reach")
            return False
        self.waypoints = route
        self.source = "goto"                          # gripper is never moved by a goto
        if not quiet:
            self.event(f"moving to '{name}' (arriving from {self.p.approach_mm:.0f} mm above)")
        return True

    def _path_ok(self, start, points, n_end, step=0.002) -> bool:
        q = self.q_cmd.copy()
        prev, n0 = np.asarray(start), self.n_cmd
        for pt in points:
            seg = np.asarray(pt) - prev
            k = max(1, int(np.ceil(np.linalg.norm(seg) / step)))
            for i in range(1, k + 1):
                f = i / k
                nn = n0 + (n_end - n0) * f
                n = unit(nn) if np.linalg.norm(nn) > 0 else n_end
                q_new = self._ik_step(prev + seg * (i - 1) / k, prev + seg * f, n, q)
                if q_new is None:
                    return False
                q = q_new
            prev, n0 = np.asarray(pt), n_end
        return True

    def _ik_step(self, p_from, p_to, n, q, depth=0):
        """IK for one step of a planned path; near an awkward pose, where a
        step needs a big joint change, split it (up to 1/64) instead of
        failing it. None if it really can't be followed."""
        q_new, ep, en = self.ik.solve(p_to, n, q)
        if ep <= 1e-4 and en <= 0.05 and np.max(np.abs(q_new - q)) <= BRANCH_JUMP_DEG:
            return q_new
        if depth >= 3:
            return None
        pts = [p_from + (p_to - p_from) * k / 4 for k in range(1, 5)]
        for pt in pts:
            q = self._ik_step(p_from, pt, n, q, depth + 1)
            if q is None:
                return None
            p_from = pt
        return q

    def _start_test(self, a: str, b: str, cycles: int):
        if a not in self.poses or b not in self.poses:
            self.event("A<->B test: pick two saved poses")
            return
        self._hold("hold")
        self.test = {"legs": [a, b] * cycles, "i": 0, "a": a, "b": b, "cycles": cycles,
                     "rough": [], "track": [], "settle": [], "wobble": [], "leg_t0": None, "durations": []}
        self.live.reset()
        self.event(f"A<->B test: {a} <-> {b}, {cycles} cycles, params as set")

    def _test_next(self, now):
        t = self.test
        if t["leg_t0"] is not None and len(t["settle"]) <= t.get("n_settle", 0) \
                and now - t["leg_t0"] < 4.0:
            return                                    # wait for this leg's settled sample
        if t["i"] >= len(t["legs"]):
            return self._test_finish()
        t["cur"] = t["legs"][t["i"]]
        t["i"] += 1
        t["leg_start"] = now
        t["leg_t0"] = None
        self._goto(t["cur"], quiet=True)

    def _test_leg_done(self, now):
        t = self.test
        if "leg_start" in t:
            t["durations"].append(round(now - t["leg_start"], 2))
        t["leg_t0"] = now
        t["n_settle"] = len(t["settle"])

    def _test_finish(self):
        t, p = self.test, self.p
        rec = {"t": time.time(), "a": t["a"], "b": t["b"], "cycles": t["cycles"],
               "params": {k: v for k, v in asdict(p).items() if k in (
                   "v_max", "a_max", "tau", "servo_accel", "droop_comp", "ki",
                   "approach_mm", "approach_speed")},
               "roughness_mm_s": _mean(t["rough"]), "tracking_mm": _mean(t["track"]),
               "wobble_mm": _mean(t["wobble"]),
               "tuning": {"P": p.tune_p, "D": p.tune_d, "start": p.tune_start, "ff": p.motion_ff},
               "settle_err_mm": _mean(t["settle"]), "settle_max_mm": _max(t["settle"]),
               "leg_s": _mean(t["durations"]), "kind": self.f.kind}
        append_tuning(rec)
        self.event(f"A<->B done: rough {rec['roughness_mm_s']} mm/s, track "
                   f"{rec['tracking_mm']} mm, settle {rec['settle_err_mm']} mm")
        self.test = None

    # ------------------------------------------------------------ record / reverse
    def _record(self, now):
        """Keep a sample when the command changed (idle stretches cost nothing)."""
        if not self.rec or self.source == "reverse" or self.test:
            return
        t = now - self.rec["t0"]
        _, p0, n0, g0, _ = self.rec["s"][-1]
        if (np.linalg.norm(self.p_cmd - p0) > 2e-6 or angle_deg(self.n_cmd, n0) > 0.005
                or abs(self.grip_cmd - g0) > 0.05):
            self.rec["s"].append((t, self.p_cmd.copy(), self.n_cmd.copy(), self.grip_cmd,
                                  self.q_cmd.copy()))

    def _start_reverse(self, path_only=False):
        s = self.rec["s"] if self.rec else []
        if len(s) < 2:
            self.event("nothing to reverse: no fine motion recorded since FINE started")
            return
        self._hold("hold")
        plan = self._plan_reverse(s, path_only)
        if plan is None:
            return
        self.play = plan
        self.source = "reverse"
        moves = [it for it in plan["items"] if it["kind"] == "move"]
        self.event(f"{'RETREAT (gripper stays as is)' if path_only else 'REVERSE'}: "
                   f"{sum(it['L'] for it in moves):.1f} mm in {len(moves)} smooth "
                   f"glide(s), {len(plan['items']) - len(moves)} gripper action(s), "
                   f"~{plan['T_total']:.0f} s")

    def _plan_reverse(self, s, path_only=False):
        """The recording, reversed, as a list of items:

          move  one smooth glide along the recorded path. The path is exactly
                the recorded one; only its timing is replanned, as a min-jerk
                profile (smooth start and stop). Replaying the original
                timing reproduced every stop between key presses, and on the
                real arm (14 Oct) each stop-start made the loaded shoulder
                lurch: it trailed its command by ~2.4 deg (~10 mm at the tool)
                while moving and caught up at every stop.
          grip  a gripper action, finished (or stalled on the wafer) before
                anything moves again.

        Each glide is slow enough for rev_v (mm/s), rev_a (mm/s^2) and rev_jv
        (deg/s on every joint), checked by running the IK along it."""
        n = len(s)
        rev = s[::-1]                                   # rev[k] is s[n - 1 - k]
        runs, cur = [], [0]
        for k in range(1, n):
            if not path_only and abs(rev[k][3] - rev[k - 1][3]) > 0.05:    # gripper changing
                if len(cur) > 1:
                    runs.append(("move", cur))
                if runs and runs[-1][0] == "grip":
                    runs[-1] = ("grip", k)
                else:
                    runs.append(("grip", k))
                cur = [k]
            else:
                cur.append(k)
        if len(cur) > 1:
            runs.append(("move", cur))

        items, q, total = [], self.q_cmd.copy(), 0.0
        p_prev, n_prev = self.p_cmd.copy(), self.n_cmd.copy()
        for kind, data in runs:
            if kind == "grip":
                items.append({"kind": "grip", "g": float(rev[data][3]), "ridx": data})
                total += 2.0
                continue
            # decimate to >= 0.1 mm spacing, starting from where the arm is now
            keep_p, keep_n, keep_r = [p_prev], [n_prev], [data[0]]
            for k in data:
                pk, nk = rev[k][1], rev[k][2]
                if np.linalg.norm(pk - keep_p[-1]) * 1e3 + angle_deg(nk, keep_n[-1]) >= 0.1:
                    keep_p.append(pk); keep_n.append(nk); keep_r.append(k)
            last = data[-1]
            if keep_r[-1] != last:
                keep_p.append(rev[last][1]); keep_n.append(rev[last][2]); keep_r.append(last)
            P, N = np.array(keep_p), np.array(keep_n)
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1) * 1e3 + \
                np.array([angle_deg(N[i], N[i + 1]) for i in range(len(N) - 1)])
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            L = float(cum[-1])
            p_prev, n_prev = P[-1].copy(), N[-1].copy()
            if L < 0.02:
                continue
            travel = np.zeros(5)
            for i in range(1, len(P)):
                q_new = self._ik_step(P[i - 1], P[i], N[i], q)
                if q_new is None:
                    self.event("can't reverse: the recorded path is no longer reachable "
                               "from here (moved since?)")
                    return None
                travel += np.abs(q_new - q)
                q = q_new
            jmax = float(travel.max())
            T = max(1.875 * L / self.p.rev_v, math.sqrt(5.7735 * L / self.p.rev_a),
                    1.875 * jmax / self.p.rev_jv, 0.3)
            items.append({"kind": "move", "cum": cum, "P": P, "N": N, "ridx": np.array(keep_r),
                          "L": L, "T": T, "jmax": jmax})
            total += T
        if not items:
            self.event("nothing to reverse")
            return None
        return {"items": items, "i": 0, "t": 0.0, "wait": 0.0, "elapsed": 0.0, "T_total": total,
                "path_only": path_only,
                "n_orig": n, "end": (rev[-1][1].copy(), rev[-1][2].copy(), float(rev[-1][3]))}

    def _abort_reverse(self):
        """Keep the part not yet reversed, so Reverse can carry on later."""
        pl = self.play
        self.play = None
        if pl and self.rec and pl["i"] < len(pl["items"]):
            it = pl["items"][pl["i"]]
            if it["kind"] == "move":
                x = min(1.0, pl["t"] / it["T"])
                s_now = it["L"] * (10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5)
                r = int(it["ridx"][min(len(it["ridx"]) - 1, np.searchsorted(it["cum"], s_now))])
            else:
                r = it["ridx"] - 1                      # redo this gripper action next time
            keep = max(1, pl["n_orig"] - max(0, r))
            self.rec["s"] = self.rec["s"][:keep]
            self.event("reverse paused (press Reverse to continue)")
        if self.source == "reverse":
            self.source = "hold"

    def _reverse_step(self):
        """One cycle of reverse playback: (p, n, g) to command, or None when done."""
        pl = self.play
        items = pl["items"]
        while pl["i"] < len(items):
            it = items[pl["i"]]
            if it["kind"] == "grip":
                # Nothing moves until the jaw has got there, or has stopped
                # short (on the wafer) for 0.6 s; at most 4 s.
                g = it["g"]
                moving = len(self._grip_hist) > 20 and \
                    abs(self._grip_hist[-1] - self._grip_hist[-20]) > 0.5
                there = abs(self.grip_act - g) < 3.0 and abs(self.grip_cmd - g) < 0.5
                pl["wait"] += DT
                pl["elapsed"] += DT
                if not (there or (not moving and pl["wait"] >= 0.6)) and pl["wait"] < 4.0:
                    return self.p_cmd, self.n_cmd, g
                pl["i"] += 1
                pl["wait"] = 0.0
                continue
            # move: min-jerk along the recorded path, commanded `lookahead`
            # seconds ahead so the servos' lag lands the arm on time
            pl["t"] += DT
            pl["elapsed"] += DT
            T = it["T"]
            ahead = 0.0 if (self.p.motion_ff and self.ff_model) else self.p.lookahead
            x = min(1.0, (pl["t"] + ahead) / T)
            s_now = it["L"] * (10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5)
            P, N, cum = it["P"], it["N"], it["cum"]
            pc = np.array([np.interp(s_now, cum, P[:, d]) for d in range(3)])
            nc = unit(np.array([np.interp(s_now, cum, N[:, d]) for d in range(3)]))
            if pl["t"] >= T:
                pl["i"] += 1
                pl["t"] = 0.0
            return pc, nc, self.grip_goal
        return None

    # ------------------------------------------------------------ the loop
    def run(self) -> None:
        nxt = time.perf_counter()
        last = nxt
        while not self.stop_flag.is_set():
            try:
                while True:
                    try:
                        self._handle(self.cmdq.get_nowait())
                    except queue.Empty:
                        break
                if self.connected:
                    self._cycle()
            except SystemExit as e:
                self.event(f"error: {e}")
                self.warn = str(e)
            except Exception as e:
                self.event(f"error: {e!r}")
                traceback.print_exc()
                self.warn = repr(e)
                if self.connected:
                    try:
                        if self.mode == "coarse":
                            self._enter_fine()
                        self._hold("exception")
                    except Exception:
                        pass
            self._publish()
            nxt += DT
            now = time.perf_counter()
            self.loop_hz = 0.9 * self.loop_hz + 0.1 * (1.0 / max(1e-3, now - last))
            last = now
            if nxt > now:
                time.sleep(nxt - now)
            else:
                nxt = now
        if self.connected:
            self._release(return_home=True)

    def _cycle(self) -> None:
        now = time.perf_counter()
        q = self.f.read()
        self.q_act = np.array([q[j] for j in BODY])
        self.grip_act = float(q["gripper"])
        self._grip_hist = (self._grip_hist + [self.grip_act])[-60:]
        if int(now * 2) != int((now - DT) * 2):
            try:
                self.slow = self.f.read_slow()
            except Exception:
                pass
        if now - self.ui_seen > 1.0:
            if self.mode == "coarse":
                self._enter_fine()
                self.event("HOLD: UI stopped responding (left COARSE)")
            elif self.source != "hold":
                self._hold("UI stopped responding")

        if self.mode == "coarse":
            self._coarse_cycle(now)
        else:
            self._fine_cycle(now)

        # ---- precision: droop correction (FINE, at rest)
        p = self.p
        moving = self.mode == "coarse" or np.linalg.norm(self.v_sp) > 0.05 or \
            self.source in ("pad", "reverse")
        if p.droop_comp and self.mode == "fine":
            err = self.q_cmd - self.q_act
            active = np.abs(err) > p.droop_deadband
            if not moving:
                self.integ[active] += p.ki * DT * err[active]
            self.integ = np.clip(self.integ, -p.droop_limit, p.droop_limit)
        ff = self.ff.offsets(self.q_cmd, DT, enabled=(p.motion_ff and self.mode == "fine"
                                                      and self.ff_model is not None))
        self.q_sent = self.q_cmd + ff + (self.integ if (p.droop_comp and self.mode == "fine") else 0)
        self.q_sent = np.clip(self.q_sent, self.ik.lo - 3.0, self.ik.hi + 3.0)

        # ---- gripper
        rate = COARSE_GRIP_S if self.mode == "coarse" else p.grip_speed
        self.grip_cmd += float(np.clip(self.grip_goal - self.grip_cmd, -rate * DT, rate * DT))
        goals = {j: float(self.q_sent[i]) for i, j in enumerate(BODY)}
        goals["gripper"] = self.grip_cmd
        self.f.write(goals)

        # ---- measurement
        p_act, n_act = self.ik.fk(self.q_act)
        tilt = angle_deg(n_act, Z_UP) if self.flat_taught else float("nan")
        self.p_act, self.tilt = p_act, tilt
        self.live.update(self.p_cmd, p_act, moving)
        if self.log:
            self.log.row(now, f"{self.mode}:{self.source}", self.p_goal, self.p_cmd, p_act, tilt,
                         self.q_cmd, self.q_sent, self.q_act, self.grip_cmd, self.grip_act)
        if self.mode == "fine":
            s = self.settled.update(now, self.p_goal, self.q_cmd, self.q_act, {
                "droop_comp": p.droop_comp, "integ": [round(float(x), 3) for x in self.integ],
                "load": [self.slow.get("load", {}).get(j) for j in BODY],
                "temp": [self.slow.get("temp", {}).get(j) for j in BODY],
                "p_cmd_mm": [round(float(x) * 1e3, 2) for x in self.p_cmd],
                "tip_err_mm": round(float(np.linalg.norm(self.p_cmd - p_act)) * 1e3, 3),
                "tilt_deg": None if math.isnan(tilt) else round(tilt, 3),
                "grip": round(self.grip_act, 1),
                "servo_accel": p.servo_accel, "kind": self.f.kind})
            if s is not None and self.test:
                self.test["settle"].append(s["tip_err_mm"])
            if self.test and moving:
                m = self.live.metrics()
                if m["roughness_mm_s"] is not None:
                    self.test["rough"].append(m["roughness_mm_s"])
                    self.test["track"].append(m["tracking_mm"])
                    if m["wobble_mm"] is not None:
                        self.test["wobble"].append(m["wobble_mm"])
            if self.test and self.source == "hold" and not self.waypoints:
                self._test_next(now)
            self._record(now)

        if int(now * RATE) % 2 == 0:
            self.trail_act = (self.trail_act + [_mm(p_act)])[-300:]
            self.trail_cmd = (self.trail_cmd + [_mm(self.p_cmd)])[-300:]

    # ------------------------------------------------------------ COARSE
    def _coarse_cycle(self, now):
        c = self.coarse
        lead = self.leader.read() if self.leader else None
        if lead is not None:
            lead = dict(lead)
            lead["gripper"] = 100.0 - lead["gripper"]       # trigger closes toward 0 %
            ref = c["accepted"]["wrist_roll"] if c.get("accepted") else self.q_cmd[4]
            lead["wrist_roll"] += 360.0 * round((ref - lead["wrist_roll"]) / 360.0)

        if c["phase"] == "engaging":
            self.hint = None
            if lead is None:
                return
            f0 = {**dict(zip(BODY, self.q_cmd)), "gripper": self.grip_cmd}
            diff = {j: lead[j] - f0[j] for j in JOINTS}
            off = [j for j in JOINTS if abs(diff[j]) > (ENGAGE_GRIP if j == "gripper" else ENGAGE_DEG)]
            ok = not off
            if ok and c["anchor"] and all(abs(lead[j] - c["anchor"][j]) <= ENGAGE_STILL for j in JOINTS):
                if now - c["since"] >= ENGAGE_HOLD:
                    c["offset"] = {j: f0[j] - lead[j] for j in BODY}
                    c["accepted"] = lead
                    c["phase"] = "live"
                    self.event("COARSE live: the follower follows the leader")
                    return
            else:                                    # not matched, or moved: restart the hold timer
                c["since"], c["anchor"] = (now, lead) if ok else (None, None)
            self.hint = ("matched, hold the leader still" if ok else
                         "move the leader's " + ", ".join(f"{_short(j)} {diff[j]:+.0f}" for j in off))
            return

        # live
        self.hint = None
        if lead is not None:
            jump = max(abs(lead[j] - c["accepted"][j]) for j in BODY)
            if jump > JUMP_REJECT_DEG and c["suspect"] < JUMP_PERSIST:
                c["suspect"] += 1
                lead = None
            else:
                c["suspect"] = 0
                c["accepted"] = lead
        if lead is None:
            c["fails"] += 1
            if c["fails"] > MAX_READ_FAILS:
                self._enter_fine()
                self.warn = "leader stopped answering: left COARSE, holding"
                self.event(self.warn)
            return
        c["fails"] = 0
        want = np.array([lead[j] + c["offset"][j] for j in BODY])
        want = np.clip(want, self.ik.lo, self.ik.hi)
        cap = COARSE_DEG_S * DT
        self.q_cmd = self.q_cmd + np.clip(want - self.q_cmd, -cap, cap)
        if self.p.trigger_grip:
            self.grip_goal = float(np.clip(lead["gripper"], 0, 100))
        self._sync_cartesian()

    # ------------------------------------------------------------ FINE
    def _fine_cycle(self, now):
        p = self.p
        # ---- inputs -> goal
        if self.source == "pad":
            if now > self.vel_until:
                self.vel[:] = 0
                self.vel_grip = 0.0
                self.vel_w = 0.0
            self._e0 = self._arm_offset()
            a_now = self._cyl(self.p_goal)[0]
            lin = np.linalg.norm(self.vel) + abs(math.radians(self.vel_w)) * a_now * 1000.0
            lead_max = max(5e-5, lin / 1000.0 * 0.15)
            if self.vel_w:
                a_, phi_, z_ = self._cyl(self.p_goal)
                self.p_goal = self._from_cyl(a_, phi_ + math.radians(self.vel_w) * DT, z_)
            for k, ax in enumerate(("f", "s", "z")):
                if self.vel[k]:
                    self.p_goal = self._move_arm_frame(self.p_goal, ax, self.vel[k] * DT / 1000.0,
                                                       refresh=False)
            d = self.p_goal - self.p_sp
            if np.linalg.norm(d) > lead_max:
                self.p_goal = self.p_sp + unit(d) * lead_max
            if abs(self.vel_grip) > 0:
                self.grip_goal = float(np.clip(self.grip_goal + self.vel_grip * DT, 0, 100))
        if self.source == "goto" and self.waypoints:
            wp, n_wp, _ = self.waypoints[0]
            self.p_goal, self.n_goal = wp, n_wp
            if (np.linalg.norm(self.p_sp - wp) < 2e-5 and np.linalg.norm(self.v_sp) < 0.05
                    and angle_deg(self.n_cmd, n_wp) < 0.05):
                self.waypoints.pop(0)
                if not self.waypoints:
                    self.source = "hold"
                    if self.test:
                        self._test_leg_done(now)
        v_limit = self.waypoints[0][2] if (self.source == "goto" and self.waypoints) else p.v_max

        if self.source == "reverse" and self.play:
            step = self._reverse_step()
            if step is None:
                p_end, n_end, g_end = self.play["end"]
                path_only = self.play.get("path_only")
                self.play = None
                self.p_goal = self.p_sp = self.p_lp1 = p_end.copy()
                self.n_goal = n_end.copy()
                if not path_only:
                    self.grip_goal = g_end
                self.source = "hold"
                self._new_recording()
                self.event(f"{'RETREAT' if path_only else 'REVERSE'} done: back at the FINE start "
                           "(recording restarted)")
            else:
                pr, nr, gr = step
                self.p_goal = self.p_sp = self.p_lp1 = pr.copy()   # already smooth: no re-smoothing
                self.v_sp = np.zeros(3)
                self.n_goal = nr.copy()
                self.grip_goal = float(gr)
                p_cmd, n_cmd = pr.copy(), nr.copy()
                return self._fine_ik(p_cmd, n_cmd)

        # ---- constraints on the goal
        self.p_goal = self._apply_locks(self.p_goal)
        if self.floor is not None:
            self.p_goal[2] = max(self.p_goal[2], self.floor)
        if self.level:
            self.n_goal = Z_UP.copy()

        # ---- smoothing: vector speed/accel limiter, then 2x low-pass
        e = (self.p_goal - self.p_sp) * 1000.0
        dist = float(np.linalg.norm(e))
        v = self.v_sp
        if dist > 1e-6:
            v_des = unit(e) * min(v_limit, math.sqrt(2 * p.a_max * dist), dist / DT)
        else:
            v_des = np.zeros(3)
        dv = v_des - v
        n_dv = np.linalg.norm(dv)
        if n_dv > p.a_max * DT:
            dv *= p.a_max * DT / n_dv
        self.v_sp = v + dv
        self.p_sp = self.p_sp + self.v_sp * DT / 1000.0
        if dist < 1e-4 and np.linalg.norm(self.v_sp) < 0.05:
            self.p_sp, self.v_sp = self.p_goal.copy(), np.zeros(3)
            if self.source in ("keys", "pad") and angle_deg(self.n_cmd, self.n_goal) < 1e-3 \
                    and not np.any(self.vel) and self.vel_grip == 0 and self.vel_w == 0:
                self.source = "hold"
        a = DT / (p.tau + DT) if p.tau > 0 else 1.0
        self.p_lp1 = self.p_lp1 + a * (self.p_sp - self.p_lp1)
        p_cmd = self.p_cmd + a * (self.p_lp1 - self.p_cmd)
        # The held wafer orientation turns with the arm about the vertical.
        # The SO-101 has no wrist yaw, so holding a non-vertical normal's
        # heading fixed would lock shoulder_pan and make sideways moves
        # impossible (14 Oct, x 265 y 101: every direction refused). Tilt is
        # still held exactly; a level (vertical) normal is unaffected.
        c0 = self.base_c
        if not self.level and np.hypot(*(p_cmd[:2] - c0)) > 0.03 and np.hypot(*(self.p_cmd[:2] - c0)) > 0.03:
            dphi = math.degrees(math.atan2(p_cmd[1] - c0[1], p_cmd[0] - c0[0])
                                - math.atan2(self.p_cmd[1] - c0[1], self.p_cmd[0] - c0[0]))
            dphi = (dphi + 180.0) % 360.0 - 180.0
            if abs(dphi) > 1e-6:
                self.n_cmd = rotate(self.n_cmd, Z_UP, dphi)
                self.n_goal = rotate(self.n_goal, Z_UP, dphi)
        ang = angle_deg(self.n_cmd, self.n_goal)
        if ang > 1e-4:
            axis = np.cross(self.n_cmd, self.n_goal)
            n_cmd = unit(rotate(self.n_cmd, axis, min(ang, p.w_max * DT))) \
                if np.linalg.norm(axis) > 1e-9 else self.n_goal.copy()
        else:
            n_cmd = self.n_cmd
        self._fine_ik(p_cmd, n_cmd)

    def _seed(self, p_from, p_to, q):
        """Warm start for IK: q with the base turned by however far the target
        moved around the base. With the wafer level the task has a near-
        ambiguity (turn the base a bit further and make up with wrist roll),
        and a plain warm start slid into it: a 5 deg orbit came out as -5.93
        deg of base and -0.88 deg of roll (sim, 14 Oct). Seeded like this the
        IK lands on the pure rotation."""
        c0 = self.base_c
        a, b = p_from[:2] - c0, p_to[:2] - c0
        if np.hypot(*a) < 0.03 or np.hypot(*b) < 0.03:
            return q
        d = math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
        d = (d + math.pi) % (2 * math.pi) - math.pi
        s = q.copy()
        s[0] += self.pan_sign * math.degrees(d)
        return s

    def _fine_ik(self, p_cmd, n_cmd):
        p0, n0, q0 = self.p_cmd, self.n_cmd, self.q_cmd
        q_new, ep, en = self.ik.solve(p_cmd, n_cmd, self._seed(p0, p_cmd, q0))
        dq = float(np.max(np.abs(q_new - q0)))
        cap = JOINT_SPEED_MAX * DT
        self.slowed = False
        bad = ep > 1e-4 or en > 0.05
        if dq > cap or bad:
            # Near an awkward pose: take only the part of this step the joints
            # can do at JOINT_SPEED_MAX (or a quarter, if the full step didn't
            # converge) and see whether that works. Refuse only if it doesn't.
            f = min(cap / dq if dq > 0 else 1.0, 0.25 if bad else 1.0)
            pt = p0 + (p_cmd - p0) * f
            nn = n0 + (n_cmd - n0) * f
            nt = unit(nn) if np.linalg.norm(nn) > 1e-9 else n_cmd
            qt, ept, ent = self.ik.solve(pt, nt, self._seed(p0, pt, q0))
            if ept <= 1e-4 and ent <= 0.05 and np.max(np.abs(qt - q0)) <= BRANCH_JUMP_DEG:
                p_cmd, n_cmd, q_new, ep, en = pt, nt, qt, ept, ent
                if self.source != "reverse":       # hold the smoothing chain back with it
                    self.p_sp = self.p_lp1 = p_cmd.copy()
                    self.v_sp = self.v_sp * f
                self.slowed = True
        jump = float(np.max(np.abs(q_new - q0)))
        if ep > 1e-4 or en > 0.05 or jump > BRANCH_JUMP_DEG:
            lim = [j for i, j in enumerate(BODY)
                   if q_new[i] <= self.ik.lo[i] + 1e-6 or q_new[i] >= self.ik.hi[i] - 1e-6]
            why = (f"{lim[0]} is at its limit" if lim and ep > 1e-4 else
                   f"can't reach: off by {ep * 1e3:.2f} mm / {en:.2f} deg" if jump <= BRANCH_JUMP_DEG else
                   "that would flip the arm to a different configuration: move another way")
            self.p_goal = self.p_sp = self.p_lp1 = self.p_cmd.copy()
            self.v_sp = np.zeros(3)
            self.n_goal = self.n_cmd.copy() if not self.level else Z_UP.copy()
            self._hold(why)
            self.warn = why
            return
        self.p_cmd, self.n_cmd, self.q_cmd = p_cmd, n_cmd, q_new

    # ------------------------------------------------------------ UI state
    def _publish(self) -> None:
        snap = {"connected": self.connected, "kind": self.f.kind, "loop_hz": round(self.loop_hz, 1),
                "leader": self.leader is not None, "events": self.events[-12:],
                "warn": self.warn, "params": asdict(self.p),
                "poses": {k: {"p": _mm(np.array(v["p"])), "level": v.get("level")}
                          for k, v in self.poses.items()}}
        if self.connected:
            frames = self.ik.kin.fk_frames(self.q_act)
            rec = self.rec["s"] if self.rec else []
            path_mm = sum(float(np.linalg.norm(rec[i][1] - rec[i - 1][1]))
                          for i in range(1, len(rec))) * 1e3 if len(rec) > 1 else 0.0
            grips = sum(1 for i in range(1, len(rec)) if abs(rec[i][3] - rec[i - 1][3]) > 0.05 and
                        (i == 1 or abs(rec[i - 1][3] - rec[i - 2][3]) <= 0.05))
            snap.update({
                "mode": self.mode, "source": self.source,
                "coarse_phase": self.coarse.get("phase") if self.mode == "coarse" else None,
                "hint": self.hint,
                "locks": {k: None if v is None else round(math.degrees(v) if k == "s" else v * 1e3, 2)
                          for k, v in self.locks.items()},
                "level": self.level, "flat_taught": self.flat_taught,
                "floor": None if self.floor is None else round(self.floor * 1e3, 2),
                "goal": _mm(self.p_goal), "cmd": _mm(self.p_cmd),
                "act": _mm(getattr(self, "p_act", self.p_cmd)),
                "err_mm": round(float(np.linalg.norm(self.p_cmd - getattr(self, "p_act", self.p_cmd))) * 1e3, 2),
                "speed": round(float(np.linalg.norm(self.v_sp)), 2),
                "tilt": None if math.isnan(getattr(self, "tilt", float("nan"))) else round(self.tilt, 3),
                "tilt_cmd": round(angle_deg(self.n_cmd, Z_UP), 3) if self.flat_taught else None,
                "joints": {j: {"cmd": round(float(self.q_cmd[i]), 2),
                               "sent": round(float(self.q_sent[i]), 2),
                               "act": round(float(self.q_act[i]), 2),
                               "integ": round(float(self.integ[i]), 3),
                               "load": self.slow.get("load", {}).get(j),
                               "temp": self.slow.get("temp", {}).get(j),
                               "volt": self.slow.get("volt", {}).get(j)}
                           for i, j in enumerate(BODY)},
                "grip": {"goal": round(self.grip_goal, 1), "cmd": round(self.grip_cmd, 1),
                         "act": round(self.grip_act, 1)},
                "arm": [_mm(xyz) for _, xyz in frames],
                "trail_act": self.trail_act, "trail_cmd": self.trail_cmd,
                "plan": [_mm(self.p_sp)] + [_mm(w[0]) for w in self.waypoints],
                "rec": {"start": _mm(self.rec["start"]["p"]) if self.rec else None,
                        "path": [_mm(s[1]) for s in rec[:: max(1, len(rec) // 300)]],
                        "mm": round(path_mm, 1), "grips": grips,
                        "s": round(rec[-1][0], 1) if rec else 0.0,
                        "playing": self.play is not None,
                        "progress": None if not self.play else
                        round(min(1.0, self.play["elapsed"] / max(1e-9, self.play["T_total"])), 3)},
                "live": self.live.metrics(),
                "motion_model": self.ff_model["joints"] if self.ff_model else None,
                "tuning_read": getattr(self.f, "tuning_read", {}),
                "test": None if not self.test else {"i": self.test["i"], "n": len(self.test["legs"])},
            })
        now = time.perf_counter()
        if now - getattr(self, "_slow_pub", 0.0) > 1.0:
            self._slow_pub = now
            self._settled_summary = self.settled.summary()
            self._tuning = load_tuning(8)
        snap["settled"] = self._settled_summary
        snap["tuning"] = self._tuning
        with self.lock:
            self.snapshot = snap

    def state(self) -> dict:
        with self.lock:
            return self.snapshot


def _short(j):
    return {"shoulder_pan": "pan", "shoulder_lift": "lift", "elbow_flex": "elbow",
            "wrist_flex": "wflex", "wrist_roll": "roll", "gripper": "grip"}[j]


def _mm(v) -> list[float]:
    return [round(float(x) * 1e3, 2) for x in v]


def _mean(x):
    return round(float(np.mean(x)), 3) if x else None


def _max(x):
    return round(float(np.max(x)), 3) if x else None
