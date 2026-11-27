r"""Drive the console's controller against the simulated arms, headless.

    .venv\Scripts\python.exe tests\sim_check.py

Covers what must hold before the real arm is involved:

- COARSE: engages only once the leader is held still near the follower's
  pose, then mirrors it joint for joint with the engage offsets.
- FINE: key jogs land exactly; controller velocity moves and stops; level lock
  holds the commanded tilt; droop correction removes the simulated sag.
- Record/reverse: place a "wafer" (descend, open the jaw, move away), then
  Reverse returns to the FINE start, closes the jaw first and doesn't rise
  until the jaw has stalled on the wafer.
- Saved poses arrive from above; an out-of-reach target stops, no jump;
  the A<->B test logs a record.

Measurement files go to outputs/sim_check (fresh each run), never measurements/.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "console")]

import measure  # noqa: E402

SIM = REPO / "outputs" / "sim_check"
for f in ("poses.json", "flat.json", "settled.jsonl", "tuning.jsonl"):
    (SIM / f).unlink(missing_ok=True)
measure.configure(SIM, REPO / "outputs" / "sim_runs")

import control  # noqa: E402
from hardware import SimFollower, SimLeader  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}", flush=True)


def main() -> int:
    fol = SimFollower()
    fol.wafer_at = 85.0                      # holding a wafer: the jaw stalls at 85 %
    lead_holder = {}

    def make_leader():
        lead_holder["l"] = SimLeader()
        return lead_holder["l"]

    c = control.Controller(fol, leader_factory=make_leader)
    th = threading.Thread(target=c.run, daemon=True)
    th.start()
    send = c.submit

    def beat(seconds, watch=None):
        t0 = time.time()
        while time.time() - t0 < seconds:
            send({"type": "heartbeat"})
            if watch:
                watch()
            time.sleep(0.02 if watch else 0.2)

    send({"type": "connect"})
    beat(1.0)
    s = c.state()
    check("connects in FINE", s["connected"] and s["mode"] == "fine", f"tool {s['cmd']} mm")

    # ---- COARSE
    send({"type": "mode", "mode": "coarse"})
    beat(0.5)
    s = c.state()
    check("COARSE waits for the leader to be still", s["coarse_phase"] == "engaging", s["hint"])
    beat(1.6)
    s = c.state()
    check("COARSE engages", s["coarse_phase"] == "live", s["events"][-1])
    q0 = np.array([s["joints"][j]["cmd"] for j in control.BODY])
    lead = lead_holder["l"]
    lead.q["shoulder_lift"] += 10.0
    lead.q["shoulder_pan"] -= 8.0
    beat(1.5)
    s = c.state()
    q1 = np.array([s["joints"][j]["cmd"] for j in control.BODY])
    check("COARSE mirrors the leader", np.allclose(q1 - q0, [-8, 10, 0, 0, 0], atol=0.05),
          f"follower moved {np.round(q1 - q0, 2)} deg")

    # ---- FINE: place a wafer, then reverse
    send({"type": "mode", "mode": "fine"})
    beat(0.5)
    s = c.state()
    check("FINE starts recording at the current pose", s["rec"]["start"] is not None and s["rec"]["mm"] == 0)
    start = np.array(s["cmd"])
    send({"type": "teach_flat"})
    send({"type": "level", "on": True})
    for _ in range(20):                                  # down 10 mm in 0.5 mm steps
        send({"type": "jog", "axis": "z", "sign": -1})
    beat(3.0)
    s = c.state()
    bottom = np.array(s["cmd"])
    check("key jogs land exactly", np.allclose(bottom - start, [0, 0, -10], atol=0.01),
          f"moved {np.round(bottom - start, 3)} mm")
    send({"type": "grip", "value": 0})                   # release the wafer
    beat(3.5)
    check("jaw opened", c.state()["grip"]["act"] < 2, str(c.state()["grip"]))
    t0 = time.time()                                     # controller: +x at half stick for 2 s
    while time.time() - t0 < 2.0:
        send({"type": "vel", "v": [0.5, 0, 0]})
        time.sleep(0.05)
    send({"type": "vel", "v": [0, 0, 0]})
    beat(1.5)
    s = c.state()
    away = np.array(s["cmd"])
    dx = away[0] - bottom[0]
    check("controller velocity moves then stops", 1.5 < dx < 2.6 and s["source"] == "hold",
          f"moved {dx:.2f} mm in x at 1 mm/s for 2 s; source {s['source']}")
    rec = s["rec"]
    print(f"      recorded {rec['mm']} mm, {rec['grips']} gripper action(s), {rec['s']} s")

    send({"type": "reverse"})
    log = []

    def watch():
        st = c.state()
        if st.get("connected"):
            log.append((time.time(), st["cmd"][2], st["grip"]["act"], st["source"]))
    beat(20.0, watch)
    s = c.state()
    end = np.array(s["cmd"])
    check("REVERSE returns to the FINE start", np.allclose(end, start, atol=0.02),
          f"end {np.round(end, 3)} vs start {np.round(start, 3)}")
    check("REVERSE closed the jaw (stalled on the wafer)", 80 < s["grip"]["act"] <= 85.5,
          f"grip {s['grip']}")
    t_closed = next((t for t, z, g, _ in log if g >= 84.0), None)
    t_rise = next((t for t, z, g, _ in log if z > bottom[2] + 0.2), None)
    check("REVERSE didn't rise before the jaw closed", t_closed and t_rise and t_rise > t_closed,
          f"jaw at 84% {t_closed and round(t_closed - log[0][0], 2)} s, rise "
          f"{t_rise and round(t_rise - log[0][0], 2)} s")
    check("REVERSE done -> hold, new recording", s["source"] == "hold" and s["rec"]["mm"] == 0)

    # ---- droop correction
    send({"type": "set", "values": {"droop_comp": False}})
    beat(2.0)
    sag = c.state()["err_mm"]
    send({"type": "set", "values": {"droop_comp": True}})
    beat(4.0)
    s = c.state()
    check("droop correction shrinks the error", s["err_mm"] < max(0.4, sag / 3),
          f"{sag} -> {s['err_mm']} mm")

    # ---- saved poses, edge of reach, A<->B
    send({"type": "pose_save", "name": "A"})
    for _ in range(40):
        send({"type": "jog", "axis": "y", "sign": 1})
    beat(4.0)
    send({"type": "pose_save", "name": "B"})
    beat(0.3)
    zs = []
    send({"type": "pose_goto", "name": "A"})
    t0 = time.time()
    while time.time() - t0 < 15 and (c.state().get("source") != "hold" or time.time() - t0 < 0.5):
        zs.append(c.state()["cmd"][2])
        send({"type": "heartbeat"})
        time.sleep(0.05)
    beat(1.0)
    s = c.state()
    a = np.array(c.poses["A"]["p"]) * 1e3
    check("goto arrives", np.allclose(s["cmd"], a, atol=0.05), f"{s['cmd']} vs {np.round(a, 2)}")
    check("goto arrives from above", max(zs) >= a[2] + 9.5, f"peak z {max(zs):.1f} vs {a[2]:.1f}")
    for _ in range(400):
        send({"type": "jog", "axis": "x", "sign": 1})
    beat(30.0)
    s = c.state()
    check("out-of-reach stops, no jump", s["source"] == "hold" and s["warn"], f"warn: {s['warn']}")
    send({"type": "pose_goto", "name": "A"})
    beat(25.0)
    s = c.state()
    check("gets back from the edge", np.allclose(s["cmd"], a, atol=0.05), f"{s['cmd']}")
    send({"type": "test_ab", "a": "A", "b": "B", "cycles": 1})
    t0 = time.time()
    while time.time() - t0 < 60 and (c.test is not None or time.time() - t0 < 1):
        beat(0.5)
    rows = measure.load_tuning(1)
    check("A<->B test recorded", rows and rows[-1]["kind"] == "sim" and rows[-1]["settle_err_mm"] is not None,
          str(rows[-1] if rows else None)[:160])

    print(f"loop {c.state()['loop_hz']} Hz")
    c.stop_flag.set()
    th.join(timeout=15)

    # ---- the wafer-into-a-gap workflow, arm pointed 25 deg off to the side
    f3 = SimFollower(start=(25.0, -20.0, 30.0, 60.0, 0.0))
    f3.wafer_at = 85.0
    c3 = control.Controller(f3)
    t3 = threading.Thread(target=c3.run, daemon=True)
    t3.start()

    def beat3(seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            c3.submit({"type": "heartbeat"})
            time.sleep(0.1)

    BASE_X = 38.8                     # mm: shoulder_pan's axis, in front of the model origin

    def cyl(st):                      # reach / heading / height measured from the base axis
        x, y, z = st["cmd"]
        return np.hypot(x - BASE_X, y), np.degrees(np.arctan2(y, x - BASE_X)), z

    c3.submit({"type": "connect"})
    beat3(1.2)
    c3.submit({"type": "teach_flat"})
    beat3(0.3)
    s0 = c3.state()
    r0, th0, z0 = cyl(s0)
    pan0 = s0["joints"]["shoulder_pan"]["cmd"]
    for _ in range(10):
        c3.submit({"type": "jog", "axis": "f", "sign": 1})        # 10 x 0.5 mm forward
    beat3(2.0)
    s1 = c3.state()
    r1, th1, z1 = cyl(s1)
    # the wafer's heading is the base angle (no wrist yaw): that must not change
    check("forward moves along the arm's heading, base doesn't turn",
          abs(r1 - r0 - 5.0) < 0.05 and abs(s1["joints"]["shoulder_pan"]["cmd"] - pan0) < 0.005,
          f"reach +{r1 - r0:.3f} mm, heading {th1 - th0:+.4f} deg, pan "
          f"{s1['joints']['shoulder_pan']['cmd'] - pan0:+.4f} deg")
    for _ in range(10):
        c3.submit({"type": "jog", "axis": "s", "sign": 1})
    beat3(2.0)
    r2, th2, z2 = cyl(c3.state())
    check("sideways swings around the base, reach unchanged", abs(r2 - r1) < 0.02 and th2 > th1,
          f"reach {r2 - r1:+.3f} mm, heading +{th2 - th1:.3f} deg")
    c3.submit({"type": "preset", "name": "slide"})
    beat3(1.0)
    sb = c3.state()
    before = cyl(sb)
    t0 = time.time()                                             # held key: glide at 2 mm/s
    while time.time() - t0 < 1.5:
        c3.submit({"type": "vel", "v": [2.0, 1.0, -1.0], "mmps": True})   # also tries sideways + down
        time.sleep(0.1)
    c3.submit({"type": "vel", "v": [0, 0, 0], "mmps": True})
    beat3(1.5)
    s3 = c3.state()
    after = cyl(s3)
    dpan = s3["joints"]["shoulder_pan"]["cmd"] - sb["joints"]["shoulder_pan"]["cmd"]
    check("SLIDE: only forward moves, level held", after[0] - before[0] > 2.5
          and abs(dpan) < 0.005 and abs(after[2] - before[2]) < 0.01
          and s3["tilt_cmd"] < 0.01,
          f"reach +{after[0] - before[0]:.2f} mm, base {dpan:+.4f} deg, "
          f"height {after[2] - before[2]:+.3f} mm, tilt {s3['tilt_cmd']} deg")
    c3.submit({"type": "preset", "name": "lower"})
    for _ in range(8):
        c3.submit({"type": "jog", "axis": "z", "sign": -1})
        c3.submit({"type": "jog", "axis": "f", "sign": 1})        # must be ignored
    beat3(2.5)
    low = cyl(c3.state())
    check("LOWER: only down moves", abs(low[2] - after[2] + 4.0) < 0.02 and abs(low[0] - after[0]) < 0.01,
          f"height {low[2] - after[2]:+.3f} mm, reach {low[0] - after[0]:+.3f} mm")
    c3.submit({"type": "grip", "value": 0})                      # release the wafer
    beat3(3.5)
    c3.submit({"type": "preset", "name": "free"})
    c3.submit({"type": "reverse", "path_only": True})            # RETREAT
    beat3(15.0)
    s4 = c3.state()
    check("RETREAT returns to the FINE start with the gripper still open",
          np.allclose(s4["cmd"], s0["cmd"], atol=0.02) and s4["grip"]["act"] < 2,
          f"end {s4['cmd']} vs {s0['cmd']}, grip {s4['grip']}")
    c3.stop_flag.set()
    t3.join(timeout=15)

    # ---- regression (14 Oct, real arm): with flat NOT taught the held normal
    # lies along the wrist-roll axis; moves in perfectly good poses were refused.
    for name, start in [("working pose", (0.0, -20.0, 30.0, 60.0, 0.0)),
                        ("folded rest pose", (-1.54, -96.92, 95.30, 11.3, 0.0))]:
        f2 = SimFollower(start=start)
        f2.ramp_to = lambda target, speed: None
        c2 = control.Controller(f2)
        t2 = threading.Thread(target=c2.run, daemon=True)
        t2.start()

        def beat2(seconds):
            t0 = time.time()
            while time.time() - t0 < seconds:
                c2.submit({"type": "heartbeat"})
                time.sleep(0.2)
        c2.submit({"type": "connect"})
        beat2(1.2)
        q_start = np.array([c2.state()["joints"][j]["cmd"] for j in control.BODY])
        moved = []
        for axis, sign in [("x", 1), ("x", -1), ("y", 1), ("y", -1), ("z", 1), ("z", -1)]:
            b = c2.state()["cmd"]["xyz".index(axis)]
            for _ in range(10):
                c2.submit({"type": "jog", "axis": axis, "sign": sign})
            beat2(2.0)
            moved.append(round(abs(c2.state()["cmd"]["xyz".index(axis)] - b), 2))
        check(f"jogs every direction from the {name} (flat not taught)", min(moved) >= 4.9,
              f"moved {moved} mm of 5")
        # (14 Oct, real arm) roll used to wander -15..+29 deg during such moves
        roll_now = c2.state()["joints"]["wrist_roll"]["cmd"]
        check(f"wrist roll stays pinned ({name})", abs(roll_now - q_start[4]) < 0.1,
              f"roll {roll_now - q_start[4]:+.3f} deg")
        if name == "working pose":
            q0 = np.array([c2.state()["joints"][j]["cmd"] for j in control.BODY])
            for _ in range(10):
                c2.submit({"type": "orbit", "sign": 1})          # 10 x 0.5 deg anticlockwise
            beat2(3.0)
            q1 = np.array([c2.state()["joints"][j]["cmd"] for j in control.BODY])
            dq = q1 - q0
            # shoulder_pan's axis points down in the URDF: anticlockwise is negative
            check("orbit turns only the base, by the requested angle",
                  abs(abs(dq[0]) - 5.0) < 0.02 and np.max(np.abs(dq[1:])) < 0.02,
                  f"joint change {np.round(dq, 3)} deg")
        c2.stop_flag.set()
        t2.join(timeout=15)
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
