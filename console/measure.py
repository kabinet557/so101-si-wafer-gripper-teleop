r"""Running measurements: everything the precision corrections need, collected
while you work instead of in one big calibration session.

- **Run log** (runs/*.csv, not committed): every control cycle, i.e. goal,
  command, actual tool position, joints commanded/sent/present, gripper.
- **Settled samples** (measurements/settled.jsonl, committed): each time the
  arm comes to rest at a new target, one record of commanded vs. actual joint
  angles, the direction each joint last moved (backlash is direction
  dependent), servo load and temperature, and whether droop compensation was
  on. Over sessions this becomes the sag and backlash model per joint.
- **Live metrics** (UI): tracking error (actual vs. commanded tool position),
  roughness (the jittery part of the tool's velocity), settle error.
- **Tuning runs** (measurements/tuning.jsonl, committed): A<->B test moves with
  the parameters used and the metrics they produced.
"""

from __future__ import annotations

import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from config import JOINTS

BODY = JOINTS[:5]
REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
MEAS = REPO / "measurements"


def configure(meas_dir: Path, runs_dir: Path) -> None:
    """Point all measurement files somewhere else (the simulator uses this, so
    simulated data never mixes with the real arm's)."""
    global MEAS, RUNS
    MEAS, RUNS = Path(meas_dir), Path(runs_dir)


def _r(x, n=4):
    return [round(float(v), n) for v in x]


class RunLog:
    def __init__(self, tag: str):
        RUNS.mkdir(exist_ok=True)
        self.path = RUNS / f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}.csv"
        self.f = self.path.open("w", newline="")
        self.w = csv.writer(self.f)
        cols = ["t", "source", *[f"goal_{a}" for a in "xyz"], *[f"cmd_{a}" for a in "xyz"],
                *[f"act_{a}" for a in "xyz"], "tilt_deg",
                *[f"qcmd_{j}" for j in BODY], *[f"qsent_{j}" for j in BODY],
                *[f"qact_{j}" for j in BODY], "grip_cmd", "grip_act"]
        self.w.writerow(cols)
        self.n = 0

    def row(self, t, source, goal, cmd, act, tilt, qcmd, qsent, qact, gcmd, gact):
        self.w.writerow([round(t, 4), source, *_r(np.asarray(goal) * 1e3, 3),
                         *_r(np.asarray(cmd) * 1e3, 3), *_r(np.asarray(act) * 1e3, 3),
                         round(tilt, 4), *_r(qcmd), *_r(qsent), *_r(qact),
                         round(gcmd, 2), round(gact, 2)])
        self.n += 1
        if self.n % 250 == 0:
            self.f.flush()

    def close(self):
        self.f.close()


class Settled:
    """Detects 'arrived and at rest' and records one sample per target."""

    HOLD_S = 1.0        # target unchanged and the arm still for this long
    STILL_DEG = 0.1     # max joint movement over HOLD_S that counts as still

    def __init__(self):
        MEAS.mkdir(exist_ok=True)
        self.path = MEAS / "settled.jsonl"
        self.since = None
        self.ref_target = None
        self.ref_q = None
        self.taken = False
        self.last_dir = np.zeros(len(BODY))
        self.prev_cmd = None
        self.samples = self._load()

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        return out

    def update(self, now, target_p, q_cmd, q_act, extra: dict) -> dict | None:
        q_cmd, q_act = np.asarray(q_cmd), np.asarray(q_act)
        if self.prev_cmd is not None:
            d = q_cmd - self.prev_cmd
            moving = np.abs(d) > 1e-4
            self.last_dir[moving] = np.sign(d[moving])
        self.prev_cmd = q_cmd.copy()

        if (self.ref_target is None or np.linalg.norm(target_p - self.ref_target) > 2e-5
                or np.max(np.abs(q_act - self.ref_q)) > self.STILL_DEG):
            self.ref_target, self.ref_q = np.array(target_p), q_act.copy()
            self.since, self.taken = now, False
            return None
        if self.taken or now - self.since < self.HOLD_S:
            return None
        self.taken = True
        rec = {"t": time.time(), "q_cmd": _r(q_cmd), "q_act": _r(q_act),
               "err": _r(q_cmd - q_act), "dir": [int(x) for x in self.last_dir], **extra}
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        self.samples.append(rec)
        return rec

    def summary(self) -> dict:
        """Per joint, from samples taken with droop compensation OFF (the raw
        servo behaviour): mean error approaching upward / downward, their
        difference (backlash estimate) and count. Plus the residual error with
        compensation ON."""
        raw = [s for s in self.samples if not s.get("droop_comp")]
        comp = [s for s in self.samples if s.get("droop_comp")]
        out = {"n_raw": len(raw), "n_comp": len(comp), "joints": {}}
        for i, j in enumerate(BODY):
            up = [s["err"][i] for s in raw if s["dir"][i] > 0]
            dn = [s["err"][i] for s in raw if s["dir"][i] < 0]
            res = [abs(s["err"][i]) for s in comp]
            out["joints"][j] = {
                "err_up": round(float(np.mean(up)), 3) if up else None,
                "err_down": round(float(np.mean(dn)), 3) if dn else None,
                "backlash": round(float(np.mean(up) - np.mean(dn)), 3) if up and dn else None,
                "n_up": len(up), "n_down": len(dn),
                "residual": round(float(np.mean(res)), 3) if res else None,
            }
        tip = [s.get("tip_err_mm") for s in self.samples if s.get("tip_err_mm") is not None]
        tip_raw = [s["tip_err_mm"] for s in raw if s.get("tip_err_mm") is not None]
        tip_comp = [s["tip_err_mm"] for s in comp if s.get("tip_err_mm") is not None]
        out["tip_raw_mm"] = round(float(np.mean(tip_raw)), 3) if tip_raw else None
        out["tip_comp_mm"] = round(float(np.mean(tip_comp)), 3) if tip_comp else None
        out["n"] = len(tip)
        return out


class Live:
    """Tracking error and roughness over a sliding window, while moving."""

    def __init__(self, rate: float, window_s: float = 2.0):
        self.dt = 1.0 / rate
        self.n = int(window_s * rate)
        self.vel = deque(maxlen=self.n)
        self.track = deque(maxlen=self.n)
        self.errv = deque(maxlen=self.n)
        self.prev_act = None
        self.v_lp = np.zeros(3)
        self.alpha = 1 - np.exp(-2 * np.pi * 2.0 * self.dt)    # 2 Hz low-pass

    def update(self, p_cmd, p_act, moving: bool) -> None:
        if self.prev_act is not None:
            v = (p_act - self.prev_act) / self.dt * 1e3         # mm/s
            self.v_lp += self.alpha * (v - self.v_lp)
            if moving:
                self.vel.append(v - self.v_lp)                   # high-pass residual
                self.track.append(np.linalg.norm(p_cmd - p_act) * 1e3)
                self.errv.append((p_act - p_cmd) * 1e3)
        self.prev_act = p_act.copy()

    def metrics(self) -> dict:
        rough = float(np.sqrt(np.mean(np.sum(np.square(self.vel), axis=1)))) if self.vel else None
        track = float(np.mean(self.track)) if self.track else None
        # wobble: how much the tool's error vector varies while moving (its mean
        # is steady sag/lag; the variation is the bob you see)
        wob = float(np.linalg.norm(np.std(np.array(self.errv), axis=0))) if len(self.errv) > 10 else None
        return {"roughness_mm_s": None if rough is None else round(rough, 2),
                "tracking_mm": None if track is None else round(track, 2),
                "wobble_mm": None if wob is None else round(wob, 2)}

    def reset(self):
        self.vel.clear()
        self.track.clear()
        self.errv.clear()


def append_tuning(rec: dict) -> None:
    MEAS.mkdir(exist_ok=True)
    with (MEAS / "tuning.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")


def load_tuning(last: int = 12) -> list[dict]:
    p = MEAS / "tuning.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines()[-last:]:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows
