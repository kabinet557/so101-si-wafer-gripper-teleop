r"""Feed-forward for the STS3215's following error during motion.

Measured on the real arm (14 Oct, FINE run logs, ~30 000 moving cycles): while
a gravity-loaded joint moves, its error (encoder - sent goal) is mostly

    err ~ -lag * v  -  dir * sign(v)  +  const

    joint          lag     dir      error spread -> after removing those terms
    shoulder_lift  117 ms  0.47 deg  1.08 deg -> 0.49
    elbow_flex     161 ms  0.57 deg  1.18 deg -> 0.61
    wrist_flex     115 ms  0.36 deg  0.90 deg -> 0.35

i.e. the servo trails its goal by ~0.12-0.16 s, and gear backlash / friction
add a step that flips with the direction of motion. Starting, stopping and
reversing the loaded joints (forward/back, up/down moves) changes both, which
is the tool's bobbing; sideways moves load nothing and don't bob.

Feed-forward sends each joint's goal ahead of the command by what the servo
will lose:  sent = cmd + lag * v + dir * s,  where s follows sign(v) smoothly
and is HELD after a joint stops (backlash stays on the side it was taken up
on; dropping it at rest would make the arm step back by `dir`). The constant
(gravity sag at rest) is left to the at-rest droop integrator.

Coefficients are fitted from the console's own run logs (fit_runs), so they
track this arm, this gripper and this payload.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
FIT_JOINTS = [0, 1, 2, 3]
V_MOVING = 0.3          # deg/s: below this a joint counts as stopped
S_RATE = 1 / 0.15       # direction state slews from -1 to +1 in 0.3 s


def fit_runs(paths: list[Path], min_samples: int = 300) -> dict:
    """Fit lag/dir per joint from run logs (FINE cycles only). Returns
    {"joints": {name: {lag_s, dir_deg, n, spread_deg, resid_deg}}, "files": [...]}."""
    t_all, qs_all, qa_all = [], [], []
    used = []
    for p in paths:
        try:
            rows = [r for r in csv.DictReader(open(p)) if r["source"].startswith("fine")]
        except Exception:
            continue
        if len(rows) < 100:
            continue
        used.append(Path(p).name)
        t = np.array([float(r["t"]) for r in rows])
        qs = np.array([[float(r[f"qsent_{j}"]) for j in JOINTS] for r in rows])
        qa = np.array([[float(r[f"qact_{j}"]) for j in JOINTS] for r in rows])
        t_all.append(t); qs_all.append(qs); qa_all.append(qa)
    out = {"joints": {}, "files": used}
    if not used:
        return out
    V, S, E = [], [], []
    for t, qs, qa in zip(t_all, qs_all, qa_all):
        dt = np.diff(t)
        ok = (dt > 0.01) & (dt < 0.05)
        v = np.zeros_like(qs)
        v[1:][ok] = np.diff(qs, axis=0)[ok] / dt[ok][:, None]
        k = 10
        v = np.array([np.convolve(v[:, m], np.ones(k) / k, mode="same") for m in range(5)]).T
        V.append(v); E.append(qa - qs)
    V, E = np.vstack(V), np.vstack(E)
    for m in FIT_JOINTS:
        mv = np.abs(V[:, m]) > V_MOVING
        if mv.sum() < min_samples:
            continue
        X = np.c_[V[mv, m], np.sign(V[mv, m]), np.ones(mv.sum())]
        w, *_ = np.linalg.lstsq(X, E[mv, m], rcond=None)
        r = E[mv, m] - X @ w
        lag, dirs = -float(w[0]), -float(w[1])
        if not (0.0 <= lag <= 0.4 and 0.0 <= dirs <= 2.0):     # implausible: don't use
            continue
        out["joints"][JOINTS[m]] = {"lag_s": round(lag, 4), "dir_deg": round(dirs, 3),
                                    "n": int(mv.sum()), "spread_deg": round(float(np.std(E[mv, m])), 3),
                                    "resid_deg": round(float(np.std(r)), 3)}
    return out


class FeedForward:
    def __init__(self):
        self.lag = np.zeros(5)
        self.dir = np.zeros(5)
        self.s = np.zeros(5)            # direction state, -1..+1, held at rest
        self.v = np.zeros(5)
        self.prev = None
        self.fitted = None

    def load(self, model: dict) -> None:
        self.fitted = model
        for name, c in model.get("joints", {}).items():
            i = JOINTS.index(name)
            self.lag[i], self.dir[i] = c["lag_s"], c["dir_deg"]

    def reset(self, q_cmd) -> None:
        self.prev = np.asarray(q_cmd, dtype=float).copy()
        self.v[:] = 0

    def offsets(self, q_cmd, dt: float, enabled: bool = True) -> np.ndarray:
        """Per-joint goal offset (deg) for this cycle."""
        q = np.asarray(q_cmd, dtype=float)
        if self.prev is None:
            self.reset(q)
        v_raw = (q - self.prev) / dt
        self.prev = q.copy()
        a = dt / (0.05 + dt)                        # light smoothing of the command rate
        self.v += a * (v_raw - self.v)
        moving = np.abs(self.v) > V_MOVING
        target = np.where(moving, np.sign(self.v), self.s)
        self.s += np.clip(target - self.s, -S_RATE * dt, S_RATE * dt)
        if not enabled:
            return np.zeros(5)
        return self.lag * self.v + self.dir * self.s


def save(model: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(model, indent=2))


def load(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None
