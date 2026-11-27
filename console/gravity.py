r"""Gravity compensation for position-controlled servos, by goal offsets.

The STS3215 runs its own position loop with a proportional gain, so a joint
carrying a gravity load settles short of its goal by roughly torque / gain.
On this arm that is ~13 mm at the tool (measured 14 Oct), and it CHANGES as
the loaded joints move, so the tool bobs by a few mm during forward/back and
up/down moves (median height-error swing 3.8-4.7 mm, up to 15.7; sideways
moves, which don't change the load, 0.0 mm).

So each joint gets an offset added to its goal that cancels its expected sag:

    offset_j(q) = a_j * tau_model_j(q) + b_j * tau_tip_j(q) + c_j

tau_model_j: gravity torque about joint j from the URDF's link masses;
tau_tip_j:   torque from a unit mass at the tool point (the wafer jaw and
             wafer are not the URDF's stock gripper);
a, b, c:     fitted per joint to settled samples (commanded vs encoder angle,
             droop correction off) collected by the console.

Applied every cycle, during motion too, unlike the at-rest integrator.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kinematics import ARM_JOINTS, SO101Kinematics, rpy_to_matrix  # noqa: F401

G = np.array([0.0, 0.0, -9.81])
LOADED = [1, 2, 3]                     # shoulder_lift, elbow_flex, wrist_flex


class GravityModel:
    def __init__(self, kin: SO101Kinematics | None = None, urdf_path=None):
        import re
        import xml.etree.ElementTree as ET
        self.kin = kin or SO101Kinematics()
        root = ET.parse(urdf_path or self.kin_urdf()).getroot()
        self.inertial = {}
        for link in root.findall("link"):
            ine = link.find("inertial")
            if ine is None:
                continue
            m = float(ine.find("mass").get("value"))
            o = ine.find("origin")
            com = np.fromstring(o.get("xyz", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
            if m > 1e-6:
                self.inertial[link.get("name")] = (m, com)
        self.coef = None

    @staticmethod
    def kin_urdf():
        from kinematics import URDF_PATH
        return URDF_PATH

    def _frames(self, q_deg):
        """World transform of every link along the chain, and each revolute
        joint's (origin, axis) in the world."""
        q = dict(zip(ARM_JOINTS, np.asarray(q_deg, dtype=float)))
        T = np.eye(4)
        links, joints = {"base_link": T.copy()}, {}
        for jname in self.kin.chain:
            j = self.kin.joints[jname]
            T = T @ j["T"]
            if j["type"] == "revolute":
                joints[jname] = (T[:3, 3].copy(), T[:3, :3] @ j["axis"])
                a = np.radians(q.get(jname, 0.0))
                c, s = np.cos(a), np.sin(a)
                Rz = np.eye(4)
                Rz[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                T = T @ Rz
            links[j["child"]] = T.copy()
        return links, joints

    def features(self, q_deg) -> np.ndarray:
        """3 x 2: for shoulder_lift, elbow_flex, wrist_flex: [tau_model, tau_tip]
        (N m per... unit mass for the tip term)."""
        links, joints = self._frames(q_deg)
        tip = links[self.kin.chain and "gripper_frame_link"][:3, 3]
        order = list(links)
        out = np.zeros((len(LOADED), 2))
        for k, ji in enumerate(LOADED):
            jname = ARM_JOINTS[ji]
            o, ax = joints[jname]
            # links downstream of this joint
            child = self.kin.joints[jname]["child"]
            down = order[order.index(child):]
            tau = 0.0
            for ln in down:
                if ln in self.inertial:
                    m, com = self.inertial[ln]
                    pc = (links[ln] @ np.r_[com, 1.0])[:3]
                    tau += np.dot(ax, np.cross(pc - o, m * G))
            out[k, 0] = tau
            out[k, 1] = np.dot(ax, np.cross(tip - o, 1.0 * G))
        return out

    # ---- fit / apply
    def fit(self, samples: list[dict]) -> dict:
        """samples: settled records with q_cmd and err (= cmd - act), droop
        correction off. Returns per-joint fit stats (R^2, residual, held-out)."""
        Q = np.array([s["q_cmd"] for s in samples])
        E = np.array([s["err"] for s in samples])
        F = np.array([self.features(q) for q in Q])            # n x 3 x 2
        self.coef = np.zeros((len(LOADED), 3))
        stats = {}
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(Q))
        cut = int(0.75 * len(Q))
        for k, ji in enumerate(LOADED):
            X = np.c_[F[:, k, :], np.ones(len(Q))]
            y = E[:, ji]
            # held-out check first
            w, *_ = np.linalg.lstsq(X[idx[:cut]], y[idx[:cut]], rcond=None)
            res_test = y[idx[cut:]] - X[idx[cut:]] @ w
            w, *_ = np.linalg.lstsq(X, y, rcond=None)           # then fit on all
            self.coef[k] = w
            res = y - X @ w
            stats[ARM_JOINTS[ji]] = {
                "n": int(len(y)), "err_std": round(float(np.std(y)), 3),
                "resid_std": round(float(np.std(res)), 3),
                "heldout_resid_std": round(float(np.std(res_test)), 3),
                "heldout_constant_only_std": round(float(np.std(y[idx[cut:]] - y[idx[:cut]].mean())), 3),
                "coef": [round(float(x), 4) for x in w]}
        return stats

    def offsets(self, q_deg) -> np.ndarray:
        """Goal offset (deg) for all 5 joints: add to the commanded angle."""
        out = np.zeros(5)
        if self.coef is None:
            return out
        F = self.features(q_deg)
        for k, ji in enumerate(LOADED):
            out[ji] = float(np.r_[F[k], 1.0] @ self.coef[k])
        return out

    def save(self, path: Path, stats: dict) -> None:
        path.write_text(json.dumps({"coef": self.coef.tolist(), "stats": stats}, indent=2))

    def load(self, path: Path) -> bool:
        try:
            self.coef = np.array(json.loads(Path(path).read_text())["coef"])
            return True
        except Exception:
            return False
