r"""Tool-space IK for the wafer: position plus the direction of the wafer's normal.

The SO-101 has 5 joints. A full 6-DOF pose is over-constrained, but tool
position (3) plus the direction of one tool-fixed vector (2: a direction has
two degrees of freedom) is exactly 5. The vector is the wafer's normal in the
tool frame, `n_tool`. "Level" means that normal points straight up in the
world. Rotation of the wafer about its own normal is not controlled; it
follows from shoulder_pan.

`n_tool` is taught, not taken from the URDF: put the wafer flat on a surface
and press "teach flat". shoulder_lift, elbow_flex and wrist_flex rotate about
parallel axes, so the tool's tilt is their sum plus constant offsets. Any
constant error in their calibrated zeros, or in the jaw's mounting, is
therefore absorbed by teaching, whatever the arm's configuration.
"""

from __future__ import annotations

import numpy as np

import kinematics
from kinematics import ARM_JOINTS, SO101Kinematics

Z_UP = np.array([0.0, 0.0, 1.0])
# Pull of task-redundant joints back toward the warm start (see solve). Off:
# measured in sim on 14 Oct, 0.5 kept wrist roll ~3 deg closer in one pose but
# stopped a saved-pose move from getting back from the edge of reach, and
# turning the held normal with the base (control.py) already removed the big
# roll excursions it was meant for.
NULL_GAIN = 0.0


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def angle_deg(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))


def rotate(v, axis, deg) -> np.ndarray:
    """Rodrigues rotation of v about axis by deg."""
    k = unit(axis)
    t = np.radians(deg)
    v = np.asarray(v, dtype=float)
    return v * np.cos(t) + np.cross(k, v) * np.sin(t) + k * np.dot(k, v) * (1 - np.cos(t))


class ToolIK:
    """Damped least squares on [position; normal direction], warm-started.

    Called every control cycle from the previous solution, so a few iterations
    suffice; a solution that needs a big joint jump is reported, not taken.
    """

    def __init__(self, limits_deg: dict[str, tuple[float, float]],
                 kin: SO101Kinematics | None = None):
        self.kin = kin or SO101Kinematics()
        # Intersect the follower's calibrated range with the URDF's.
        self.lo = np.array([max(limits_deg[j][0], self.kin.limits_deg[j][0]) for j in ARM_JOINTS])
        self.hi = np.array([min(limits_deg[j][1], self.kin.limits_deg[j][1]) for j in ARM_JOINTS])
        self.n_tool = np.array([0.0, 0.0, 1.0])   # replaced by teach_flat()

    # ---------------------------------------------------------------- FK
    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Tool position (m) and the world direction of n_tool."""
        T = self.kin.fk(q)
        return T[:3, 3].copy(), T[:3, :3] @ self.n_tool

    def teach_flat(self, q: np.ndarray, up=Z_UP) -> None:
        """Record which tool-frame direction points up when the wafer is flat."""
        R = self.kin.fk(q)[:3, :3]
        self.n_tool = unit(R.T @ np.asarray(up, dtype=float))

    def hold_current(self, q: np.ndarray) -> None:
        """Without a taught flat: hold the jaw's current 'up' direction.

        The obvious default, the jaw's own axis, is the wrist-roll axis, so
        rolling the wrist doesn't change it: roll was left free and on the
        real arm (14 Oct) drifted over a 44 deg span (-15..+29) during FINE
        moves, spinning the wafer about the jaw. Any direction perpendicular to
        the roll axis pins roll; take the one closest to world up (the jaw's
        x axis if the jaw itself points straight up or down)."""
        T = self.kin.fk(q)
        R = T[:3, :3]
        a = self.kin.jacobian_pose(q)[3:, 4]                 # roll axis, world
        a_t = unit(R.T @ a)
        up_t = R.T @ Z_UP
        v = up_t - np.dot(up_t, a_t) * a_t
        if np.linalg.norm(v) < 0.2:                          # jaw near vertical
            x = np.array([1.0, 0.0, 0.0])
            v = x - np.dot(x, a_t) * a_t
        self.n_tool = unit(v)

    def tilt_deg(self, q: np.ndarray) -> float:
        """How far the wafer is from level, in degrees."""
        return angle_deg(self.fk(q)[1], Z_UP)

    def conditioning(self, q: np.ndarray, rot_scale: float = 0.15) -> float:
        """Smallest singular value of the task Jacobian [position; normal].

        Measured reaching straight out, level: ~0.05 in the normal workspace,
        0.03 at 30 mm from the edge of reach, 0.019 at 12 mm, 0 at the edge,
        where the elbow is straight and IK stops converging.
        """
        _, n = self.fk(q)
        J = self.kin.jacobian_pose(q)
        P = np.eye(3) - np.outer(n, n)
        A = np.vstack([J[:3], rot_scale * (P @ J[3:])])
        s = np.linalg.svd(A, compute_uv=False)
        return float(s[-1])

    # ---------------------------------------------------------------- IK
    def solve(self, p_target, n_target, q0, iters: int = 30, damping: float = 0.004,
              rot_scale: float = 0.15, null_gain: float = NULL_GAIN) -> tuple[np.ndarray, float, float]:
        """Returns (q_deg, position error m, normal error deg).

        `rot_scale` (m per rad) weighs orientation against position when both
        can't be met (workspace edge): 1 deg of tilt ~ 2.6 mm.
        """
        p_t = np.asarray(p_target, dtype=float)
        n_t = unit(n_target)
        q_ref = np.clip(np.asarray(q0, dtype=float).copy(), self.lo, self.hi)
        q = q_ref.copy()
        for _ in range(iters):
            p, n = self.fk(q)
            e_p = p_t - p
            e_r = np.cross(n, n_t)              # axis * sin(angle), world frame
            if np.linalg.norm(e_p) < 2e-5 and np.linalg.norm(e_r) < 2e-4:
                break
            J = self.kin.jacobian_pose(q)       # 6x5: m/rad, rad/rad (world)
            # Rotation about n itself doesn't move n: drop that component.
            P = np.eye(3) - np.outer(n, n)
            A = np.vstack([J[:3], rot_scale * (P @ J[3:])])
            e = np.concatenate([e_p, rot_scale * e_r])
            M = A.T @ np.linalg.inv(A @ A.T + damping ** 2 * np.eye(6))
            dq = M @ e
            # Joints the task doesn't need (e.g. wrist roll when the wafer
            # normal lies along the roll axis) drift back toward where they
            # were, instead of being used, through the tool point's small
            # offset from the roll axis, as a lever for position.
            if null_gain:
                dq += (np.eye(len(q)) - M @ A) @ (null_gain * np.radians(q_ref - q))
            step = np.linalg.norm(dq)
            if step > 0.05:                     # ~3 deg per iteration
                dq *= 0.05 / step
            q = np.clip(q + np.degrees(dq), self.lo, self.hi)
        p, n = self.fk(q)
        return q, float(np.linalg.norm(p_t - p)), angle_deg(n, n_t)


__all__ = ["ToolIK", "Z_UP", "unit", "angle_deg", "rotate", "ARM_JOINTS", "kinematics"]
