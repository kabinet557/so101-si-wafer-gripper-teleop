r"""Find our ArUco markers in a frame and estimate where each one is.

Every marker id has one printed size (markers.MARKER_SIZES_MM), so a detection
comes back already scaled: the distance to it in metres, not just its pixels.

Pose needs the camera's intrinsics. With a calibration file from
calib_intrinsics.py the numbers are real. Without one, a nominal pinhole model
is used -- focal length from the webcam's quoted 95 deg diagonal field of view,
no lens distortion -- and every pose is flagged `approximate`. Expect several
percent of distance error from that, which is what the calibration is for.

Pose comes from cv2.solvePnPGeneric with SOLVEPNP_IPPE_SQUARE, which is built for
exactly this: four corners of a square of known side. A flat square seen
nearly face-on has two poses that fit almost equally well (tilted toward or away
from the camera); both are kept, and the better-fitting one is reported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import markers

CALIB_DIR = Path(__file__).parent / "calib"

# Lenovo FHD webcam, quoted diagonal field of view. Only used until the camera
# has been calibrated.
NOMINAL_DIAGONAL_FOV_DEG = 95.0


@dataclass
class Intrinsics:
    K: np.ndarray                 # 3x3 camera matrix
    dist: np.ndarray              # distortion coefficients
    size: tuple[int, int]         # (width, height) the calibration was made at
    approximate: bool = False
    source: str = ""

    @staticmethod
    def nominal(width: int, height: int,
                diagonal_fov_deg: float = NOMINAL_DIAGONAL_FOV_DEG) -> "Intrinsics":
        f = 0.5 * np.hypot(width, height) / np.tan(np.radians(diagonal_fov_deg) / 2.0)
        K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])
        return Intrinsics(K, np.zeros(5), (width, height), approximate=True,
                          source=f"nominal {diagonal_fov_deg:g} deg FOV")

    @staticmethod
    def load(path: Path) -> "Intrinsics":
        data = json.loads(Path(path).read_text())
        return Intrinsics(np.asarray(data["camera_matrix"], dtype=float),
                          np.asarray(data["dist_coeffs"], dtype=float).ravel(),
                          tuple(data["image_size"]), approximate=False, source=str(path))

    @staticmethod
    def for_camera(name: str, width: int, height: int) -> "Intrinsics":
        """The saved calibration for this camera if there is one, else nominal."""
        path = CALIB_DIR / f"{name}_intrinsics.json"
        if path.exists():
            intr = Intrinsics.load(path)
            if tuple(intr.size) != (width, height):
                raise SystemExit(f"{path.name} was calibrated at {intr.size[0]}x{intr.size[1]}, "
                                 f"but the camera is running at {width}x{height}")
            return intr
        return Intrinsics.nominal(width, height)


@dataclass
class Detection:
    id: int
    corners: np.ndarray           # 4x2 pixels: top-left, top-right, bottom-right, bottom-left
    size_m: float | None          # printed side, None if the id is not in our table
    center_px: np.ndarray = field(default=None)
    side_px: float = 0.0          # mean edge length in the image
    angle_deg: float = 0.0        # in-plane rotation of the top edge, image frame
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None  # marker centre in the camera frame, metres
    reproj_px: float = float("nan")
    ambiguity: float = float("nan")  # 2nd-best / best reprojection error; near 1 = unsure
    approximate: bool = True

    @property
    def distance_m(self) -> float | None:
        return None if self.tvec is None else float(np.linalg.norm(self.tvec))

    @property
    def tilt_deg(self) -> float | None:
        """Angle between the marker's face and the camera's line of sight to it."""
        if self.rvec is None:
            return None
        normal = cv2.Rodrigues(self.rvec)[0][:, 2]
        sight = self.tvec.ravel() / np.linalg.norm(self.tvec)
        return float(np.degrees(np.arccos(np.clip(abs(normal @ sight), 0.0, 1.0))))


def _object_points(side: float) -> np.ndarray:
    h = side / 2.0
    # The corner order solvePnP's IPPE_SQUARE mode requires, which is also the
    # order ArUco reports corners in.
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


class MarkerDetector:
    def __init__(self, intrinsics: Intrinsics | None = None):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(markers.aruco_dictionary(), params)
        self.intrinsics = intrinsics

    def detect(self, frame: np.ndarray) -> list[Detection]:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return []
        out = []
        for c, marker_id in zip(corners, ids.ravel()):
            c = c.reshape(4, 2).astype(np.float64)
            edges = np.roll(c, -1, axis=0) - c
            top = c[1] - c[0]
            d = Detection(
                id=int(marker_id), corners=c, size_m=markers.marker_size_m(int(marker_id)),
                center_px=c.mean(axis=0), side_px=float(np.linalg.norm(edges, axis=1).mean()),
                angle_deg=float(np.degrees(np.arctan2(top[1], top[0]))))
            if d.size_m is not None and self.intrinsics is not None:
                self._pose(d)
            out.append(d)
        return out

    def _pose(self, d: Detection) -> None:
        intr = self.intrinsics
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            _object_points(d.size_m), d.corners, intr.K, intr.dist,
            flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not n:
            return
        errs = np.asarray(errs, dtype=float).ravel()
        order = np.argsort(errs)
        best = int(order[0])
        d.rvec, d.tvec = rvecs[best].ravel(), tvecs[best].ravel()
        d.reproj_px = float(errs[best])
        if len(errs) > 1:
            d.ambiguity = float(errs[order[1]] / max(errs[best], 1e-9))
        d.approximate = intr.approximate


def draw(frame: np.ndarray, detections: list[Detection], intrinsics: Intrinsics | None) -> None:
    """Outline, id, size, distance and angle for each detection, in place."""
    for d in detections:
        pts = d.corners.astype(int)
        colour = (0, 200, 0) if d.size_m is not None else (0, 0, 255)
        cv2.polylines(frame, [pts], True, colour, 2)
        cv2.circle(frame, tuple(pts[0]), 5, (0, 0, 255), -1)          # corner 0
        cx, cy = d.center_px.astype(int)
        cv2.drawMarker(frame, (cx, cy), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
        lines = [f"id {d.id}" + (f"  {d.size_m * 1000:g}mm" if d.size_m else "  (not ours)"),
                 f"{d.side_px:.0f}px  rot {d.angle_deg:+.1f}"]
        if d.tvec is not None:
            approx = "~" if d.approximate else ""
            lines.append(f"dist {approx}{d.distance_m * 100:.1f}cm  tilt {d.tilt_deg:.0f}")
            if intrinsics is not None:
                cv2.drawFrameAxes(frame, intrinsics.K, intrinsics.dist, d.rvec, d.tvec,
                                  d.size_m * 0.5, 2)
        x, y = pts[:, 0].max() + 8, pts[:, 1].min() + 14
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (x, y + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, text, (x, y + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
