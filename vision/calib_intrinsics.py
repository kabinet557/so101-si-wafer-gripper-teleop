r"""Calibrate a camera's intrinsics with the ChArUco board (page 3 of the marker print).

Nothing here touches the arm. Hold the board in front of the camera and move it
around; views are captured automatically whenever the board is held still
somewhere new. Then the fit runs and writes vision/calib/<camera>_intrinsics.json,
which detect.py picks up from then on.

    .venv\Scripts\python.exe vision\calib_intrinsics.py                  # follower camera
    .venv\Scripts\python.exe vision\calib_intrinsics.py --camera 0       # by OpenCV index
    .venv\Scripts\python.exe vision\calib_intrinsics.py --add            # keep earlier views, add more
    .venv\Scripts\python.exe vision\calib_intrinsics.py --from-dir DIR   # refit saved views

Keys: space capture now, c calibrate with what you have, q / Esc quit.

What makes a good calibration (calib.io "best practices"):
  * cover the whole image, corners included -- distortion lives at the edges,
    and the dots drawn on screen show where you have been;
  * tilt the board up to ~45 deg in different directions, at several distances;
  * hold it still for each capture: motion blur moves corners;
  * keep it flat -- glue the page to card.

Every captured frame is saved under vision/outputs/calib_<camera>/ before
fitting, so a bad fit never costs the captures: rerun with --from-dir.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import markers
from camera import Camera
from display import Window

HERE = Path(__file__).parent
CALIB_DIR = HERE / "calib"
OUT_DIR = HERE / "outputs"

MIN_CORNERS = 10          # of 24 inner corners; fewer constrains the fit poorly
STILL_PX = 1.5            # mean corner motion between frames that counts as "held still"
NEW_VIEW_PX = 70.0        # how far the board must move to count as a new view
NEW_VIEW_SCALE = 0.2      # ...or how much its apparent size must change
TARGET_VIEWS = 25


def detect_board(detector: cv2.aruco.CharucoDetector, gray: np.ndarray):
    corners, ids, _, _ = detector.detectBoard(gray)
    if corners is None or ids is None or len(corners) < MIN_CORNERS:
        return None, None
    return corners.reshape(-1, 2), ids.ravel()


def fit(views: list[tuple[np.ndarray, np.ndarray]], size: tuple[int, int]) -> dict:
    """Calibrate, drop views that disagree with the rest, calibrate again."""
    board = markers.charuco_board()
    obj_pts, img_pts = [], []
    for corners, ids in views:
        obj, img = board.matchImagePoints(corners.reshape(-1, 1, 2).astype(np.float32),
                                          ids.reshape(-1, 1))
        obj_pts.append(obj.astype(np.float32))
        img_pts.append(img.astype(np.float32))

    def run(o, i):
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(o, i, size, None, None)
        per_view = []
        for oo, ii, r, t in zip(o, i, rvecs, tvecs):
            proj, _ = cv2.projectPoints(oo, r, t, K, dist)
            per_view.append(float(np.sqrt(np.mean(np.sum((proj - ii) ** 2, axis=2)))))
        return rms, K, dist, np.array(per_view)

    rms, K, dist, per_view = run(obj_pts, img_pts)
    keep = per_view <= max(2.0 * np.median(per_view), 0.5)
    dropped = int((~keep).sum())
    if dropped and keep.sum() >= 8:
        rms, K, dist, per_view = run([o for o, k in zip(obj_pts, keep) if k],
                                     [i for i, k in zip(img_pts, keep) if k])
    fov = [float(np.degrees(2 * np.arctan(size[0] / (2 * K[0, 0])))),
           float(np.degrees(2 * np.arctan(size[1] / (2 * K[1, 1]))))]
    return {"camera_matrix": K.tolist(), "dist_coeffs": dist.ravel().tolist(),
            "image_size": list(size), "rms_px": float(rms),
            "views": int(len(per_view)), "views_dropped": dropped,
            "worst_view_px": float(per_view.max()), "fov_deg": fov,
            "board": {"squares": list(markers.CHARUCO_SQUARES),
                      "square_mm": markers.CHARUCO_SQUARE_MM,
                      "marker_mm": markers.CHARUCO_MARKER_MM},
            "calibrated": time.time()}


def report_and_save(result: dict, camera: str) -> None:
    K = np.asarray(result["camera_matrix"])
    print(f"\n{result['views']} views ({result['views_dropped']} dropped as outliers)")
    print(f"reprojection RMS {result['rms_px']:.3f} px, worst view {result['worst_view_px']:.3f} px")
    print(f"fx {K[0, 0]:.1f}  fy {K[1, 1]:.1f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f}")
    print(f"field of view {result['fov_deg'][0]:.1f} x {result['fov_deg'][1]:.1f} deg")
    print(f"distortion {np.round(result['dist_coeffs'], 4).tolist()}")
    if result["rms_px"] > 1.0:
        print("RMS over 1 px -- blur, a curled board, or too few varied views. Consider redoing.")
    CALIB_DIR.mkdir(exist_ok=True)
    path = CALIB_DIR / f"{camera}_intrinsics.json"
    path.write_text(json.dumps(result, indent=2))
    print(f"wrote {path}")


def from_dir(directory: Path, camera: str) -> int:
    detector = cv2.aruco.CharucoDetector(markers.charuco_board())
    views, size = [], None
    for path in sorted(directory.glob("*.png")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        size = (gray.shape[1], gray.shape[0])
        corners, ids = detect_board(detector, gray)
        if corners is not None:
            views.append((corners, ids))
    print(f"{len(views)} usable views in {directory}")
    if len(views) < 8:
        raise SystemExit("need at least 8 views")
    report_and_save(fit(views, size), camera)
    return 0


def capture(cam: Camera, target: int, add: bool = False) -> int:
    detector = cv2.aruco.CharucoDetector(markers.charuco_board())
    save_dir = OUT_DIR / f"calib_{cam.name}"
    save_dir.mkdir(parents=True, exist_ok=True)
    views: list[tuple[np.ndarray, np.ndarray]] = []
    summaries: list[tuple[np.ndarray, float]] = []    # (centre, apparent size) per view
    coverage = np.zeros((cam.height, cam.width), np.uint8)
    if add:
        # Keep the earlier captures: show where they already cover, and fit
        # them together with the new ones.
        for path in sorted(save_dir.glob("*.png")):
            corners, ids = detect_board(detector, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
            if corners is None:
                continue
            views.append((corners, ids))
            centre = corners.mean(axis=0)
            summaries.append((centre, float(np.linalg.norm(corners - centre, axis=1).mean())))
            cv2.fillConvexPoly(coverage, cv2.convexHull(corners.astype(np.int32)), 1)
        print(f"kept {len(views)} earlier views; the green area is already covered")
    else:
        for old in save_dir.glob("*.png"):
            old.unlink()
    # Number new captures after the highest existing one.
    first_new = max((int(f.stem) for f in save_dir.glob("*.png") if f.stem.isdigit()), default=0)
    prev, seq, last_capture = None, 0, 0.0
    win = Window(f"calibrate {cam.name}   (space capture, c calibrate, q quit)")

    while not win.closed:
        frame, _, seq = cam.read(newer_than=seq)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect_board(detector, gray)
        show = frame.copy()
        show[coverage > 0] = (0.5 * show[coverage > 0] + (0, 90, 0)).astype(np.uint8)

        grab = False
        status = "no board"
        if corners is not None:
            for c in corners:
                cv2.circle(show, tuple(c.astype(int)), 4, (0, 0, 255), -1)
            centre = corners.mean(axis=0)
            spread = float(np.linalg.norm(corners - centre, axis=1).mean())
            still = False
            if prev is not None and prev[1].shape == ids.shape and np.all(prev[1] == ids):
                still = float(np.linalg.norm(corners - prev[0], axis=1).mean()) < STILL_PX
            novel = all(np.linalg.norm(centre - c) > NEW_VIEW_PX
                        or abs(spread - s) / s > NEW_VIEW_SCALE for c, s in summaries)
            status = (f"{len(corners)} corners  " + ("still" if still else "moving")
                      + ("" if novel else "  (already have this view)"))
            grab = still and novel and time.perf_counter() - last_capture > 0.8
            prev = (corners, ids)
        else:
            prev = None

        key = win.key()
        if key == "space" and corners is not None:
            grab = True
        if grab:
            views.append((corners, ids))
            summaries.append((corners.mean(axis=0),
                              float(np.linalg.norm(corners - corners.mean(axis=0), axis=1).mean())))
            hull = cv2.convexHull(corners.astype(np.int32))
            cv2.fillConvexPoly(coverage, hull, 1)
            first_new += 1                         # never overwrite an earlier capture
            cv2.imwrite(str(save_dir / f"{first_new:03d}.png"), frame)
            last_capture = time.perf_counter()
            print(f"captured view {len(views)}/{target} ({len(corners)} corners)")

        text = f"views {len(views)}/{target}   {status}"
        cv2.putText(show, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(show, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        win.show(show)

        if key in ("q", "Escape") or win.closed:
            win.close()
            print(f"quit without calibrating; {len(views)} views kept in {save_dir}")
            return 0
        if key == "c" or len(views) >= target:
            break

    win.close()
    if len(views) < 8:
        raise SystemExit(f"only {len(views)} views; need at least 8")
    report_and_save(fit(views, (cam.width, cam.height)), cam.name)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="follower", help="a role in cameras.CAMERA_PORTS, or an index")
    parser.add_argument("--views", type=int, default=TARGET_VIEWS,
                        help="total views to collect (earlier ones count with --add)")
    parser.add_argument("--add", action="store_true",
                        help="keep the earlier captures and add to them, instead of starting over")
    parser.add_argument("--from-dir", default=None,
                        help="fit from saved PNGs instead of capturing")
    args = parser.parse_args()
    if args.from_dir:
        return from_dir(Path(args.from_dir), args.camera)
    with Camera(args.camera) as cam:
        return capture(cam, args.views, add=args.add)


if __name__ == "__main__":
    raise SystemExit(main())
