r"""Live marker view from one camera, or a headless measurement of what it sees.

Nothing here touches the arm.

    .venv\Scripts\python.exe vision\view.py                    # follower camera, live window
    .venv\Scripts\python.exe vision\view.py --camera 0         # by OpenCV index
    .venv\Scripts\python.exe vision\view.py --measure 90       # 90 frames, no window: stats

Live keys: q / Esc quit, s save the annotated frame to vision/outputs/.

`--measure` is the benchmark for "can we identify the box": hold the scene
still and it reports, per marker id, how often it was found and how much its
reported position, size, distance and angle jitter from frame to frame.

Distances marked `~` come from nominal intrinsics, not a calibration -- run
calib_intrinsics.py for real numbers.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from camera import Camera
from detect import Intrinsics, MarkerDetector, draw
from display import Window

OUT_DIR = Path(__file__).parent / "outputs"


def measure(cam: Camera, detector: MarkerDetector, intr: Intrinsics, frames: int) -> int:
    samples = defaultdict(list)
    detect_ms = []
    seq, t_first, frame = 0, None, None
    for _ in range(frames):
        frame, stamp, seq = cam.read(newer_than=seq)
        t_first = t_first or stamp
        t0 = time.perf_counter()
        found = detector.detect(frame)
        detect_ms.append((time.perf_counter() - t0) * 1000)
        for d in found:
            samples[d.id].append(d)
    elapsed = time.perf_counter() - t_first
    print(f"{cam.name}: {cam.width}x{cam.height}, {frames} frames at "
          f"{frames / elapsed:.1f} fps, detection {np.mean(detect_ms):.1f} ms/frame "
          f"(max {np.max(detect_ms):.1f})")
    print(f"intrinsics: {intr.source}")
    if not samples:
        print("no markers seen")
    for marker_id in sorted(samples):
        ds = samples[marker_id]
        c = np.array([d.center_px for d in ds])
        side = np.array([d.side_px for d in ds])
        ang = np.array([d.angle_deg for d in ds])
        size = f"{ds[0].size_m * 1000:g} mm" if ds[0].size_m else "not in our table"
        print(f"  id {marker_id:2d} ({size}): seen {len(ds)}/{frames}"
              f"   centre ({c[:, 0].mean():.1f}, {c[:, 1].mean():.1f}) px "
              f"+/- {c.std(axis=0).max():.2f}"
              f"   side {side.mean():.1f} px   rot {ang.mean():+.1f} +/- {ang.std():.2f} deg")
        if ds[0].tvec is not None:
            t = np.array([d.tvec for d in ds])
            dist = np.linalg.norm(t, axis=1)
            tilt = np.array([d.tilt_deg for d in ds])
            amb = np.array([d.ambiguity for d in ds])
            approx = "~" if ds[0].approximate else ""
            print(f"         distance {approx}{dist.mean() * 100:.2f} cm "
                  f"+/- {dist.std() * 1000:.2f} mm   xyz jitter "
                  f"{t.std(axis=0).max() * 1000:.2f} mm   tilt {tilt.mean():.1f} "
                  f"+/- {tilt.std():.1f} deg   reproj {np.mean([d.reproj_px for d in ds]):.2f} px"
                  f"   pose ambiguity {np.median(amb):.1f}x")
    OUT_DIR.mkdir(exist_ok=True)
    shot = frame.copy()
    draw(shot, detector.detect(shot), intr)
    path = OUT_DIR / f"view_{cam.name}.png"
    cv2.imwrite(str(path), shot)
    print(f"annotated frame: {path}")
    return 0


def live(cam: Camera, detector: MarkerDetector, intr: Intrinsics) -> int:
    win = Window(f"markers - {cam.name}   (q quit, s save)")
    seq, last, fps = 0, time.perf_counter(), 0.0
    while not win.closed:
        frame, _, seq = cam.read(newer_than=seq)
        frame = frame.copy()
        found = detector.detect(frame)
        draw(frame, found, intr)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        status = f"{fps:4.1f} fps   {len(found)} marker(s)   intrinsics: {intr.source}"
        cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        win.show(frame)
        key = win.key()
        if key in ("q", "Escape"):
            break
        if key == "s":
            OUT_DIR.mkdir(exist_ok=True)
            path = OUT_DIR / f"view_{cam.name}_{int(time.time())}.png"
            cv2.imwrite(str(path), frame)
            print(f"saved {path}")
    win.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="follower", help="a role in cameras.CAMERA_PORTS, or an index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--exposure", type=float, default=None,
                        help="manual exposure (DirectShow: log2 seconds, e.g. -7); "
                             "default leaves auto exposure on")
    parser.add_argument("--measure", type=int, default=0, metavar="FRAMES",
                        help="no window: read this many frames and print statistics")
    args = parser.parse_args()

    with Camera(args.camera, args.width, args.height, exposure=args.exposure) as cam:
        intr = Intrinsics.for_camera(cam.name, cam.width, cam.height)
        detector = MarkerDetector(intr)
        if args.measure:
            return measure(cam, detector, intr, args.measure)
        return live(cam, detector, intr)


if __name__ == "__main__":
    raise SystemExit(main())
