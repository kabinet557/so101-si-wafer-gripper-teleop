r"""Starting point for camera-in-the-loop control of the follower.

Each cycle: take the newest camera frame, read the joints, ask `controller()`
for a target, and step the arm toward it (clamped to the calibrated range and
speed-limited by follower.FollowerArm). Fill in `controller()`.

    .venv\Scripts\python.exe closed_loop.py                  # dry run: camera + joints, arm limp
    .venv\Scripts\python.exe closed_loop.py --live --seconds 30

Dry run reads the follower without connecting lerobot (nothing is written, the
arm stays limp) and reports loop timing: how old each frame is when used, and
how long a joint read takes. Check that first; a controller acting on stale
frames oscillates.

--live connects the follower (it stiffens, after a small sag) and holds
wherever it is until `controller()` returns a target. At the end it returns to
the pose it started in and goes limp. Ctrl+C stops early the same way.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

# follower first: it sets the Ctrl+C environment variable before torch loads.
from follower import FollowerArm, make_follower, read_joints

sys.path.insert(0, str(Path(__file__).parent / "vision"))
from camera import Camera  # noqa: E402

RATE = 30.0   # Hz; the webcam delivers 30 fps (MJPG, 1280x720)


def controller(frame: np.ndarray, q: dict[str, float]) -> dict[str, float] | None:
    """Return joint targets (any subset; degrees, gripper %) or None to hold.

    `frame` is BGR, 1280x720. vision/detect.py finds ArUco markers and their
    pose (with vision/calib/follower_intrinsics.json); kinematics.py maps
    joints <-> tool position. Note kinematics' tool point is the stock SO-101
    gripper's, not the wafer jaw's: measure the offset before relying on it.
    """
    return None


def run(seconds: float, live: bool, camera: str) -> int:
    with Camera(camera) as cam:
        print(f"camera {cam.name} open: {cam.width}x{cam.height}", flush=True)
        if live:
            arm = FollowerArm(rate=RATE).connect()
            read = arm.read
        else:
            robot = make_follower()
            robot.bus.connect()                 # no configure(): nothing written
            arm = None
            read = lambda: read_joints(robot)   # noqa: E731
        ages, reads = [], []
        seq = 0
        try:
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < seconds:
                loop = time.perf_counter()
                frame, stamp, seq = cam.read(newer_than=seq)
                r0 = time.perf_counter()
                q = read()
                reads.append(time.perf_counter() - r0)
                ages.append(r0 - stamp)
                target = controller(frame, q)
                if live and target is not None:
                    arm.step(target)
                time.sleep(max(0.0, 1.0 / RATE - (time.perf_counter() - loop)))
        except KeyboardInterrupt:
            print("\ninterrupted", flush=True)
        finally:
            if arm is not None:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                print("returning to the start pose", flush=True)
                arm.home()
                arm.close()
                print("follower torque off", flush=True)
            else:
                robot.bus.port_handler.closePort()
    if ages:
        a, r = np.array(ages) * 1e3, np.array(reads) * 1e3
        print(f"{len(ages)} cycles in {seconds:.0f}s. frame age when used: median "
              f"{np.median(a):.0f} ms, max {a.max():.0f} ms. joint read: median "
              f"{np.median(r):.1f} ms, max {r.max():.1f} ms", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--live", action="store_true", help="connect and drive the follower")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--camera", default="follower",
                        help="a role in cameras.CAMERA_PORTS, or an OpenCV index")
    args = parser.parse_args()
    return run(args.seconds, args.live, args.camera)


if __name__ == "__main__":
    sys.exit(main())
