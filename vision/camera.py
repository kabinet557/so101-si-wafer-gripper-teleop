r"""A webcam that always hands back its newest frame, with the time it arrived.

A capture thread reads continuously and keeps only the latest frame. Reading
frames on demand instead lets the driver's buffer fill, and every frame the
caller gets is then several frames old -- fatal for anything that steers the arm
from the image. The arrival timestamp is kept so a controller can later line a
frame up with the joint angles the arm had when it was taken.

Named cameras (roles in CAMERA_PORTS, cameras.py at the repo root) are found
by the USB port they are plugged into, not by a fixed index, which Windows
reorders. An integer index also works, e.g. Camera(0).

Exposure is left on the camera's automatic setting unless `exposure` is given.
DirectShow keeps a manual exposure after the process exits, which would change
what every other script in the repo sees, so `close()` puts auto back.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import cameras  # noqa: E402

WIDTH, HEIGHT, FPS = 1280, 720, 30


def camera_index(name_or_index: str | int) -> int:
    if isinstance(name_or_index, int) or str(name_or_index).isdigit():
        return int(name_or_index)
    if name_or_index not in cameras.CAMERA_PORTS:
        raise SystemExit(f"unknown camera '{name_or_index}' "
                         f"(known: {', '.join(cameras.CAMERA_PORTS)})")
    return cameras.camera_indices()[name_or_index]


class Camera:
    """Use as a context manager, or call open() / close()."""

    def __init__(self, name_or_index: str | int = "follower", width: int = WIDTH,
                 height: int = HEIGHT, fps: int = FPS, exposure: float | None = None):
        self.name = str(name_or_index)
        self.index = camera_index(name_or_index)
        self.width, self.height, self.fps = width, height, fps
        self.exposure = exposure
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._seq = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def open(self) -> "Camera":
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError(f"camera {self.name} (index {self.index}) would not open -- "
                               "is another process holding it? DirectShow is exclusive.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # MJPG, and set it LAST. On DirectShow, setting the size or the frame
        # rate afterwards silently reverts to uncompressed YUY2, which these
        # webcams can only deliver at 10 fps at 720p. Measured: YUY2 10 fps,
        # MJPG 30 fps, on both cameras.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)          # manual
            cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"camera {self.name} opened but returned no frame")
        self.height, self.width = frame.shape[:2]            # what we actually got
        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            stamp = time.perf_counter()
            if not ok:
                time.sleep(0.005)
                continue
            with self._cond:
                self._frame, self._stamp = frame, stamp
                self._seq += 1
                self._cond.notify_all()

    def read(self, newer_than: int = 0, timeout: float = 2.0) -> tuple[np.ndarray, float, int]:
        """Newest frame (BGR), its arrival time (perf_counter), and its sequence number.

        Pass the last sequence number you saw to wait for a fresh frame rather
        than getting the same one twice.
        """
        deadline = time.perf_counter() + timeout
        with self._cond:
            while self._seq <= newer_than or self._frame is None:
                left = deadline - time.perf_counter()
                if left <= 0:
                    raise TimeoutError(f"camera {self.name}: no new frame in {timeout:.1f}s")
                self._cond.wait(left)
            return self._frame, self._stamp, self._seq

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            if self.exposure is not None:
                self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # back to auto
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()
