r"""A video window that works with the repo's OpenCV, which is a headless build.

`.venv` has opencv-python-headless (it comes in with lerobot), so cv2.imshow
fails with "The function is not implemented". Installing the GUI build beside
it would put two packages in charge of the same `cv2` module, in an environment
the rest of the repo depends on. Tkinter ships with Python and Pillow is already
installed, so the window is drawn with those instead.

Used like imshow/waitKey, from the main thread:

    win = Window("title")
    while not win.closed:
        win.show(frame)
        key = win.key()      # 'q', 'space', 'Escape', ... or None
    win.close()
"""

from __future__ import annotations

import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk


class Window:
    def __init__(self, title: str, max_fraction: float = 0.85):
        self.root = tk.Tk()
        self.root.title(title)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Key>", self._on_key)
        self.label = tk.Label(self.root, bd=0)
        self.label.pack()
        self._keys: list[str] = []
        self._photo = None
        self.closed = False
        # Shrink to fit the screen: 1280x720 plus a title bar does not fit on
        # a 1366x768 laptop display.
        self._max_w = self.root.winfo_screenwidth() * max_fraction
        self._max_h = self.root.winfo_screenheight() * max_fraction

    def _on_close(self) -> None:
        self.closed = True

    def _on_key(self, event) -> None:
        self._keys.append(event.keysym)

    def show(self, frame_bgr: np.ndarray) -> None:
        if self.closed:
            return
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self._max_w / w, self._max_h / h)
        if scale < 1.0:
            frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.label.configure(image=self._photo)
        self.root.update()

    def key(self) -> str | None:
        """The oldest key pressed since the last call, if any."""
        if not self.closed:
            self.root.update()
        return self._keys.pop(0) if self._keys else None

    def close(self) -> None:
        self.closed = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass
