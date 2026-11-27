r"""Printable ArUco markers for placeholder objects, and a ChArUco calibration board.

    .venv\Scripts\python.exe vision\markers.py            # writes vision/printables/aruco_markers.pdf
    .venv\Scripts\python.exe vision\markers.py --check    # render each page and detect what's on it

Each marker id has one fixed printed size, recorded in MARKER_SIZES_MM. Detection
code looks the size up by id, so a box, a card or a wafer can each carry a
different-sized marker and nothing has to be reconfigured to switch between
them. Pose estimation needs that size -- solvePnP scales the whole answer by it --
so the table is the contract between the paper and the code. **Never renumber
it**: sheets already printed would silently start reporting wrong distances.
Add new sizes on unused ids instead.

"Size" is the side of the black square, border included, which is what
solvePnP's object points are. The white margin around it (one cell wide) is the
quiet zone the detector needs; cut along the dashed line, not the black edge.

The last page is a ChArUco board for the camera-intrinsics calibration. It uses a
different dictionary (5x5) so its markers can never be mistaken for a placeholder.

The PDF is written by hand -- vector rectangles and the built-in Helvetica font --
so it prints at exact physical size with no extra dependency. Print at 100% /
"Actual size", never "Fit to page", and check the ruler on the page.
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import cv2
import numpy as np

OUT_FILE = Path(__file__).parent / "printables" / "aruco_markers.pdf"
PREVIEW_DIR = Path(__file__).parent / "outputs" / "markers"

# ---------------------------------------------------------------------------
# The contract between the printed sheet and the detector
# ---------------------------------------------------------------------------

DICTIONARY = cv2.aruco.DICT_4X4_50

# Marker id -> printed side of the black square, mm. Big ones for boxes seen
# from across the bench, small ones for things the size of a wafer: a 20 mm
# marker plus its quiet zone is 26.7 mm, which fits on a 30 mm wafer.
_BLOCKS = [
    (range(0, 1), 80.0),
    (range(1, 2), 60.0),
    (range(2, 4), 50.0),
    (range(4, 8), 40.0),
    (range(8, 14), 30.0),
    (range(14, 20), 25.0),
    (range(20, 26), 20.0),
    (range(26, 32), 15.0),
]
MARKER_SIZES_MM: dict[int, float] = {i: size for ids, size in _BLOCKS for i in ids}

# Calibration board: 5 x 7 squares of 35 mm with 28 mm markers. The ratio is
# chosen so every marker cell is a whole number of board pixels (see
# _charuco_rects), which keeps the printed marker edges exact.
CHARUCO_DICTIONARY = cv2.aruco.DICT_5X5_100
CHARUCO_SQUARES = (5, 7)
CHARUCO_SQUARE_MM = 35.0
CHARUCO_MARKER_MM = 28.0


def marker_size_m(marker_id: int) -> float | None:
    """Printed side of this marker in metres, or None if it is not one of ours."""
    size = MARKER_SIZES_MM.get(int(marker_id))
    return None if size is None else size / 1000.0


def aruco_dictionary():
    return cv2.aruco.getPredefinedDictionary(DICTIONARY)


def charuco_board():
    board = cv2.aruco.CharucoBoard(
        CHARUCO_SQUARES, CHARUCO_SQUARE_MM / 1000.0, CHARUCO_MARKER_MM / 1000.0,
        cv2.aruco.getPredefinedDictionary(CHARUCO_DICTIONARY))
    return board


# ---------------------------------------------------------------------------
# Page layout -- everything in mm, origin top-left, y downward
# ---------------------------------------------------------------------------

PAGE_W, PAGE_H = 210.0, 297.0        # A4
MARGIN = 10.0
GAP = 5.0
LABEL_H = 5.0
HEADER_H = 16.0
RULER_H = 16.0


def _runs_to_rects(black: np.ndarray, x0: float, y0: float, px: float) -> list:
    """Merge each row's black pixels into horizontal runs, one rectangle per run."""
    rects = []
    for r, row in enumerate(black):
        c, n = 0, len(row)
        while c < n:
            if row[c]:
                start = c
                while c < n and row[c]:
                    c += 1
                rects.append((x0 + start * px, y0 + r * px, (c - start) * px, px))
            else:
                c += 1
    return rects


def _marker_rects(marker_id: int, x: float, y: float, size: float) -> list:
    bits = cv2.aruco.generateImageMarker(aruco_dictionary(), marker_id, 6)  # 1 px per cell
    return _runs_to_rects(bits == 0, x, y, size / 6.0)


def _charuco_rects(x: float, y: float) -> list:
    # 70 px per square makes the 28 mm marker 56 px, i.e. exactly 8 px per cell
    # (5 data cells + 2 border), and the margin inside each square 7 px. Nothing
    # rounds, so the printed board matches the model OpenCV calibrates against.
    per_square = 70
    cols, rows = CHARUCO_SQUARES
    img = charuco_board().generateImage((cols * per_square, rows * per_square),
                                        marginSize=0, borderBits=1)
    return _runs_to_rects(img < 128, x, y, CHARUCO_SQUARE_MM / per_square)


def _header(ops: list, title: str, note: str) -> None:
    ops.append(("text", MARGIN, MARGIN + 5.0, 12.0, title))
    ops.append(("text", MARGIN, MARGIN + 11.0, 8.0, note))


def _ruler(ops: list, y: float) -> None:
    """100 mm scale bar. If it does not measure 100 mm, the print was scaled."""
    x = MARGIN
    ops.append(("line", x, y, x + 100.0, y, 0.3))
    for mm in range(0, 101, 5):
        tick = 4.0 if mm % 10 == 0 else 2.0
        ops.append(("line", x + mm, y, x + mm, y - tick, 0.3))
    ops.append(("text", x + 104.0, y - 0.5, 8.0,
                "must measure exactly 100 mm -- print at 100% / Actual size"))


class _Skyline:
    """Bottom-left skyline packer for one page's printable area.

    Rows of equal height waste the space beside a big marker, so an 80 mm card
    would get a page to itself. Tracking the lowest free edge across the width
    instead lets small cards drop into whatever gap is left.
    """

    def __init__(self, left: float, top: float, right: float, bottom: float):
        self.left, self.right, self.bottom = left, right, bottom
        self.segments = [(left, top, right - left)]          # (x, y, width)

    def place(self, w: float, h: float) -> tuple[float, float] | None:
        best = None
        for x, _, _ in self.segments:
            if x + w > self.right + 1e-9:
                continue
            y = max(sy for sx, sy, sw in self.segments if sx < x + w and sx + sw > x)
            if y + h <= self.bottom + 1e-9 and (best is None or (y, x) < best):
                best = (y, x)
        if best is None:
            return None
        y, x = best
        segments = []
        for sx, sy, sw in self.segments:                     # cut out [x, x + w)
            if sx < x:
                segments.append((sx, sy, min(sw, x - sx)))
            if sx + sw > x + w:
                start = max(sx, x + w)
                segments.append((start, sy, sx + sw - start))
        segments.append((x, y + h, w))
        segments.sort()
        merged = [segments[0]]
        for seg in segments[1:]:                              # join equal heights
            px, py, pw = merged[-1]
            if abs(py - seg[1]) < 1e-9 and abs(px + pw - seg[0]) < 1e-9:
                merged[-1] = (px, py, pw + seg[2])
            else:
                merged.append(seg)
        self.segments = merged
        return x, y


def layout_marker_pages() -> list[list]:
    """Pack every marker onto as few pages as it takes.

    One marker of each size goes in first, so page 1 alone is a full set -- a
    single print covers anything from a wafer to a box. The spare ids fill
    whatever space is left, then overflow onto further pages.
    """
    ids = list(MARKER_SIZES_MM)
    first_of_each = [min(i for i in ids if MARKER_SIZES_MM[i] == s)
                     for s in sorted(set(MARKER_SIZES_MM.values()), reverse=True)]
    spares = sorted((i for i in ids if i not in first_of_each),
                    key=lambda i: (-MARKER_SIZES_MM[i], i))

    pages: list[list] = []
    packers: list[_Skyline] = []
    for marker_id in first_of_each + spares:
        size = MARKER_SIZES_MM[marker_id]
        quiet = size / 6.0                       # one cell of white around it
        tile = size + 2 * quiet
        # The gap is added to every cell, so the area is extended by one gap on
        # the right and bottom to let the last cell sit flush with the margin.
        cell = (tile + GAP, tile + LABEL_H + GAP)
        # First fit over every page so far: a card too big for the gap left on
        # page 1 must not stop a smaller one from going there afterwards.
        spot, page = None, None
        for page, packer in enumerate(packers):
            spot = packer.place(*cell)
            if spot is not None:
                break
        if spot is None:
            pages.append([])
            packers.append(_Skyline(MARGIN, MARGIN + HEADER_H, PAGE_W - MARGIN + GAP,
                                    PAGE_H - MARGIN - RULER_H + GAP))
            page = len(pages) - 1
            spot = packers[page].place(*cell)
            if spot is None:
                raise SystemExit(f"a {size:g} mm marker does not fit on the page")
        x, y = spot
        ops = pages[page]
        ops.append(("cut", x, y, tile, tile))
        ops.append(("fill", _marker_rects(marker_id, x + quiet, y + quiet, size)))
        ops.append(("text", x, y + tile + 3.5, 7.0, f"id {marker_id}   {size:g} mm"))

    n = len(pages) + 1
    for i, page in enumerate(pages, start=1):
        head: list = []
        _header(head, f"SO-101 placeholder markers  (ArUco 4x4_50)   page {i}/{n}",
                 "Size = side of the black square. Cut on the dashed line to keep the "
                 "white margin. Mount flat.")
        _ruler(head, PAGE_H - MARGIN - 4.0)
        page[:0] = head
    return pages


def layout_charuco_page(page_no: int) -> list:
    ops: list = []
    _header(ops, f"Camera calibration board  (ChArUco 5x5_100, 5x7 squares)   "
                 f"page {page_no}/{page_no}",
            f"Squares must measure {CHARUCO_SQUARE_MM:g} mm, markers "
            f"{CHARUCO_MARKER_MM:g} mm. Glue to a rigid flat card; a curled board "
            "ruins the calibration.")
    cols, rows = CHARUCO_SQUARES
    w, h = cols * CHARUCO_SQUARE_MM, rows * CHARUCO_SQUARE_MM
    x = (PAGE_W - w) / 2.0
    y = MARGIN + HEADER_H + 4.0
    ops.append(("fill", _charuco_rects(x, y)))
    _ruler(ops, PAGE_H - MARGIN - 4.0)
    return ops


def all_pages() -> list[list]:
    pages = layout_marker_pages()
    pages.append(layout_charuco_page(len(pages) + 1))
    return pages


# ---------------------------------------------------------------------------
# Output: a minimal PDF, and a raster preview of the same ops
# ---------------------------------------------------------------------------

PT = 72.0 / 25.4    # points per mm


def _pdf_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _content_stream(ops: list) -> bytes:
    out = []
    for op in ops:
        kind = op[0]
        if kind == "fill":
            # One path, one fill. Filling each rectangle separately leaves
            # hairline seams between neighbours in anti-aliased viewers.
            out.append("0 g")
            for x, y, w, h in op[1]:
                out.append(f"{x * PT:.3f} {(PAGE_H - y - h) * PT:.3f} "
                           f"{w * PT:.3f} {h * PT:.3f} re")
            out.append("f")
        elif kind == "cut":
            _, x, y, w, h = op
            out.append(f"0.6 G 0.4 w [{1.5 * PT:.2f} {1.5 * PT:.2f}] 0 d")
            out.append(f"{x * PT:.3f} {(PAGE_H - y - h) * PT:.3f} "
                       f"{w * PT:.3f} {h * PT:.3f} re S [] 0 d")
        elif kind == "line":
            _, x1, y1, x2, y2, width = op
            out.append(f"0 G {width * PT:.3f} w {x1 * PT:.3f} {(PAGE_H - y1) * PT:.3f} m "
                       f"{x2 * PT:.3f} {(PAGE_H - y2) * PT:.3f} l S")
        elif kind == "text":
            _, x, y, size, s = op
            out.append(f"0 g BT /F1 {size:g} Tf {x * PT:.3f} {(PAGE_H - y) * PT:.3f} Td "
                       f"({_pdf_escape(s)}) Tj ET")
    return "\n".join(out).encode("latin-1")


def write_pdf(pages: list[list], path: Path) -> None:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)                      # 1-based object number

    catalog = add(b"")                           # placeholders, filled in below
    pages_obj = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
               b"/Encoding /WinAnsiEncoding >>")
    kids = []
    for ops in pages:
        data = zlib.compress(_content_stream(ops))
        content = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data)
                      + data + b"\nendstream")
        kids.append(add(
            b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.3f %.3f] "
            b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
            % (pages_obj, PAGE_W * PT, PAGE_H * PT, font, content)))
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_obj
    objects[pages_obj - 1] = (b"<< /Type /Pages /Kids [%s] /Count %d >>"
                              % (b" ".join(b"%d 0 R" % k for k in kids), len(kids)))

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(buf)
    buf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        buf += b"%010d 00000 n \n" % off
    buf += (b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objects) + 1, catalog, xref))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def render(ops: list, px_per_mm: float) -> np.ndarray:
    """Rasterise a page's ops -- a preview of the PDF, and the input to --check."""
    img = np.full((int(round(PAGE_H * px_per_mm)), int(round(PAGE_W * px_per_mm))),
                  255, np.uint8)

    def p(v: float) -> int:
        return int(round(v * px_per_mm))

    for op in ops:
        kind = op[0]
        if kind == "fill":
            for x, y, w, h in op[1]:
                img[p(y):p(y + h), p(x):p(x + w)] = 0
        elif kind == "cut":
            _, x, y, w, h = op
            cv2.rectangle(img, (p(x), p(y)), (p(x + w), p(y + h)), 170, 1)
        elif kind == "line":
            _, x1, y1, x2, y2, _w = op
            cv2.line(img, (p(x1), p(y1)), (p(x2), p(y2)), 0, 1)
        elif kind == "text":
            _, x, y, size, s = op
            cv2.putText(img, s, (p(x), p(y)), cv2.FONT_HERSHEY_SIMPLEX,
                        size * 0.0125 * px_per_mm / 4.0, 0, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Self-check: detect everything on each rendered page
# ---------------------------------------------------------------------------

def check_page(img: np.ndarray, px_per_mm: float) -> tuple[dict[int, float], int]:
    """Returns ({marker id: measured side mm}, ChArUco corners found)."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    found: dict[int, float] = {}
    corners, ids, _ = cv2.aruco.ArucoDetector(aruco_dictionary(), params).detectMarkers(img)
    for c, i in zip(corners, [] if ids is None else ids.ravel()):
        sides = np.linalg.norm(np.roll(c[0], -1, axis=0) - c[0], axis=1)
        found[int(i)] = float(sides.mean() / px_per_mm)

    ch_corners, _, _, _ = cv2.aruco.CharucoDetector(charuco_board()).detectBoard(img)
    return found, 0 if ch_corners is None else len(ch_corners)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(OUT_FILE))
    parser.add_argument("--preview", action="store_true",
                        help=f"also write PNG previews to {PREVIEW_DIR}")
    parser.add_argument("--check", action="store_true",
                        help="render each page and confirm every marker is detected "
                             "at its listed size")
    args = parser.parse_args()

    pages = all_pages()
    write_pdf(pages, Path(args.out))
    print(f"wrote {args.out}: {len(pages)} pages, {len(MARKER_SIZES_MM)} markers")
    for size in sorted(set(MARKER_SIZES_MM.values()), reverse=True):
        ids = [i for i, s in MARKER_SIZES_MM.items() if s == size]
        print(f"  {size:4g} mm   ids {ids[0]}-{ids[-1]}" if len(ids) > 1
              else f"  {size:4g} mm   id  {ids[0]}")

    if args.preview:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        for n, ops in enumerate(pages, start=1):
            cv2.imwrite(str(PREVIEW_DIR / f"page{n}.png"), render(ops, 4.0))
        print(f"previews in {PREVIEW_DIR}")

    if args.check:
        px = 10.0
        seen: dict[int, float] = {}
        corners_total = 0
        for ops in pages:
            found, corners = check_page(render(ops, px), px)
            seen.update(found)
            corners_total += corners
        missing = sorted(set(MARKER_SIZES_MM) - set(seen))
        extra = sorted(set(seen) - set(MARKER_SIZES_MM))
        worst = max(abs(seen[i] - MARKER_SIZES_MM[i]) for i in seen) if seen else float("nan")
        expected_corners = (CHARUCO_SQUARES[0] - 1) * (CHARUCO_SQUARES[1] - 1)
        print(f"check: {len(seen)}/{len(MARKER_SIZES_MM)} markers detected, "
              f"worst size error {worst:.2f} mm; "
              f"ChArUco corners {corners_total}/{expected_corners}")
        if missing or extra or corners_total != expected_corners or worst > 0.3:
            print(f"  FAILED  missing={missing} extra={extra}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
