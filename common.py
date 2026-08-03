"""Shared constants and helpers for build_master.py / detect_and_split.py.

See DESIGN.md for why these choices were made.
"""
import re
import subprocess

import cv2
import numpy as np

# --- Video format every input clip (and every marker segment) shares ---
WIDTH = 1920
HEIGHT = 1080
FPS = 30
REQUIRED_CODEC = "h264"
REQUIRED_PIX_FMT = "yuv420p"

# --- Sync marker ---
ARUCO_DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_1000)
MARKER_ID_SPACE = 1000          # DICT_5X5_1000 -> IDs 0..999
SYNC_DURATION_FRAMES = 9        # 300ms at 30fps (spec asked for 200-300ms)
MARKER_SIDE_PX = 780            # ~72% of the 1080 frame height
MARKER_BACKGROUND = 255         # solid white quiet zone around the marker


def marker_id_for_index(index):
    """index is the 0-based sync marker number (0 = leading marker before
    clip 1, k = marker after clip k). Wraps modulo the dictionary size;
    detection treats this as a cross-check, not ground truth (see
    DESIGN.md)."""
    return index % MARKER_ID_SPACE


def render_marker_frame(marker_index):
    """A full 1920x1080 frame: white background, a large ArUco marker
    (encoding marker_id_for_index(marker_index)) centered in it."""
    marker_id = marker_id_for_index(marker_index)
    marker_img = ARUCO_DICTIONARY.generateImageMarker(marker_id, MARKER_SIDE_PX)

    frame = np.full((HEIGHT, WIDTH), MARKER_BACKGROUND, dtype=np.uint8)
    y0 = (HEIGHT - MARKER_SIDE_PX) // 2
    x0 = (WIDTH - MARKER_SIDE_PX) // 2
    frame[y0:y0 + MARKER_SIDE_PX, x0:x0 + MARKER_SIDE_PX] = marker_img
    return frame


def make_detector(adaptive=True):
    params = cv2.aruco.DetectorParameters()
    if adaptive:
        # defaults are already adaptive-threshold based; widen the
        # perimeter tolerance slightly since perspective/distance can
        # shrink the marker's apparent size
        params.minMarkerPerimeterRate = 0.02
    return cv2.aruco.ArucoDetector(ARUCO_DICTIONARY, params)


def ffprobe_json(path):
    out = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-print_format", "json",
            "-show_streams", "-show_format",
            str(path),
        ],
        check=True, capture_output=True, text=True,
    )
    import json
    return json.loads(out.stdout)


_NATSORT_RE = re.compile(r"(\d+)")


def natural_sort_key(value):
    parts = _NATSORT_RE.split(str(value))
    return [int(p) if p.isdigit() else p.lower() for p in parts]
