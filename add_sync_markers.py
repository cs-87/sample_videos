#!/usr/bin/env python3
"""Prepend a sync marker (default 4s, with an on-screen 4,3,2,1 countdown
in the top-right corner) and append a short sync marker (no countdown) to
a video -- for a human to manually line up an original video against its
camera-captured recording, as opposed to the automatic ArUco-sequence
detection `build_master.py`/`detect_and_split.py` do for the full clip
library.

The marker itself is the same ArUco fiducial (`cv2.aruco`, dictionary
DICT_5X5_1000) used throughout this project (see DESIGN.md for why it's
robust to camera capture) -- reused here via `common.py`, just rendered at
whatever resolution/frame rate the input video actually has, rather than
this project's fixed 1920x1080/30fps clip library.

Usage:
    python3 add_sync_markers.py --input video.mp4 --output video_synced.mp4
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from common import ARUCO_DICTIONARY, ffprobe_json

DEFAULT_MARKER_ID = 0
DEFAULT_LEADING_SECONDS = 4.0
DEFAULT_TRAILING_SECONDS = 1.0
MARKER_BACKGROUND = 255
#: Fraction of the frame's shorter side the marker occupies -- matches
#: common.py's ~72%-of-frame-height convention for the main clip library.
MARKER_SIZE_FRACTION = 0.72
#: A video must already be this to be losslessly stream-copied around the
#: freshly-encoded marker segments -- same compatibility check
#: build_master.py uses before committing to a copy-based concat.
STREAM_COPY_SAFE_CODEC = "h264"
STREAM_COPY_SAFE_PIX_FMT = "yuv420p"


def probe_video(path: str) -> dict:
    info = ffprobe_json(path)
    video_streams = [s for s in info["streams"] if s["codec_type"] == "video"]
    if not video_streams:
        sys.exit(f"{path}: no video stream found")
    v = video_streams[0]

    num, den = (v.get("r_frame_rate") or "30/1").split("/")
    fps = float(num) / float(den) if float(den) else 30.0

    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return {
        "width": int(v["width"]),
        "height": int(v["height"]),
        "fps": fps,
        "codec": v.get("codec_name"),
        "pix_fmt": v.get("pix_fmt"),
        "has_audio": has_audio,
    }


def render_marker_frame(width: int, height: int, marker_id: int, countdown_digit: Optional[int]) -> np.ndarray:
    """One BGR frame: white background, the ArUco marker centered, and
    (if ``countdown_digit`` is given) a large digit in the top-right
    corner on a light backing box so it stays legible over the marker's
    quiet zone.
    """
    marker_side = max(16, int(round(min(width, height) * MARKER_SIZE_FRACTION)))
    marker_img = ARUCO_DICTIONARY.generateImageMarker(marker_id, marker_side)

    gray = np.full((height, width), MARKER_BACKGROUND, dtype=np.uint8)
    y0, x0 = (height - marker_side) // 2, (width - marker_side) // 2
    gray[y0:y0 + marker_side, x0:x0 + marker_side] = marker_img
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if countdown_digit is not None:
        text = str(countdown_digit)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = height / 220.0
        thickness = max(2, int(round(height / 180.0)))
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        margin = int(round(height * 0.03))
        text_x = width - text_w - margin
        text_y = margin + text_h

        cv2.rectangle(
            frame,
            (text_x - margin // 2, text_y - text_h - margin // 2),
            (text_x + text_w + margin // 2, text_y + baseline + margin // 2),
            (255, 255, 255), -1,
        )
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA)

    return frame


def render_marker_segment(
    output_path: Path, width: int, height: int, fps: float, marker_id: int,
    duration_seconds: float, countdown: bool, tmpdir: Path,
) -> None:
    """Renders ``duration_seconds`` of the marker (matching the target
    video's resolution/fps) to ``output_path``, as silent, video-only
    h264/yuv420p. Audio is dropped everywhere in this script -- see
    ``main``/``concat_stream_copy`` -- rather than attempting to generate
    matching silence, which is fragile against inputs with unusual channel
    layouts (e.g. 5.1/6-channel audio; a mismatched channel count between
    a marker segment's silence and the real content mid-stream is exactly
    what broke playback before this was simplified).

    If ``countdown`` is set, overlays a per-second countdown from
    ``ceil(duration_seconds)`` down to 1 (e.g. duration 4 -> 4,3,2,1).
    """
    n_frames = max(1, int(round(duration_seconds * fps)))
    total_seconds = int(np.ceil(duration_seconds))
    frame_dir = tmpdir / f"frames_{output_path.stem}"
    frame_dir.mkdir()
    try:
        for i in range(n_frames):
            digit = None
            if countdown:
                second_index = int(i // fps)
                digit = max(1, total_seconds - second_index)
            frame = render_marker_frame(width, height, marker_id, digit)
            cv2.imwrite(str(frame_dir / f"frame_{i:06d}.png"), frame)

        cmd = [
            "ffmpeg", "-y", "-framerate", str(fps), "-i", str(frame_dir / "frame_%06d.png"),
            "-frames:v", str(n_frames), "-r", str(fps),
            "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)


def stream_copy_safe(info: dict) -> bool:
    return info["codec"] == STREAM_COPY_SAFE_CODEC and info["pix_fmt"] == STREAM_COPY_SAFE_PIX_FMT


def concat_stream_copy(segments: list, output_path: Path, tmpdir: Path) -> None:
    """Video-only concat, via the concat demuxer, with ``-c copy`` --
    lossless for the original content. ``-an`` drops the main input's
    audio (if any) rather than trying to carry it through: see
    ``render_marker_segment`` for why this script ignores audio
    everywhere.
    """
    list_path = tmpdir / "concat_list.txt"
    with open(list_path, "w") as f:
        for seg in segments:
            escaped = str(seg).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_path), "-c", "copy", "-an", str(output_path)],
        check=True, capture_output=True,
    )


def concat_reencode(segments: list, output_path: Path) -> None:
    """Fallback for inputs that aren't already h264/yuv420p: decodes and
    re-encodes all segments together via the concat *filter* (unlike the
    concat *demuxer*, this doesn't require uniform input codecs). Video
    only -- see ``render_marker_segment``.
    """
    cmd = ["ffmpeg", "-y"]
    for seg in segments:
        cmd += ["-i", str(seg)]
    n = len(segments)
    filter_str = "".join(f"[{i}:v:0]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    cmd += ["-filter_complex", filter_str, "-map", "[v]", "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p"]
    cmd += [str(output_path)]
    subprocess.run(cmd, check=True, capture_output=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="input video")
    ap.add_argument("--output", required=True, help="output video (input + leading/trailing markers)")
    ap.add_argument("--leading-seconds", type=float, default=DEFAULT_LEADING_SECONDS,
                     help=f"duration of the leading marker+countdown (default: {DEFAULT_LEADING_SECONDS})")
    ap.add_argument("--trailing-seconds", type=float, default=DEFAULT_TRAILING_SECONDS,
                     help=f"duration of the trailing marker, no countdown (default: {DEFAULT_TRAILING_SECONDS})")
    ap.add_argument("--marker-id", type=int, default=DEFAULT_MARKER_ID, help="ArUco marker ID to use")
    args = ap.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not input_path.exists():
        sys.exit(f"input not found: {input_path}")

    print(f"Probing {input_path} ...", file=sys.stderr)
    info = probe_video(str(input_path))
    print(
        f"  {info['width']}x{info['height']} @ {info['fps']:.3f}fps, "
        f"codec={info['codec']}/{info['pix_fmt']}"
        + (" (input audio will be dropped)" if info["has_audio"] else ""),
        file=sys.stderr,
    )

    with tempfile.TemporaryDirectory(prefix="sync_markers_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        leading_path = tmpdir / "leading.mp4"
        trailing_path = tmpdir / "trailing.mp4"

        print(f"Rendering {args.leading_seconds:.1f}s leading marker (countdown) ...", file=sys.stderr)
        render_marker_segment(
            leading_path, info["width"], info["height"], info["fps"], args.marker_id,
            args.leading_seconds, countdown=True, tmpdir=tmpdir,
        )
        print(f"Rendering {args.trailing_seconds:.1f}s trailing marker (no countdown) ...", file=sys.stderr)
        render_marker_segment(
            trailing_path, info["width"], info["height"], info["fps"], args.marker_id,
            args.trailing_seconds, countdown=False, tmpdir=tmpdir,
        )

        segments = [leading_path, input_path, trailing_path]
        if stream_copy_safe(info):
            print("Input is h264/yuv420p -- concatenating via stream copy (no re-encode of your video) ...",
                  file=sys.stderr)
            concat_stream_copy(segments, output_path, tmpdir)
        else:
            print(
                f"Input codec/pix_fmt ({info['codec']}/{info['pix_fmt']}) isn't stream-copy-safe "
                f"(need {STREAM_COPY_SAFE_CODEC}/{STREAM_COPY_SAFE_PIX_FMT}) -- re-encoding everything "
                f"together instead.", file=sys.stderr,
            )
            concat_reencode(segments, output_path)

    print(f"\nDone: {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
