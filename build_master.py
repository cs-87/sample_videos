#!/usr/bin/env python3
"""Concatenate every clip under a directory into master.mp4, with an
ArUco sync marker spliced in before the first clip, between every pair
of clips, and after the last one. Writes metadata.json alongside it.

See DESIGN.md for the full design rationale.

Usage:
    python3 build_master.py --input-dir /path/to/videos --output-dir ./build_out
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from common import (
    FPS, HEIGHT, WIDTH, SYNC_DURATION_FRAMES,
    REQUIRED_CODEC, REQUIRED_PIX_FMT,
    render_marker_frame, ffprobe_json, natural_sort_key,
)


def find_clips(input_dir):
    paths = sorted(
        (p for p in input_dir.rglob("*.mp4")),
        key=lambda p: natural_sort_key(p.relative_to(input_dir).as_posix()),
    )
    return paths


def probe_clip(path):
    info = ffprobe_json(path)
    vstreams = [s for s in info["streams"] if s["codec_type"] == "video"]
    if not vstreams:
        return {"path": path, "ok": False, "reason": "no video stream"}

    v = vstreams[0]
    width, height = v.get("width"), v.get("height")
    num, den = (v.get("r_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    duration = float(info["format"]["duration"])
    codec = v.get("codec_name")
    pix_fmt = v.get("pix_fmt")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])

    ok = (
        width == WIDTH and height == HEIGHT and abs(fps - FPS) < 0.01
        and codec == REQUIRED_CODEC and pix_fmt == REQUIRED_PIX_FMT
        and not has_audio
    )
    reason = None if ok else (
        f"{width}x{height}@{fps:.3f}fps codec={codec} pix_fmt={pix_fmt} "
        f"audio={has_audio} (expected {WIDTH}x{HEIGHT}@{FPS}fps codec={REQUIRED_CODEC} "
        f"pix_fmt={REQUIRED_PIX_FMT} audio=False)"
    )
    return {"path": path, "ok": ok, "reason": reason, "duration": duration}


def probe_all(paths, workers):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(probe_clip, paths))


def render_and_encode_marker(args):
    marker_index, out_path = args
    frame = render_marker_frame(marker_index)

    fd, png_path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    cv2.imwrite(png_path, frame)

    try:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-loop", "1",
                "-i", png_path,
                "-frames:v", str(SYNC_DURATION_FRAMES),
                "-r", str(FPS),
                "-c:v", "libx264",
                "-crf", "0",
                "-pix_fmt", "yuv420p",
                str(out_path),
            ],
            check=True, capture_output=True,
        )
    finally:
        os.remove(png_path)

    return out_path


def build_markers(n_markers, marker_dir, workers):
    jobs = [(i, marker_dir / f"sync_{i:06d}.mp4") for i in range(n_markers)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        paths = list(ex.map(render_and_encode_marker, jobs))
    return paths


def write_concat_file(segments, list_path):
    with open(list_path, "w") as f:
        for seg in segments:
            escaped = str(seg).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")


def concat_segments(list_path, output_path):
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(list_path),
            "-c", "copy",
            str(output_path),
        ],
        check=True, capture_output=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", default="~/Documents/sample_video/synthetic_videos/videos")
    ap.add_argument("--output-dir", default="./build_out")
    ap.add_argument("--workers", type=int, default=min(32, (os.cpu_count() or 4) * 4))
    ap.add_argument("--limit", type=int, default=None, help="only use the first N clips (debugging)")
    ap.add_argument("--keep-markers", action="store_true")
    args = ap.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scanning {input_dir} ...")
    clip_paths = find_clips(input_dir)
    if args.limit:
        clip_paths = clip_paths[:args.limit]
    if not clip_paths:
        sys.exit(f"No .mp4 files found under {input_dir}")
    print(f"Found {len(clip_paths)} clips. Probing with ffprobe ({args.workers} workers)...")

    probed = probe_all(clip_paths, args.workers)
    good = [p for p in probed if p["ok"]]
    bad = [p for p in probed if not p["ok"]]

    if bad:
        print(f"\nSkipping {len(bad)} clip(s) with mismatched format "
              f"(must be {WIDTH}x{HEIGHT}@{FPS}fps, {REQUIRED_CODEC}/{REQUIRED_PIX_FMT}, "
              f"no audio, to be stream-copy safe):", file=sys.stderr)
        for b in bad:
            print(f"  {b['path']}: {b['reason']}", file=sys.stderr)
        print()

    clips = good
    if not clips:
        sys.exit("No clips matched the required format; nothing to build.")

    n_markers = len(clips) + 1
    marker_dir = Path(tempfile.mkdtemp(prefix="sync_markers_"))
    print(f"Rendering {n_markers} sync markers into {marker_dir} ...")
    marker_paths = build_markers(n_markers, marker_dir, args.workers)

    segments = [marker_paths[0]]
    for clip, marker in zip(clips, marker_paths[1:]):
        segments.append(clip["path"])
        segments.append(marker)

    list_path = output_dir / "_concat_list.txt"
    write_concat_file(segments, list_path)

    master_path = output_dir / "master.mp4"
    print(f"Concatenating {len(segments)} segments (stream copy, no re-encode) -> {master_path}")
    concat_segments(list_path, master_path)
    list_path.unlink()

    metadata = []
    t = SYNC_DURATION_FRAMES / FPS   # time consumed by SYNC(0)
    for i, clip in enumerate(clips, start=1):
        duration = clip["duration"]
        start_time = t
        end_time = t + duration
        rel = clip["path"].relative_to(input_dir)
        video_type = rel.parts[0] if len(rel.parts) > 1 else rel.stem
        metadata.append({
            "index": i,
            "filename": clip["path"].name,
            "video_type": video_type,
            "start_time": round(start_time, 6),
            "end_time": round(end_time, 6),
        })
        t = end_time + SYNC_DURATION_FRAMES / FPS   # time consumed by SYNC(i)

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    if args.keep_markers:
        print(f"Marker files kept at {marker_dir}")
    else:
        shutil.rmtree(marker_dir, ignore_errors=True)

    total_duration = metadata[-1]["end_time"] + SYNC_DURATION_FRAMES / FPS
    print(f"\nDone: {master_path}")
    print(f"      {metadata_path}  ({len(metadata)} clips, {n_markers} markers, "
          f"~{total_duration:.1f}s total)")


if __name__ == "__main__":
    main()
