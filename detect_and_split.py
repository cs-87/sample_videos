#!/usr/bin/env python3
"""Detect ArUco sync markers in a camera recording of master.mp4 and
split it back into the original clips.

See DESIGN.md for the full design rationale.

Usage:
    python3 detect_and_split.py --recording camera_recording.mp4 \\
        --metadata build_out/metadata.json --output-dir ./captured
"""
import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

import cv2

from common import MARKER_ID_SPACE, SYNC_DURATION_FRAMES, ffprobe_json, make_detector


def probe_recording(path):
    info = ffprobe_json(path)
    vstreams = [s for s in info["streams"] if s["codec_type"] == "video"]
    if not vstreams:
        sys.exit(f"{path}: no video stream found")
    v = vstreams[0]
    num, den = (v.get("r_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    duration = float(info["format"]["duration"])
    return fps, duration


def scan_for_markers(recording_path, fps, downscale_width, progress_every=500):
    """Stream the recording frame-by-frame (never loads it all into
    memory) and return a list of (frame_index, id) hits."""
    cap = cv2.VideoCapture(str(recording_path))
    if not cap.isOpened():
        sys.exit(f"Could not open {recording_path}")

    detector = make_detector()
    hits = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if downscale_width and frame.shape[1] > downscale_width:
            scale = downscale_width / frame.shape[1]
            frame = cv2.resize(frame, (downscale_width, int(frame.shape[0] * scale)))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _corners, ids, _rejected = detector.detectMarkers(gray)
        if ids is not None:
            for marker_id in ids.flatten():
                hits.append((frame_idx, int(marker_id)))

        frame_idx += 1
        if progress_every and frame_idx % progress_every == 0:
            print(f"  scanned {frame_idx} frames, {len(hits)} marker hits so far...", file=sys.stderr)

    cap.release()
    return hits, frame_idx


def group_into_events(hits, fps, max_gap_frames=5, max_event_frames=SYNC_DURATION_FRAMES * 3):
    """Collapse consecutive marker hits into events: one per contiguous
    (allowing small gaps) run, with a majority-vote id.

    A real marker is always exactly SYNC_DURATION_FRAMES frames long. An
    event spanning much more than that isn't a marker -- it's scattered
    false-positive hits inside ordinary clip content (high-contrast,
    grid-like patterns such as checkerboards are the usual culprit) that
    max_gap_frames happened to string together. Those are dropped rather
    than treated as a real marker with a bogus id, so a masked/misread
    marker degenerates into the normal, well-understood "one marker
    missing" case instead of a nonsensical multi-hundred-clip merge."""
    events = []
    dropped = 0
    current = []

    def flush():
        nonlocal dropped
        if not current:
            return
        frames = [f for f, _ in current]
        ids = [i for _, i in current]
        start_frame, end_frame = min(frames), max(frames)
        if end_frame - start_frame + 1 > max_event_frames:
            dropped += 1
            print(f"WARNING: discarding implausible marker event spanning frames "
                  f"{start_frame}-{end_frame} ({end_frame - start_frame + 1} frames, "
                  f"expected ~{SYNC_DURATION_FRAMES}) -- likely false-positive hits in "
                  f"clip content, not a real sync marker.", file=sys.stderr)
            return
        events.append({
            "id": collections.Counter(ids).most_common(1)[0][0],
            "start_frame": start_frame,
            "end_frame": end_frame,
            "start_time": start_frame / fps,
            "end_time": (end_frame + 1) / fps,
        })

    for frame_idx, marker_id in hits:
        if current and frame_idx - current[-1][0] > max_gap_frames:
            flush()
            current = []
        current.append((frame_idx, marker_id))
    flush()

    if dropped:
        print(f"Discarded {dropped} implausible event(s); see warnings above.", file=sys.stderr)

    return events


def extract_segment(recording_path, start_time, duration, output_path, use_copy):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-ss", f"{start_time:.6f}", "-i", str(recording_path), "-t", f"{duration:.6f}"]
    if use_copy:
        cmd += ["-c", "copy"]
    else:
        cmd += ["-c:v", "libx264", "-crf", "15", "-preset", "veryfast", "-c:a", "aac", "-pix_fmt", "yuv420p"]
    cmd += [str(output_path)]
    subprocess.run(cmd, check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recording", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--output-dir", default="./captured")
    ap.add_argument("--downscale-width", type=int, default=960)
    ap.add_argument("--max-gap-frames", type=int, default=5)
    ap.add_argument("--copy", action="store_true", help="stream-copy cuts (fast, keyframe-snapped) instead of re-encoding (accurate)")
    args = ap.parse_args()

    recording_path = Path(args.recording).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    with open(args.metadata) as f:
        metadata = json.load(f)
    metadata_by_index = {m["index"]: m for m in metadata}
    print(f"Loaded metadata for {len(metadata)} original clips.")

    fps, duration = probe_recording(recording_path)
    print(f"Recording: {recording_path} ({duration:.1f}s @ {fps:.3f}fps)")

    print("Scanning for sync markers ...")
    hits, n_frames = scan_for_markers(recording_path, fps, args.downscale_width)
    print(f"Scanned {n_frames} frames, {len(hits)} raw marker hits.")

    events = group_into_events(hits, fps, args.max_gap_frames)
    print(f"Grouped into {len(events)} marker events (expected {len(metadata) + 1}).")
    if len(events) < 2:
        sys.exit("Fewer than 2 marker events found -- can't bracket any clips.")

    output_dir.mkdir(parents=True, exist_ok=True)
    anomalies = []
    extracted = 0

    running_id = events[0]["id"]
    for k in range(len(events) - 1):
        seg_index = running_id + 1
        gap_start = events[k]
        gap_end = events[k + 1]
        expected_next_id = (running_id + 1) % MARKER_ID_SPACE

        seg_start = gap_start["end_time"]
        seg_duration = gap_end["start_time"] - seg_start

        if gap_end["id"] != expected_next_id:
            missing = (gap_end["id"] - expected_next_id) % MARKER_ID_SPACE
            last_index = seg_index + missing
            print(f"WARNING: expected marker id {expected_next_id} after clip {seg_index - 1}, "
                  f"found id {gap_end['id']} instead -- {missing} marker(s) likely missed. "
                  f"Segment [{seg_start:.3f}s, {seg_start + seg_duration:.3f}s] probably contains "
                  f"clips {seg_index}..{last_index} merged together.", file=sys.stderr)
            out_path = output_dir / "_anomalies" / f"clips_{seg_index}_to_{last_index}_captured.mp4"
            extract_segment(recording_path, seg_start, seg_duration, out_path, args.copy)
            anomalies.append({
                "clips": [seg_index, last_index],
                "start_time": seg_start,
                "end_time": seg_start + seg_duration,
                "output": str(out_path),
            })
            running_id = gap_end["id"]
            continue

        meta = metadata_by_index.get(seg_index)
        if meta is None:
            print(f"WARNING: no metadata entry for clip index {seg_index}; skipping.", file=sys.stderr)
            running_id = gap_end["id"]
            continue

        stem = Path(meta["filename"]).stem
        out_path = output_dir / meta["video_type"] / f"{stem}_captured.mp4"
        extract_segment(recording_path, seg_start, seg_duration, out_path, args.copy)
        extracted += 1
        running_id = gap_end["id"]

    print(f"\nDone: {extracted}/{len(metadata)} clips extracted into {output_dir}")
    if anomalies:
        anomalies_path = output_dir / "anomalies.json"
        with open(anomalies_path, "w") as f:
            json.dump(anomalies, f, indent=2)
        print(f"{len(anomalies)} anomalous (merged) segment(s) -- see {anomalies_path}")


if __name__ == "__main__":
    main()
