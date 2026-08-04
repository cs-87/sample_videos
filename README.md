# Camera-Capture Benchmark Pipeline — Commands

Four scripts, run in order, all from this directory (`automate_cam_cap/`).
See `DESIGN.md`, `property_analysis/ANALYSIS_DESIGN.md`, and
`robustness_ranking/RANK_DESIGN.md` for the design rationale behind each
stage.

## 1. Build the benchmark master video (`build_master.py`)

```bash
python3 build_master.py --input-dir /path/to/videos --output-dir ./build_out
```

Concatenates every clip under `--input-dir` with an ArUco sync marker
spliced between them, writing `master.mp4` + `metadata.json` to
`--output-dir`.

Optional flags: `--workers N`, `--limit N` (debug: only use the first N
clips), `--keep-markers`.

Then: display `master.mp4` on a screen and film it with a camera to
produce `camera_recording.mp4`.

## 2. Split the recording back into original clips (`detect_and_split.py`)

```bash
python3 detect_and_split.py \
  --recording camera_recording.mp4 \
  --metadata build_out/metadata.json \
  --output-dir ./captured
```

Detects every sync marker in the recording and cuts it back into
per-clip files under `--output-dir`, mirroring `--input-dir`'s layout.

Optional flags: `--downscale-width 960` (detection speed),
`--max-gap-frames 5`, `--copy` (fast, keyframe-snapped cuts instead of an
accurate re-encode).

## 3. Extract statistics for one original/captured pair (`analyze.py`)

```bash
python3 analyze.py \
  --original ./videos/checkerboard/checker_32px_0deg.mp4 \
  --captured ./captured/checkerboard/checker_32px_0deg_captured.mp4 \
  --output result.json
```

Run once per video pair. Produces `result.json` (statistics grouped by
category, original vs. captured vs. comparison) and a companion
`result.frame_mapping.json`.

Optional flags:
- `--frame-stride N` — analyze every Nth frame pair instead of every one
- `--max-frames N` — cap the total number of frames analyzed
- `--workers N` — parallelize extraction across processes (try your CPU
  count for a large speedup)
- `--alignment temporal|identity` — `temporal` (default) searches for sync
  drift between the two videos; `identity` assumes frame *i* ↔ frame *i*
  (faster, only correct if already aligned)
- `--alignment-window N` (default 2) — how many frames either side to
  search when `--alignment temporal`
- `--alignment-weights 'ssim=0.7,ncc=0.3'` (default `ssim=0.5,ncc=0.5`)
- `--frame-mapping-output path.json` — override the frame-mapping file's
  output path

## 4. Rank robustness across many videos (`rank.py`)

```bash
python3 robustness_ranking/rank.py \
  --input-dir /folder/of/analyze_outputs \
  --output-dir ./report
```

Point `--input-dir` at a folder containing multiple `analyze.py`
`result.json` files (one per video pair — the more diverse the content
types, the more meaningful the cross-video consistency scoring). Writes
`robustness_report.json` (overall ranking, ranking by category,
robustness atlas, watermark-domain recommendation) plus PNG plots to
`--output-dir`.

Optional flag: `--no-plots` — skip generating the PNG visualizations.
