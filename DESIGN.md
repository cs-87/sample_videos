# Camera-Capture Watermark Benchmark — Design

## 1. What this system does

`build_master.py` takes every clip under `videos/`, sorts them naturally,
and concatenates them into one `master.mp4` with a short **sync marker**
spliced in before the first clip, between every pair of clips, and after
the last clip:

```
SYNC(0)  Clip1  SYNC(1)  Clip2  SYNC(2)  ...  ClipN  SYNC(N)
```

`master.mp4` gets displayed on a screen and filmed with an iPhone. The
resulting `camera_recording.mp4` is a re-encoded, blurred, exposure- and
white-balance-shifted, perspective-skewed copy of the original. Given
just that recording plus the `metadata.json` written alongside
`master.mp4`, `detect_and_split.py` finds every sync marker, works out
where each original clip's boundaries landed in the recording, and
writes out `<original_filename>_captured.mp4` files mirroring the
directory layout of `videos/`.

## 2. Choosing the marker

Candidates and why they lose to the final pick:

| Candidate | Problem |
|---|---|
| Alternating black/white frames | No identity — can't tell "this is sync marker #7" from "this is one of the `solid_frames/black.mp4` / `white.mp4` clips already in the library." Purely global-brightness based, so a camera's auto-exposure hunting during the transition can wash out the black/white distinction. Zero error correction. |
| Checkerboard | Better spatial structure than flat frames, but still carries no ID, and there's no standard, battle-tested detector for "find this exact checkerboard under perspective + blur + partial occlusion" the way there is for fiducial markers. Fine checkerboards (the ones actually useful as *test* patterns elsewhere in this library) blur into gray under exactly the conditions this marker has to survive. |
| QR code | Designed for dense data at close range in a static photo. Its modules are small relative to the marker's on-screen size, so it needs much more resolution and much less blur/motion than we can guarantee from a phone filming a screen for 300ms. |
| AprilTag | Comparable robustness to ArUco (arguably a bit better false-positive rejection), but needs a separate, non-OpenCV dependency (`pupil-apriltags`). We don't need AprilTag's extra pose-estimation precision — we only need a small integer ID and "is it present," so the dependency isn't justified. |
| Custom pattern | Would mean re-deriving, by hand, exactly what ArUco already does: perspective rectification via homography, adaptive local thresholding, and Hamming-style error-corrected bit decoding. |

**Chosen marker: an ArUco fiducial (`cv2.aruco`, dictionary `DICT_5X5_1000`),
ID = clip index, rendered large on a white background, held for 9
frames (300ms at 30fps).**

`cv2.aruco` ships inside the `opencv-python` build already used
throughout this whole project — no new dependency.

### Why it survives every listed threat

- **H.264 compression / lossy re-encode**: each bit-cell of the marker is
  a large, flat black or white block, not fine detail. Lossy codecs
  preferentially destroy high spatial frequencies; a marker made of a
  few dozen large flat blocks on a 750px-square marker is exactly the
  kind of content H.264 preserves *best*, unlike a fine checkerboard or
  dense QR modules.
- **Slight blur**: the decoder samples the *center* of each bit-cell,
  not its edges, when reading bits, so blur that only softens
  cell-to-cell edges (and doesn't blur past the cell's center region)
  doesn't flip any bits. On top of that, the marker is shown for 9
  consecutive identical frames — only one clean frame in that window
  needs to decode.
- **Exposure changes**: ArUco binarizes with *adaptive* local
  thresholding, not a fixed global brightness cutoff, so it self-tunes
  to whatever exposure the camera picked.
- **White balance changes**: the marker is pure black/white (no color
  channels carry information), so a color-temperature shift can't
  perturb the decoded bits.
- **Autofocus**: same 9-frame redundancy argument as blur — autofocus
  hunting is transient, and a large (~70% of frame height) marker
  degrades gracefully under moderate defocus.
- **Perspective distortion**: this is the entire reason fiducial markers
  exist. Detection finds the quadrilateral outline via contour analysis,
  computes a homography back to a canonical square, and samples the bit
  grid in that *rectified* space — a skewed/rotated/keystoned view is
  corrected before a single bit is read. Checkerboards and raw QR
  finder-pattern detection are far more fragile to this than ArUco's
  explicit homography step.

### Encoding the clip index directly into the marker

Marker `k`'s ID is `k mod 1000` (`DICT_5X5_1000` only has 1000 unique
IDs, which comfortably covers "hundreds" but not literally unbounded
"thousands"). The ID is used as a **cross-check, not the primary source
of truth** — the primary source of truth is *temporal order*: the Nth
marker encountered while scanning the recording front-to-back is sync
boundary N, full stop, regardless of what its ID says. The ID lets the
detector notice and log a problem (an unexpected ID jump means a marker
was probably missed or misread) without depending on the ID being
globally unique.

## 3. Building `master.mp4` without re-encoding the library

Every clip in `videos/` and every marker segment we generate are 1920x1080
/ 30fps H.264 / yuv420p, no audio track — the *same* codec parameters —
so concatenation can use ffmpeg's `concat` **demuxer** with `-c copy`:
pure stream copy/remux, no decode+encode pass, no quality loss, and no
meaningful per-clip RAM usage (ffmpeg streams the copy). `build_master.py`
verifies every input's resolution, frame rate, codec, pixel format, and
absence of an audio track with `ffprobe` before committing to the copy
path. A clip that doesn't match is **skipped, not fatal**: it's excluded
from `master.mp4` and named in a warning on stderr, so a handful of
incompatible clips (e.g. a different frame rate) don't block the whole
build — but nothing mismatched is silently stream-copied into a broken
`master.mp4`.

The only videos actually *encoded* from scratch are the small marker
segments (9 frames each) — generated in parallel across a thread pool
since each is an independent, short-lived `ffmpeg` subprocess.

## 4. Detection algorithm

1. Stream `camera_recording.mp4` frame-by-frame with `cv2.VideoCapture`
   (never loads the whole file into memory).
2. Convert to grayscale, downscale (default: to 960px wide — the marker
   is large enough in frame that this is still trivially detectable, and
   it's roughly a 4x speedup over full 1080p), run
   `cv2.aruco.ArucoDetector.detectMarkers`.
3. Collect every `(frame_index, timestamp, id)` hit.
4. Group hits into **marker events**: consecutive hits (allowing gaps of
   a few frames, to tolerate a stray missed frame mid-marker) collapse
   into one event. An event's ID is the majority vote across its hits
   (robust to the rare single-frame misread); its time is the midpoint
   of its frame range (more stable than either edge, which can catch
   the transition in/out of the marker).
5. Sort events by time. Each consecutive pair of events
   `(event[k], event[k+1])` brackets exactly one captured clip: it starts
   at the end of `event[k]` and ends at the start of `event[k+1]`. The
   expected original clip index is `event[k].id + 1`, cross-checked
   against `event[k+1].id - 1` and logged if they disagree.
6. Cut that time range out of the recording with ffmpeg. This step
   **re-encodes** (default `-crf 15`, fast preset) rather than stream
   copies: the input is already a lossy phone recording with a codec/GOP
   structure we don't control, so `-c copy` would snap cuts to the
   nearest keyframe instead of the exact detected boundary. A `--copy`
   flag is available for anyone who wants fast, keyframe-snapped cuts
   instead.
7. Name and place the output using `metadata.json`: clip index `i+1` maps
   to `metadata[i].filename` and `metadata[i].video_type`, and the file
   is written to `<output_dir>/<video_type>/<filename_stem>_captured.mp4`
   — the same subfolder layout as `videos/`.

## 5. Expected failure modes

- **A marker is fully missed** (e.g. covered by a hand, a focus-hunting
  frame right when it appears, or so close to the edge of frame it's
  clipped). Symptom: the ID sequence skips a number (e.g. `...,5,7,...`
  instead of `...,5,6,7,...`). `detect_and_split.py` detects this gap
  and currently **merges the two clips it should have separated into one
  over-long segment**, logging a clear warning that names the missing
  index — it does not silently mis-split. A proportional-recovery
  fallback (splitting the merged segment by the two original clips'
  known durations from `metadata.json`) would be possible but isn't
  implemented — the merge-and-warn behavior above is all that exists.
- **A false-positive marker detection in ordinary clip content is not
  just a theoretical risk here — it's confirmed to happen with this
  exact library.** High-contrast, grid-like patterns (checkerboards,
  step edges) are exactly the content most likely to alias into a
  false ArUco match once camera blur and the detector's own
  960px-wide downscale are applied, and end-to-end testing against a
  synthetically camera-degraded recording reproduced it: a checkerboard
  clip triggered a **continuous ~130-frame false detection** immediately
  after its real preceding marker — not the brief "single-frame fluke"
  originally assumed here — which also swallowed the next real marker
  into the same contiguous run. `group_into_events()` now discards any
  event spanning much more than `SYNC_DURATION_FRAMES` (a real marker is
  never that long) before it reaches the ID-pairing step, so this
  degrades into the ordinary "marker(s) missed, clips merged" case above
  instead of pairing against a bogus, wildly out-of-range ID. Any clip
  library containing dense fiducial-adjacent test patterns should expect
  this failure mode, not treat it as a rare edge case.
- **Recording doesn't start exactly at `SYNC(0)`** (operator started
  filming a beat late, or trimmed the file). The first detected event
  simply isn't ID 0 — this is fine, since pairing is based on temporal
  order and the ID cross-check, not on assuming event 0 exists.
- **Severe motion blur or extreme grazing-angle perspective** during the
  entire 300ms window (e.g. camera panning fast while the marker is
  showing). If literally none of the 9 frames decode, this degenerates
  into the "missed marker" case above.
- **Variable frame rate / dropped frames in the phone's own encoder**.
  Doesn't matter — detection works purely off decoded frame content and
  `cv2.VideoCapture`'s reported timestamps, not an assumed 30fps grid.

## 6. Possible improvements

- Increase `DICT_5X5_1000` to a larger custom dictionary (ArUco supports
  generating custom dictionaries of arbitrary size) if the library grows
  past ~1000 clips and true global uniqueness (not just sequential
  cross-checking) becomes valuable.
- Encode a checksum of the *total clip count* into a distinguished
  "start" and "end" marker variant (e.g. a second, smaller ArUco tag in
  the corner) so a truncated recording is detectable even without
  metadata.
- **Done**: a *maximum*-duration filter on events (see Section 5) — real
  markers confirmed to be masked by content don't come back as brief
  single-frame flukes, they come back as long sustained runs, so this is
  the direction that mattered in practice.
- A *minimum*-duration filter (require an event to span at least a few
  frames) would still help catch the opposite, rarer case: a single
  isolated stray frame decoding as a marker. Not yet implemented.
- Use the ArUco corner positions (already computed by the detector) to
  estimate the recording's effective frame rate / clock drift relative
  to the original 30fps master, and use that to refine cut points
  sub-frame-accurately instead of relying solely on `cv2.VideoCapture`
  timestamps.
