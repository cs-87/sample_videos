"""Loads every property_analysis ``analyze.py`` result JSON from a folder.

``analyze.py`` writes two files per video pair: the main result and a
companion frame-mapping file (see property_analysis's ANALYSIS_DESIGN.md).
Only the main result belongs to this project's input; the companion file
is filtered out by *content* (presence of a top-level ``"categories"``
key), not by filename pattern, so this doesn't depend on
``analyze.py``'s current naming convention (``*.frame_mapping.json``)
continuing to hold in the future.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def load_video_results(input_dir: str) -> Dict[str, dict]:
    """Returns ``{video_id: parsed_json}``, one entry per result file found
    directly under ``input_dir`` (non-recursive). ``video_id`` is the
    filename stem, used throughout this project as the video's identity in
    reports and plots.
    """
    directory = Path(input_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"not a directory: {input_dir}")

    results: Dict[str, dict] = {}
    skipped = []
    for path in sorted(directory.glob("*.json")):
        try:
            with open(path) as f:
                doc = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            skipped.append((path, str(exc)))
            continue

        if not isinstance(doc, dict) or "categories" not in doc:
            skipped.append((path, "no top-level 'categories' key -- not an analyze.py result"))
            continue

        video_id = path.stem
        results[video_id] = doc

    if not results:
        raise ValueError(
            f"no analyze.py result JSON files found in {input_dir} "
            f"(skipped {len(skipped)} non-matching file(s))"
        )

    return results
