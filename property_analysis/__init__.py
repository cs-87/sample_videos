"""Camera-capture robustness analysis framework.

Given an original synthetic video and its camera-captured counterpart
(first aligned by the Temporal Frame Matcher preprocessing stage, in case
the capture is shifted by a few frames -- see ``alignment.py``), extracts
a large, extensible battery of image/video statistics per category and
compares them between the two videos. This is purely an analysis framework
-- see ../build_out/property_list.md and ../build_out/temp_align.md for the
full spec and ANALYSIS_DESIGN.md for the design rationale.
"""
