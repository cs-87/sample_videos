"""Robustness Ranking: an independent project that reads a folder of
property_analysis ``analyze.py`` result JSON files and ranks every
measured feature by how robustly it survives camera capture, across many
different videos/content types. See ../build_out/rank.md for the full
spec and ../RANK_DESIGN.md for the design rationale.

This project depends on property_analysis's output *schema* (the
``{"original","captured","comparison"}`` / ``{"mean","std","min","max"}``
leaf conventions documented in ``feature_model.py``), not on its code --
no import here reaches into ``property_analysis``.
"""
