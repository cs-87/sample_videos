# Example run

`example_input/` — six `analyze.py` result JSONs (checkerboard, dead_leaves,
moving_dot, perlin_noise, siemens_star, voronoi), each from a synthetically
blurred+noised "captured" copy of the corresponding clip in
`../../synthetic_videos/videos/`, analyzed with `--max-frames 2
--alignment identity`. Built only to exercise `rank.py` against a
realistic multi-video input set — not real camera captures.

`example_report/` — `rank.py`'s output from `example_input/`:
`robustness_report.json` plus `plots/`. Regenerate with:

```
python3 rank.py --input-dir build_out/example_input --output-dir build_out/example_report
```
