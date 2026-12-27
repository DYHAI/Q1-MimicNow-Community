# Q1 MimicNow web viewer

Static Three.js viewer for the Q1 adaptation of MimicNow.  It loads only the Q1 visual
meshes and the Q1-retargeted BONES-SEED reference trajectories; no Unitree G1 motion or
mesh asset is shipped in this page.

## Run locally

```bash
cd website
python3 -m http.server 8080
# open http://localhost:8080
```

The page uses ES modules and `fetch()`, so opening `index.html` via `file://` is not
supported.  Any static web server works.

## Rebuild assets

From the repository root:

```bash
.venv/bin/python tools/export_website_assets.py
.venv/bin/python tools/export_website_assets.py \
  --evaluation runs/q1_seed0_5100steps_v4/full_evaluation.json
```

Without `--evaluation`, the separate drop-down is labelled **high-difficulty candidates**
and explicitly says that evaluation is running.  With `--evaluation`, it is replaced by
real failed clips from the full 129,514-clip evaluation, with first-failure time, maximum
termination margin, normalized return, and body-position RMSE.

Optional `--stress-evaluation FILE` fills remaining slots with real failures under an
explicitly labelled out-of-distribution stress condition (for example lower friction or
action noise).  The standard full-library result is always kept separate in the summary.

## Files

- `index.html`, `styles.css`: layout and controls.
- `app.js`: Three.js rendering, Q1 kinematics, motion playback, drop-downs and metrics.
- `vendor/`: Three.js 0.160.0 and its MIT license.
- `assets/q1_model.{json,bin}`: compiled Q1 visual meshes and body/joint description.
- `assets/q1_motions.bin`: 50 Hz trajectories, 30 float32 values/frame (root xyz, root
  quaternion xyzw, 22 hinge angles, and a per-frame visual ground-clearance lift).
- `assets/demo.json`: curated categories, clip offsets, and full-evaluation records.

## Interaction

- Search or use the drop-down to choose among all 44 showcase clips.  The 29 successful
  clips sort first, followed by a final "Failed" group with the 15 failed showcase clips;
  the dedicated failure drop-down after the help section additionally expands all 50 examples.
- The separate failure drop-down expands 50 real failures from the full-library evaluation
  in the current build and sits below the help section.
- Drag to orbit, right-drag to pan, scroll to zoom.
- `Space`: play/pause, `R`: restart, `N`/`B`: next/previous clip, `G`: optional motion
  trail (blue trail is off by default),
  `L`: loop, `F`: camera follow, `A`: auto-orbit, `C`: ground-clearance correction,
  `/`: search.
