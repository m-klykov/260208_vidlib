# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running

Desktop video-analysis app (PySide6 + OpenCV + PyTorch/ultralytics). Python 3.12, deps managed by Pipenv (`Pipfile`; torch comes from the CUDA 12.1 index). A `.venv` exists in the repo root.

```
pipenv install        # or use .venv
python main.py        # run from repo root
```

There is no test suite, linter, or build step. Comments and UI strings are largely in Russian.

Model weights are loaded from `models/` (YOLO `.pt` files, `depth_anything_v2_vits.pth`, `depth_v2_local`); `vid/` is a scratch folder for sample videos.

## Architecture

MVC with prefixed module names in `vidlab/`:
- `c_` controller (`c_video.VideoController`, a QObject that owns the models, play timer, and emits Qt signals the views subscribe to)
- `m_` models, `v_` views/widgets, `f_` filters, `u_` UI utils, `m_config`/`m_settings` app constants and QSettings (recent files, window geometry).

`main.py` builds `VideoController` + `v_main.MainView`.

### Project persistence
Opening `foo.mp4` creates/loads `foo.json` next to it (`m_project.VideoProjectModel` → `m_project_ext.VideoProjectExtModel`). JSON is `{"scenes": [...], "filters": [{name, num, enabled, params}]}` (legacy format was a bare scene list). Per-filter heavy data (analysis caches, tracks) lives in `foo_fdata/` (`cache_dir`), named by `FilterBase.get_id()` (`<name>_<num>`).

### Filter pipeline (the core concept)
`VideoProjectExtModel.filters` is an ordered list; `VideoController.get_processed_frame` runs each enabled filter (`is_active_at(idx)`) over the frame in order. To add a filter:
1. Subclass `f_base.FilterBase` (or `f_asinc_base.FilterAsyncBase` for background analysis), set `self.name`, implement `get_params_metadata()` (dict of `{type, min, max, default}` — defaults seed `_params`, bounds are enforced in `set_param`) and `process(frame, idx)`.
2. Register it in `filter_registry` in `m_project_ext.py` (the key is the name stored in JSON; some filters are commented out there = disabled).

Filter details that span files:
- `float` params can be keyframe-animated: stored as `{"is_animated": True, "keys": {"<frame>": val}}` and interpolated by `get_param` at `current_frame_idx` (set by controller before `process`). Always read via `get_param`, not `_params`.
- Params are guarded by a `QMutex` because analysis threads touch filters.
- `FilterAsyncBase` runs `run_internal_logic(worker)` on a `QThread` via `FilterAsincWorker`; loops must poll `worker.is_running`; progress is emitted as dicts.
- Optional overlay/UI hooks: `render_overlay(painter, ...)`, `handle_mouse_*`, `get_timeline_data()`; tracking hooks: `init_tracker/update_tracker/stop_tracker/is_tracking` (controller drives these for the `focused` filter during playback).

### Tracking / SLAM subsystem
`f_cam_tracker2d`, `f_map_tracker`, `f_slam_tracker`, `f_stabilizer` are filters backed by models: `m_cam_tracker_*`, `m_slam_base` (`SlamBaseModel` — metadata-driven config like filters), `m_slam_cv2d`, `m_track_man.TrackerManager` (merges OpenCV tracker output with manual keyframes), and `m_track_storage.TrackerStorage` (custom binary track file, `TRK!` header / `RGST` range-table footer, block cache).

`f_slam_tracker.py` is the key filter (camera motion + obstacle map for a ground drone). It is a thin wrapper: the SLAM math lives in a model class chosen by the class attribute `model_class` (same interface as `SlamBaseModel`: `update`, `get_points`, `get_wpoints`, `get_horizon_angles`, `get_fwd_velocity`, `get_full_path`).
- `SlamCv2dModel` (`m_slam_cv2d.py`) — the original two-frame-flow version; kept untouched as a fallback ("SLAM Tracker").
- `SlamLongModel` (`m_slam_long.py`) with `FilterSlamTracker2` (`f_slam_tracker2.py`, "SLAM Tracker 2") — ray geometry in units of camera height (camera height, tilt and odometry scale unknown; `fov_h` is a user parameter). Per frame: camera rotation (pitch/yaw/roll) from the epipolar constraint on the sphere (`_estimate_omega`, translation along the FOE ray), pose = body orientation (yaw without leak, pitch/roll with leak) + position (step from ground points, `_estimate_step`); each point is triangulated from its whole history window (`_classify`, ray intersection weighted by 1/range², forgetting `forget`), giving X/H/Z and an uncertainty `sigH` that gates the class. Rotation therefore does NOT suspend classification. Classes: road/terrain, obstacle (height step vs. a smooth ground surface near the drone — `_find_obstacles`), landmark (above the camera→horizon ray, e.g. trees: not an obstacle), frozen (drone body, screen graphics), moving (cluster of anomalous points), noise (isolated anomalous points, dropped + reseed ban). Tracking slips (jumps) reset a point's history. Camera tilt (horizon row `fy`) is corrected in a closed loop from the slope of the ground plane fitted over ALL confident ground points up to `tilt_range` (`_tilt_fit`: near-start, then far points with robust weights — far points have the most leverage on tilt); the gain scales with the range spread (`lev`), the update FREEZES when there is no leverage (no far points), and a weak spring pulls `fy` to the user's `horizon_y0` (`horizon_pull`, stronger when `lev` is low) so it cannot slide away; FOE x from trajectory lines. Roll: the displayed/stabilizing roll (`rho`, `curr_roll`) is the BODY roll `kap` (from `Rb`, leak `roll_leak`), NOT the accumulated camera-frame ωz — for a camera pitched down, a turn about the vertical axis has ωz≠0 while the horizon does not tilt, so the old accumulated ωz made the horizon bank in turns; `_estimate_omega` also has a weak ridge prior on body roll rate (`roll_prior`). The overlay horizon is the degree scale (`FilterSlamTracker2._draw_horizon_cv`) through the estimated FOE, tilted by `curr_roll`. (A dynamics-based horizon estimator from vertical point velocities was tried and dropped: too noisy against pitch-rate error.) Its geometric core `_advance(p1, ok, w, h, roi)` takes ready tracks (no images), so it can be tested on synthetic pinhole projections. The model's docstring has the invariants it relies on.
- `Slam2dModel` (`m_slam_2d.py`) with `FilterSlam2d` (`f_slam_2d.py`, "SLAM 2D") — the flat, no-3D baseline (the user's rule: "our truth is only the frame sequence"; 3D radar/side view are intentionally absent). Per processed frame: LK tracking (age = real video frames tracked); global motion from the ground-plane flow field `dx=tx-ρ·ry+κ(y-yh)(x-xf), dy=ty+ρ·rx+κ(y-yh)²` fitted linearly (robust IRLS) on points below the current horizon — this is what separates frame shift (yaw/pitch) from expansion; a plain uniform-expansion fit cannot (gauge: `t-kF`), it drifted the horizon to the frame bottom. The fit yields roll ρ, shift t, forward spread κ (`fwd`) and the convergence point F=(xf,yh) = horizon line (clamped inside the frame, smoothed, frozen + weak spring to `horizon_y0` when unobservable). Per-point trails keep the last `trail_len` `(frame_no, x, y)`; accumulated scene shift/roll per frame number (`g_R`, `g_S` ring) re-project old positions into the current frame, so trails move with the scene on turns; polylines are simplified with RDP. Classes by screen behavior only: NEW (age<10) / BG / FROZEN (screen-fixed graphics / drone body: judged by the RAW per-frame displacement before any rotation compensation, `<FZ_D` while the 85th percentile of raw displacements says the scene moves; such points are excluded from the global-motion fit and from residual analysis, their trails are not drawn (compensation would turn them into fake trails), and they don't consume the `max_corners` budget nor get reseeded on the frozen mask — otherwise UI graphics around the frame edges captured the fit and the real scene became "movers") / MOVER (persistent residual + cluster ≥3) / NOISE (lone residual, dropped + reseed ban). Road / obstacle (still 2D, a second status `kind` on top of BG): `r` = point flow (minus frame shift and roll) / ground-plane flow at the same screen spot, accumulated over the track history; a point Hp above the road has `r=h/(h-Hp)`, so `hrel=1-1/r`, and its top-view position in camera-height units is `Z=f/((y-yh)r)`, `X=(x-xf)/((y-yh)r)`. The road reference `r_ref` comes from the corridor straight ahead, clamped to `REF_LIM`; obstacle = `r-r_ref>DR` in a cluster of >=3; above the horizon = landmark (not on the top view). The filter colors points by kind and draws the top view (`top_range`) and an obstacle mask. Known blind spots: straight ahead near the convergence point flow is too small to measure until the object is close; an object moving the same way as the drone looks like road or unknown. Duplicate frames (exact or codec-level) change nothing except `stop_frames`; per-frame rates are divided by the frame span, so yaw/horizon are independent of duplicates. Thresholds are internal constants (`_add_system_params`); the UI exposes only ROI, `max_corners`, `min_distance`, `fov_h`, `horizon_y0`, `trail_len`, `top_range` and show toggles. The core `_advance2d(p1, ok, w, h, roi, idx, span)` takes ready tracks (testable without images).
- Known limits of `SlamLongModel`: needs a roughly correct `horizon_y0` prior (with far points the loop converges from ±0.1 of frame height; without them the horizon just stays near the prior); accumulated pitch shift `S_y` (leaky) can drift on shaky stretches; `Z` scale depends on `fov_h` (not estimated yet); a moving object whose relative motion is parallel to the camera motion is explained as a static point (not detected); odometry step assumes the road dominates the lower half of the frame; no cache for the obstacle map yet.

### Views
`v_main` (window), `v_video`/`v_video_display` (player + overlay), `v_timeline`, `v_scene_list`, `v_filter_man` (filter list + auto-generated param editors from metadata), `v_histogram`.
