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
- `SlamLongModel` (`m_slam_long.py`) with `FilterSlamTracker2` (`f_slam_tracker2.py`, "SLAM Tracker 2") — ray geometry in units of camera height (camera height, tilt and odometry scale unknown; `fov_h` is a user parameter). Per frame: camera rotation (pitch/yaw/roll) from the epipolar constraint on the sphere (`_estimate_omega`, translation along the FOE ray), pose = body orientation (yaw without leak, pitch/roll with leak) + position (step from ground points, `_estimate_step`); each point is triangulated from its whole history window (`_classify`, ray intersection weighted by 1/range², forgetting `forget`), giving X/H/Z and an uncertainty `sigH` that gates the class. Rotation therefore does NOT suspend classification. Classes: road/terrain, obstacle (height step vs. a smooth ground surface near the drone — `_find_obstacles`), landmark (above the camera→horizon ray, e.g. trees: not an obstacle), frozen (drone body, screen graphics), moving (cluster of anomalous points), noise (isolated anomalous points, dropped + reseed ban). Tracking slips (jumps) reset a point's history. Camera tilt (horizon row `fy`) is corrected in a closed loop from the ground-plane slope (`_tilt_update`, `tilt_sign=-1`); FOE x from trajectory lines. Its geometric core `_advance(p1, ok, w, h, roi)` takes ready tracks (no images), so it can be tested on synthetic pinhole projections. The model's docstring has the invariants it relies on.
- Known limits of `SlamLongModel`: needs a roughly correct `horizon_y0` prior (tilt loop converges from ±0.1 of frame height); `Z` scale depends on `fov_h` (not estimated yet); a moving object whose relative motion is parallel to the camera motion is explained as a static point (not detected); odometry step assumes the road dominates the lower half of the frame; no cache for the obstacle map yet.

### Views
`v_main` (window), `v_video`/`v_video_display` (player + overlay), `v_timeline`, `v_scene_list`, `v_filter_man` (filter list + auto-generated param editors from metadata), `v_histogram`.
