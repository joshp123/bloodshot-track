---
name: bloodshot-track
description: Pure-Blood 6-DoF planar AR tracker, camera telemetry decoder, and every-frame QC verifier emitting track-scene/1 JSON, OpenUSD .usda, and Resolve Fusion .setting files.
---

# bloodshot-track

Use `bloodshot-track` whenever you need frame-accurate 6-DoF planar AR tracking, DJI Osmo camera telemetry (`djmd` exposure/ISO/focus + `dbgi` gimbal Euler), or stabilized slit-scan QC on flat video clips.

## Scope boundary

- **Owns:** native 4K tracking, camera telemetry extraction, `track-scene/1` scene contracts, OpenUSD `.usda` / Resolve Fusion `.setting` export, and every-frame slit-scan QC.
- **Does not own:** editorial timelines (DaVinci Resolve), declarative Fusion graphics design (`bloodshot-fusion`), or 360° dual-lens reframing (`reframe360`).

## Workflow

1. **Inspect telemetry first:** `bloodshot-track telemetry <clip.mp4>` returns native resolution, rational FPS, frame count, and real per-frame shutter exposure.
2. **Track a surface from a verified 4K seed quad:** run `bloodshot-track track-plane` with `--from-frame`, `--to-frame`, `--ref-frame`, `--quad "x0,y0,x1,y1,x2,y2,x3,y3"`, `-o <out>.scene.json`, plus `--fusion-out`, `--usd-out`, and `--slit-out`.
3. **Verify at frame granularity:** always inspect the output `qc` JSON (`ok_frames`, `jerk_p95_px`, `step_mad_luma`) AND visually open the stabilized slit-scan JPEG. Straight vertical lines confirm zero wobble; bent or sawtooth lines mean the seed or visibility range failed.
4. **Never smooth corners post-hoc:** preserve real camera gait and let the 6-DoF IMU-plane solver bridge occlusions and exits.
