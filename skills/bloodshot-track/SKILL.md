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

1. **Inspect telemetry first:** `bloodshot-track telemetry <clip.mp4>` returns native resolution, exact rational FPS (`50/1`, `24000/1001`, `60000/1001`), frame count, and real per-frame shutter exposure.
2. **Track from `observe.jsonl` in one decode pass:** run `bloodshot-track track-batch <clip.mp4> --observe observe.jsonl --from-frame F0 --to-frame F1 -o shot.scene.json --fusion-dir ... --usd-dir ... --slit-dir ...`. Multiple sightings sharing a `surface_id` automatically seed multi-frame re-acquisition across full occlusions. For a single sign, use `track-plane` (with optional `--seeds`).
3. **Verify at frame granularity:** always inspect the output `qc` JSON (`ok_frames`, `jerk_p95_px`, `step_mad_luma`) AND visually open the stabilized slit-scan JPEG. Straight vertical lines confirm zero wobble; bent or sawtooth lines mean the seed or visibility range failed.
4. **Never smooth corners post-hoc:** preserve real camera gait and let the 6-DoF IMU-plane solver bridge occlusions and exits.
