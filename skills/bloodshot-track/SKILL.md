---
name: bloodshot-track
description: Pure-Blood 6-DoF planar AR tracker, camera telemetry decoder, and every-frame QC verifier emitting track-scene/1 JSON, OpenUSD .usda, Resolve Fusion .setting, and visual verification sheets.
---

# bloodshot-track

Use `bloodshot-track` whenever you need frame-accurate 6-DoF planar AR tracking, native MP4 camera telemetry (`djmd` exposure/ISO/focus + `dbgi` gimbal Euler), or visual + frame-granularity lock verification on flat video clips.

## Scope boundary

- **Owns:** native 4K tracking, exact rational FPS + camera telemetry extraction, `track-scene/1` scene contracts, OpenUSD `.usda` / Resolve Fusion `.setting` export, stabilized slit-scans, and 3x2 visual verification sheets.
- **Does not own:** editorial timelines (DaVinci Resolve), declarative Fusion graphics design (`bloodshot-fusion`), curved/cloth deformation (`bloodshot track --model cylinder|surface`), or 360° dual-lens reframing (`reframe360`).

## Workflow

1. **Inspect telemetry first:** `bloodshot-track telemetry <clip.mp4>` returns native resolution, exact rational FPS (`50/1`, `24000/1001`, `60000/1001`), frame count, and real per-frame shutter exposure.
2. **Track planar signs in one decode pass:** run `bloodshot-track track-batch <clip.mp4> --observe observe.jsonl --from-frame F0 --to-frame F1 -o shot.scene.json --fusion-dir ... --usd-dir ... --slit-dir ... --verify-dir ...`. Each `observe.jsonl` line is a JSON object such as `{"kind":"text","frame":360,"box_px":[x0,y0,x1,y1],"surface":"plane","surface_id":"s1"}` (or `"quad_px":[x0,y0,x1,y1,x2,y2,x3,y3]`). Multiple sightings sharing a `surface_id` automatically re-acquire across full occlusions. For a single sign, use `track-plane` with `--box x0,y0,x1,y1` or `--quad x0,y0,x1,y1,x2,y2,x3,y3` (plus optional `--seeds` and `--verify-out`). Output parent directories are created automatically.
3. **Verify visually and at frame granularity:** always read the returned `qc` JSON (`visible_span`, `measured_ranges`, `interpolated_ranges`, `interior_drops`, `worst_frames`, `jerk_p95_px`, `hints`) AND open both the 3x2 verify sheet (`--verify-out` or `bloodshot-track inspect <clip.mp4> --scene shot.scene.json -o verify.jpg`) and the stabilized slit-scan JPEG. Green overlays and straight vertical slit-scan lines confirm lock; amber/red overlays or sawtooth lines show exactly which frames need a tighter quad or second seed.
4. **Never smooth corners post-hoc:** preserve real camera gait and let the 6-DoF IMU-plane solver bridge occlusions and exits.
5. **Report tool friction:** pass `--complaints "..."` (CLI) or `"complaints": "..."` (MCP) on any call to log bugs or UX friction (omit personal names, places, and dates).
