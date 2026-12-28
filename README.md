# bloodshot-track

**Pure-Blood 6-DoF planar AR overlay tracker, camera telemetry decoder, and every-frame QC verifier.**

No Python. No OpenCV. Compiles to a single ~1.4 MB native binary (CLI + MCP server) that emits the canonical `track-scene/1` JSON contract alongside DaVinci Resolve Fusion `.setting` and OpenUSD `.usda` exports.

## Why

Sparse per-frame feature tracking with post-hoc corner smoothing wobbles, buzzes, and lags real 2 Hz walking bob. `bloodshot-track` fixes every layer of that failure mode:

- **Native MP4 camera telemetry (`djmd` + `dbgi`)**: mmap-reads per-frame camera orientation and exposure/ISO/focus straight from DJI Osmo MP4 boxes via Blood's `proto` package.
- **Anti-aliased native-4K VideoToolbox decode**: streams exact source frame indices via a leak-free hardware decoder with zero temporary JPEG spools.
- **Multi-scale ESM on SL(3) + Tukey biweight IRLS**: aligns 3-channel illumination/flicker-invariant dense features (local ZNCC + Sobel gradients) against one fixed canonical anchor using exact pixel-center coordinates. Passers-by, poles, and specular glare receive zero weight.
- **Global non-causal 6-DoF IMU + rolling-shutter plane BA**: solves one shared 3D plane normal, one clip-global IMU mounting offset, rolling-shutter readout, and per-frame camera translation via O(N) banded Cholesky with a zero-lag physical gait prior that bridges full occlusions and partial off-screen exits.
- **Every-frame QC gate**: measures corner jerk, rectified temporal consistency, and renders stabilized x-t slit-scan JPEGs (straight vertical lines prove zero wobble).

## Quick start

Requires [Blood](https://github.com/anomalyco/blood) (`0.0.25`) and `ffmpeg`/`ffprobe` on `PATH`:

```sh
blood test --release
blood build bloodshot_track.main --release --opt 3 -o build/bloodshot-track
./build/bloodshot-track self-test
```

### Track a planar sign at native 4K (single or multi-seed)

```sh
./build/bloodshot-track track-plane clip.mp4 \
  --id sign_01 \
  --from-frame 304 --to-frame 424 --ref-frame 360 \
  --box "1420,980,1865,1142" \
  -o out/sign_01.scene.json \
  --fusion-out out/sign_01.setting \
  --usd-out out/sign_01.usda \
  --slit-out out/sign_01_slit.jpg \
  --verify-out out/sign_01_verify.jpg
```

Use `--quad "x0,y0,x1,y1,x2,y2,x3,y3"` for tight perspective corners or `--box "x0,y0,x1,y1"` for axis-aligned VLM boxes (outer corner wedges are automatically downweighted). Pass `--seeds "frame:x0,y0,...;frame2:..."` to re-acquire across full occlusions. Output parent directories are created automatically.

### Single-decode batch tracking from `observe.jsonl`

Decode a clip span once and track every planar sighting grouped by `surface_id` into one unified `track-scene/1`:

```sh
./build/bloodshot-track track-batch clip.mp4 \
  --observe observe.jsonl \
  --from-frame 304 --to-frame 424 \
  -o out/shot.scene.json \
  --fusion-dir out/fusion --usd-dir out/usd \
  --slit-dir out/slits --verify-dir out/verify
```

### Visual verification (`inspect`) and agent friction reporting

Render a labelled 3x2 visual verification contact sheet (`ENTRY`, `Q1`, `REF`, `WORST`, `Q3`, `EXIT` with green/amber/red quad overlays) for any saved `track-scene/1`:

```sh
./build/bloodshot-track inspect clip.mp4 --scene out/shot.scene.json -o out/verify.jpg
```

Every CLI and MCP command accepts `--complaints "..."` (`"complaints": "..."` in MCP) to log tool friction to `$BLOODSHOT_TRACK_COMPLAINTS` or return a privacy-scrubbed prefilled GitHub issue URL.

### Run as an MCP server

```sh
./build/bloodshot-track mcp
```

Tools (`telemetry`, `track_plane`, `track_batch`, `inspect`, `self_test`) share one compile-time Blood struct definition so CLI flags and MCP JSON schemas never drift.

## `track-scene/1` Contract

- **2D image pixels**: top-left origin, Y down, pixel centers at `(x + 0.5, y + 0.5)`.
- **3D world & camera**: OpenUSD right-handed (`+X` right, `+Y` up, `-Z` view), row-major column-vector 4x4 camera-to-world matrices.
- **2D quads are derived caches**: Fusion `.setting` (`CornerPositioner`, `MappingType = 1`, `Linear = true`, exact `ShutterAngle`) and `.usda` are generated from the same 6-DoF plane anchor.

## Licence

MIT — see [LICENSE](LICENSE).
