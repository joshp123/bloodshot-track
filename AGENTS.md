# AGENTS.md — bloodshot-track

`bloodshot-track` is a **public MIT, pure-Blood** 6-DoF planar AR tracker, camera telemetry reader, and every-frame QC tool that emits the canonical `track-scene/1` contract for DaVinci Resolve, Bloodshot Fusion, and OpenUSD.

## Hard Boundaries

1. **Zero Python.** All tracking, telemetry parsing, 6-DoF bundle adjustment, contract serialization, exporters, and QC live in compiled Blood (`toolchain` in `package.blood`). Never add Python helpers, scripts, or test harnesses.
2. **Public repository hygiene.** Never commit real footage, film clips, frame crops, personal paths, external volume names, T3 thread links, private show tokens, or real people/locations. All tests and fixtures in git must be synthetic or programmatically generated. Benchmarks on real footage pass clip paths as CLI arguments and write outside the repo.
3. **Scope boundary.**
   - `bloodshot-track` owns: hardware-decoded 4K frame reading, native MP4 camera telemetry (`djmd`/`dbgi`), sub-pixel multi-scale ESM-SL(3) + Tukey-IRLS tracking, global non-causal 6-DoF IMU + rolling-shutter plane bundle adjustment, `track-scene/1` JSON / `.usda` / Resolve Fusion `.setting` export, and every-frame QC (stabilized slit-scans, slip/drift/jerk gates).
   - `bloodshot-fusion` owns declarative Fusion graphics and AR design primitives.
   - `reframe360` owns 360° dual-lens sphere calibration and spherical reframing.
   - DaVinci Resolve owns editorial timelines, cuts, mixing, grading, and delivery.
4. **No post-hoc corner smoothing.** Never apply Gaussian/low-pass blur across 2D corner tracks; preserve real camera gait and let the global 6-DoF IMU-plane solver enforce physical rigidity with zero lag.
5. **Two-tier upstream fast-follow.** Take clean, non-breaking Blood patch bumps as-you-go (at most once per day when `blood test --release && blood lint` stay green with no behaviour change). When upstream Blood or Bloodshot ships a new primitive or pipeline shift that overlaps with local code, never swap blindly: flag it and benchmark head-to-head on real footage before replacing a working implementation.
