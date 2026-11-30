# P0 motion registration candidate

Status: awaiting human visual approval. The original assets, spec and V1 video are preserved. Frozen copies of the old extractor and compositor are under `scripts/frozen/` and `runtime/frozen/`.

`motion_assets.prepare_cadence` recovers the known 16 fps Wan timebase from the old duplicated 24 fps files, retimes RGB at the exact requested playback speed, and interpolates to 24 fps before segmentation. This assumes known Wan source cadence; it is not general duplicate detection. A guard sample avoids a fractional-duration tail hold. Future Wan studio saves retain native cadence.

Extraction uses one padded union crop across the clip, preserving source pixel geometry. Canonical scale is shared by all jobs with the same explicit `actor`; independent extraction batches must reuse that actor calibration. Stationary actions use a constant root and ground anchor. Walks use a smoothed horizontal root. The cached bridge uses `in_place` root removal because its studio source drifts sideways. Source jump lift remains in the pixels. RGBA export preserves alpha without squaring it.

Registration v2 metadata stores the crop, canonical source height, display height, root mode and per-frame source root. The compositor subtracts the same root trajectory it applies as world displacement. This prevents the compositor from adding linear foot sliding; it cannot repair sliding already generated inside a Wan source. Fractional speeds require preparing a matching RGB cache, rather than skipping frames at runtime. Speed/FPS mismatch and out-of-bounds tracked paths fail explicitly. Legacy assets retain their original path.

Run from the repository with the main orchestrator Python:

```bash
PYTHONPATH=.:src python scripts/run_motion_jitter_comparison.py
```

The runner unloads Gemma before BiRefNet. It preserves camera, environment, lighting, action boundaries, speeds, initial positions and prop timing. Canonical scale and source-tracked walk endpoints intentionally differ from the old normalization/linear endpoint. Optical-flow disocclusions, source pose transitions and perceived ground contact still require visual review. No new characters, diffusion generation, TTS or architecture expansion were attempted.
