# LOV Animation Studio — Actionable Continuation Plan (Next Steps for Codex)

## Latest P0.5.2 review gate — 2026-11-28

P052 control-first investigation and three isolated 4.5s/native16fps tests are complete. **STOP for human owner and ChatGPT review.** Visual feasibility was not demonstrated: shoulder gaps, mesh folds, closed-paw grasp and faulty eyelid reconstruction remain. Exact socket offsets do not validate contact. A has2unreachable retraction frames; independent pot template observations fail under occlusion. P04 remains accepted experimental appearance baseline; P05 rejected and P051 interaction criteria unmet. No full scene/P06/production integration/lip-sync/3D/new downloads/manual frame repair. An installed S2V control-video probe failed during VAE encoding with another Ollama model occupying VRAM; result is inconclusive, not proof of hardware incompatibility. No retry or other-job termination. Proposed hybrid requires reviewed layered reference art first; compiler annotations are agent-authored and unreviewed.45tests pass, new code Ruff clean,79baseline/source hashes unchanged. Report: `docs/reports/2026-11-28_LOV_P052_v001_REPORT.md`; architecture: `docs/P052_CONTROL_FIRST_ARCHITECTURE.md`; archive: `benchmarks/2026-11-28_P052_v001/`. Historical gates below are preserved and superseded.


## Latest P0.5.1 review gate — 2026-11-28

P051 isolated A/B/C experiments complete; **STOP for human owner and ChatGPT review**. P05 remains human REJECTED; P04 remains accepted experimental appearance baseline only. Full26s scene was NOT rebuilt: semantic hand/contact control and convincing reciprocal gaze failed feasibility. A rejects both known human/gift and duplicate-Pip negatives, but defers4/5content-clear clips;407frames feature-screened,171semantic-reviewed, no library admissions. B0/10independent contacts; hand disagreement16–51worldpx, object execution blocked. C reuses3.0625s single-character body; subtle local facial trial, true gaze unmeasured.40tests pass; no artistic approval. No new model/download/diffusion/manual frame repair/production changes/lip-sync/P06. Report: `docs/reports/2026-11-28_LOV_P051_v001_REPORT.md`; contract: `docs/P051_CONSTRAINED_PERFORMANCE_CONTRACT.md`; archive: `benchmarks/2026-11-28_P051_v001/`. Human decision required on independent semantic annotation/model-evaluation path. Historical gates below are superseded, retained as history.


## Latest P0.5 review gate — 2026-11-28

P05 v001 continuous26s/native16fps benchmark rendered. Local diagnostic verdict: FAILED interaction. Partner reaction adds a human/gift; largest-component extraction replaces Pip with the intruder at f297(18.5625s). Pot tracking follows a costume strap; exact placement misses by44px. Destination root proxies land within1.3px; these metrics do not validate acting. P04 appearance remains accepted experimental baseline. No production integration. STOP for human/ChatGPT review before P05 revision or P06. Report: `docs/reports/2026-11-28_LOV_P05_v001_REPORT.md`; archive: `benchmarks/2026-11-28_P05_v001/`; contract: `docs/P05_PERFORMANCE_CONTRACT.md`. Historical gate entries below are superseded by this gate.


> **Golden Rule:** Fix P0 (motion jitter & stuttering) FIRST using controlled side-by-side comparisons and get **human visual approval** before expanding the engine or producing a new full cartoon.

## Phase 1 (IMMEDIATE — P0): Eliminate Character Motion Jitter & Stuttering
Run a controlled 3-part fix on the existing cached Barnaby & Pip studio clips (`output/char_anim_benchmark/` & `output/reusable_motion_cache/raw_studio_clips/`):

1. **Preserve Native `16 fps` Raw Wan Frames (Eliminate `1-2-1-2` Cadence Judder):**
   - Stop saving Wan studio clips with FFmpeg `-r 24` frame duplication! Save raw `16 fps` frames directly from ComfyUI (or deduplicate existing clips back to `16 fps`), and test:
     - **Option 1A:** Pure `16 fps` playback (`16 fps` or `24 fps` via true optical-flow interpolation — e.g. `ffmpeg minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:vsbmc=1` or local RIFE on the studio video **before** BiRefNet extraction!).
     - **Option 1B:** Keep `speed = 1.0` (integer 1:1 frame stepping) in `motion_graph_compositor.html` so no frames are ever skipped or doubled unevenly.
2. **Replace Per-Frame BBox Cropping with Fixed-Canvas Extraction + Smoothed Root Anchor:**
   - In `scripts/extract_motion_assets.py`, do **NOT** re-crop and re-center every frame independently by its noisy per-frame `fx`!
   - Instead:
     - Keep every frame registered in its **exact locked-camera `832×480` pixel coordinates** (preserving Wan's rock-solid internal temporal stability!), crop a **single clip-wide union bounding box** across all frames, and apply a **Savitzky-Golay / EMA low-pass filter** to the extracted root trajectory `(foot_x(t), foot_y(t))`.
     - For stationary clips (`turn`, `jump`, `emotion`, `pip_offer`, `pip_hop`, `barnaby_side_profile_to_front_3q`), anchor to a **single constant clip median foot point `(fx_const, fy_const)`** — ZERO per-frame anchor wobble!
     - For `walk` clips, subtract the **actual smoothed per-frame `src_foot_x(t)`** inside the sprite AND apply that exact delta `dx(t)` in the compositor (exact root-motion extraction, eliminating both anchor jitter AND linear-velocity foot sliding!).
   - Normalize scale across all clips of the same character using a **single canonical character height** (`char_canonical_h`) rather than per-clip median height, eliminating scale pops across transitions.
3. **Controlled Before-vs-After Verification:**
   - Render `jitter_fix_before_vs_after.mp4` comparing the previous `mg_bench_10s_v1.mp4` side-by-side against the stabilized version.
   - Upload to Google Drive and pause for **human visual review** before proceeding!

## Phase 2 (P1 — After P0 Human Approval): Audio-Conditioned Facial Animation Decision
Based on human review of Track 2 (`comparison_i2v_vs_s2v_lipsync.mp4`):
- **Option A (Tune `Wan 2.2 S2V`):** Test higher audio guidance / 20–24 steps / S2V-compatible distillation LoRA + starting from a slightly open-mouth neutral portrait (or `WanInfiniteTalkToVideo` already present in `ComfyUI/comfy_extras/nodes_wan.py:1516`).
- **Option B (Hybrid Talking Close-Up):** Evaluate whether `Wan 2.2 S2V` on stylized human-like characters (like Pip) articulates much more expressively than on a snouted badger (Barnaby), and compare against `faster-whisper`-driven painted mouth morphs.

## Phase 3 (P2 — After Motion & Lip-Sync Approval): Generalisation & Autonomous 15s Showcase
- Automate `hand_socket_norm` and canonical pose detection (`start_pose`, `end_pose`) via Gemma 4 Vision so **zero manual clip metadata** is needed.
- Run a completely autonomous 15-second benchmark with **2 brand-new Gemma-invented characters** in a **brand-new painted environment** + Engines 5, 6, 7 (Voice, Music, Sound Design) for final human review.

## Current review gate — 2026-11-28

P0 candidate rendered and uploaded: [before vs after](https://drive.google.com/file/d/1rv-IcO0OF1x7dT7wxATRRzisTwfxC9Ba/view). Original is LEFT; candidate RIGHT. Review cadence, foot contact, silhouettes and action seams. Engineering diagnostics pass; artistic quality remains unapproved. Stop before Phase 2/3 until human approval. See `MOTION_REGISTRATION.md`.

## P0.2 review gate — 2026-11-28

Prior P0 failed human review. The isolated P0.2 experiment is complete at `../output/motion_p02_stitch_grounding_v1/`:84 frames,16fps,5.25s; normal/slow comparison and report supplied for review. Human approval is pending. Stop before any permanent Engine2 floor split fix, production MotionGraph integration or new diffusion experiment.


## Current P0.3 gate — 2026-11-28

P0.2 was provisionally accepted; P0.3 isolated30s stress test is complete and uploaded. STOP pending human and ChatGPT review. No production integration or lip-sync work. Report: `docs/reports/2026-11-28_LOV_P03_v001_REPORT.md`; index: `docs/DEVELOPMENT_INDEX.md`; local media: `benchmarks/2026-11-28_P03_v001/`. Native16fps,480frames;21tests pass. Carry travel, pot size during setdown, reciprocal gaze and stride/contact dynamics remain unresolved. Software tests are diagnostic only. Historical older gate entries below/above are superseded by this current state, not erased.


## Current P0.4 gate — 2026-11-28

The user supplied independent P0.3 review (overall6.5/10, unresolved color/lighting/identity/grounding/prop/interaction defects) and explicitly authorized P0.4 appearance processing on the exact same30s sequence. P0.4 is complete and uploaded; STOP pending human and ChatGPT review. No production integration or new motion/model generation. See `docs/reports/2026-11-28_LOV_P04_v001_REPORT.md`, `docs/P04_APPEARANCE_CONTRACT.md`, and `docs/DEVELOPMENT_INDEX.md`. Same480frames/native16fps,0px trajectory change; lower sampled appearance variation but15/27material seam jumps regress; anatomy/prop/gaze/foot dynamics/staging unresolved. 27software tests pass; artistic quality UNAPPROVED. Older gate entries describe history and are superseded by this current state.
