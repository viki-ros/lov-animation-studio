## Production-readiness commissioning — 2026-11-30

Owner explicitly requested standalone LOV production readiness before YTA integration. Renewed asset/readiness engineering is authorized; historical P052 failures and P04 appearance acceptance remain unchanged. Stage 1 audits/defines reviewed layered assets; no artistic approval, P06, lip-sync, downloads or integration implied. Current work: `docs/PAINTED_REFERENCE_PACK.md` and `docs/reports/2026-11-30_LOV_READINESS_v001_REPORT.md`.

# CODEX_START_HERE.md — Fast Onboarding for OpenAI Codex

## Latest P0.5.2 review gate — 2026-11-28

P052 control-first investigation and three isolated 4.5s/native16fps tests are complete. **STOP for human owner and ChatGPT review.** Visual feasibility was not demonstrated: shoulder gaps, mesh folds, closed-paw grasp and faulty eyelid reconstruction remain. Exact socket offsets do not validate contact. A has2unreachable retraction frames; independent pot template observations fail under occlusion. P04 remains accepted experimental appearance baseline; P05 rejected and P051 interaction criteria unmet. No full scene/P06/production integration/lip-sync/3D/new downloads/manual frame repair. An installed S2V control-video probe failed during VAE encoding with another Ollama model occupying VRAM; result is inconclusive, not proof of hardware incompatibility. No retry or other-job termination. Proposed hybrid requires reviewed layered reference art first; compiler annotations are agent-authored and unreviewed.45tests pass, new code Ruff clean,79baseline/source hashes unchanged. Report: `docs/reports/2026-11-28_LOV_P052_v001_REPORT.md`; architecture: `docs/P052_CONTROL_FIRST_ARCHITECTURE.md`; archive: `benchmarks/2026-11-28_P052_v001/`. Historical gates below are preserved and superseded.


## Current P0.5.2 authorization — 2026-11-28

Human authorized isolated control-first painted2D architecture investigation and3short benchmarks; supersedes P051stop only for P052. Preserve earlier failures and P04experimental appearance baseline. No fullscene/P06/production/lip-sync/newdownloads/manualframerepair/3D. Existing models may be probed; references annotated by agent are provisional, not human-reviewed autonomous compilation. Stop after archived report/verified uploads for human/ChatGPT review. A shared GPU resource conflict invalidated the initial S2V pose probe; do not infer hardware incompatibility or kill other jobs.


## Latest P0.5.1 review gate — 2026-11-28

P051 isolated A/B/C experiments complete; **STOP for human owner and ChatGPT review**. P05 remains human REJECTED; P04 remains accepted experimental appearance baseline only. Full26s scene was NOT rebuilt: semantic hand/contact control and convincing reciprocal gaze failed feasibility. A rejects both known human/gift and duplicate-Pip negatives, but defers4/5content-clear clips;407frames feature-screened,171semantic-reviewed, no library admissions. B0/10independent contacts; hand disagreement16–51worldpx, object execution blocked. C reuses3.0625s single-character body; subtle local facial trial, true gaze unmeasured.40tests pass; no artistic approval. No new model/download/diffusion/manual frame repair/production changes/lip-sync/P06. Report: `docs/reports/2026-11-28_LOV_P051_v001_REPORT.md`; contract: `docs/P051_CONSTRAINED_PERFORMANCE_CONTRACT.md`; archive: `benchmarks/2026-11-28_P051_v001/`. Human decision required on independent semantic annotation/model-evaluation path. Historical gates below are superseded, retained as history.


## Current P0.5.1 authorization — 2026-11-28

Human rejected P0.5 interaction quality and authorized isolated3–5s P0.5.1 experiments: full-clip identity-aware admission, independent semantic hand/prop control, and constrained Pip reaction. Preserve failed assets and successful P05 locomotion/registration/scheduling; P04 remains accepted experimental appearance baseline. No new models/downloads,3D,manual frame repair,lip-sync or production integration. Reconstruct the26s benchmark only if isolated feasibility improves. If semantic landmarks/identity validation cannot be made reliable with installed stack, report limitations and alternatives for approval. Stop after P051 for human/ChatGPT review; no P06. This authorization supersedes the earlier P05 stop gate for this isolated work only.


## Latest P0.5 review gate — 2026-11-28

P05 v001 continuous26s/native16fps benchmark rendered. Local diagnostic verdict: FAILED interaction. Partner reaction adds a human/gift; largest-component extraction replaces Pip with the intruder at f297(18.5625s). Pot tracking follows a costume strap; exact placement misses by44px. Destination root proxies land within1.3px; these metrics do not validate acting. P04 appearance remains accepted experimental baseline. No production integration. STOP for human/ChatGPT review before P05 revision or P06. Report: `docs/reports/2026-11-28_LOV_P05_v001_REPORT.md`; archive: `benchmarks/2026-11-28_P05_v001/`; contract: `docs/P05_PERFORMANCE_CONTRACT.md`. Historical gate entries below are superseded by this gate.


## Current P0.5 authorization — 2026-11-28

Read `docs/STUDIO_VISION.md`. Human accepted P0.4 as the experimental appearance baseline only and authorized P0.5 Controlled Character Performance. Preserve P0.4 reproducibility. P0.5 is isolated; no production integration, lip-sync,3D or new model downloads. Stop after P0.5 for human and ChatGPT review before P0.6.


## Current P0.4 gate — 2026-11-28

The user supplied independent P0.3 review (overall6.5/10, unresolved color/lighting/identity/grounding/prop/interaction defects) and explicitly authorized P0.4 appearance processing on the exact same30s sequence. P0.4 is complete and uploaded; STOP pending human and ChatGPT review. No production integration or new motion/model generation. See `docs/reports/2026-11-28_LOV_P04_v001_REPORT.md`, `docs/P04_APPEARANCE_CONTRACT.md`, and `docs/DEVELOPMENT_INDEX.md`. Same480frames/native16fps,0px trajectory change; lower sampled appearance variation but15/27material seam jumps regress; anatomy/prop/gaze/foot dynamics/staging unresolved. 27software tests pass; artistic quality UNAPPROVED. Older gate entries describe history and are superseded by this current state.


## Current P0.3 gate — 2026-11-28

P0.2 was provisionally accepted; P0.3 isolated30s stress test is complete and uploaded. STOP pending human and ChatGPT review. No production integration or lip-sync work. Report: `docs/reports/2026-11-28_LOV_P03_v001_REPORT.md`; index: `docs/DEVELOPMENT_INDEX.md`; local media: `benchmarks/2026-11-28_P03_v001/`. Native16fps,480frames;21tests pass. Carry travel, pot size during setdown, reciprocal gaze and stride/contact dynamics remain unresolved. Software tests are diagnostic only. Historical older gate entries below/above are superseded by this current state, not erased.


> **Mandatory completion workflow:** Every task must follow [AGENTS.md §6](AGENTS.md#6-mandatory-engineering-reporting-and-google-drive-upload-protocol), including after context resets. Read [the chronological development index](docs/DEVELOPMENT_INDEX.md) and [Drive locations](docs/DRIVE_LOCATIONS.json) before producing or uploading results.

## 1. What LOV Studio Is
LOV Animation Studio (`/home/viki/.gemini/antigravity/scratch/lov_animation_studio`) is a local, autonomous, studio-quality **2D animation engine** targeting hand-painted feature-film aesthetics (Cartoon Saloon / Studio Ghibli / Hilda / Oswald). The human provides creative direction and quality approval; local AI models (`gemma4:26b`, `Z-Image-Turbo`, `BiRefNet`, `Depth-Anything-V2`, `Wan 2.2`, `Orpheus 3B`) handle production.

## 2. What Has Been Achieved
- **Engine 1 (Character Art — APPROVED):** `Z-Image-Turbo` + `BiRefNet` + Vision QA refinement produces feature-film painted RGBA characters (`Pip the Luminary`, `Barnaby Bramble`).
- **Engine 2 (Environment Art — APPROVED):** `Z-Image-Turbo` + `Depth-Anything-V2` produces lush 1080p painted backgrounds decomposed into 3 true 2.5D parallax layers (`The Whispering Willow Grove`).
- **Engine 3 (Wan 2.2 Direct I2V Character Motion — QUALITY BASELINE):** Proven across 5 isolated tests (Walk, Turn, Jump, Object Pickup, Emotional Acting) with genuine anatomical rotation, crouch/leap, and identity preservation (`~100s`/clip, `14.5 GB` VRAM).
- **Reusable Transparent Motion Cache + Motion Graph (`motion_graph.py`):** Extracted 7 cached RGBA motion clips (Barnaby walk/turn/jump/emotion + auto-generated `barnaby_side_profile_to_front_3q` transition bridge + Pip offer/hop) and rendered a 10s scene (`31.95s` CPU) + a differently directed 10s scene with **`0.0s` diffusion** (`36.71s` CPU).
- **Audio Stack (Engines 5–7):** `Orpheus 3B` expressive voices (`<chuckle>`, `<gasp>`, `<laugh>`), original 48kHz stereo music synthesis, procedural Foley/ambience, and `-16 LUFS` 4-stem export.
- **Wan 2.2 S2V (`Q4_K_M` + `Wav2Vec2`):** Downloaded, verified working in `14.47 GB` VRAM (`516.8s` for 4s), with strong gouache texture preservation.

## 3. What Is Currently Broken (P0 Blockers)
1. **CRITICAL — Visible Character Motion Jitter & Stuttering (UNAPPROVED):** Human visual review of the Motion Graph 10s benchmark confirmed that cached character animation is **visibly jittery and stuttering**. Root causes to investigate immediately:
   - `Wan 2.2` generates natively at **`16 fps`**, which is currently FFmpeg-duplicated (`-r 24`) into uneven `1-2-1-2` frame holds before BiRefNet extraction!
   - Per-frame bounding-box cropping + foot-anchor re-centering in `scripts/extract_motion_assets.py` introduces sub-pixel/pixel anchor wobble when the character's silhouette changes (e.g., paws/ears/fur tips).
   - Fixed linear `x` velocity in `motion_graph_compositor.html` vs organic stride velocity in the underlying Wan walk clip creates micro-slippage.
2. **Wan 2.2 S2V Conservative Lip-Sync on Non-Human Cartoon Snout:** `Wan2.2-S2V` ran cleanly (`r = +0.116` vs `-0.008` for I2V), but Barnaby's mouth remained too subtle/closed on most frames and took `8.6 min` per 4s clip.

## 4. Which Files Codex Must Read First
1. [`AGENTS.md`](AGENTS.md) — rules, venv paths, hardware constraints.
2. [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) — prioritised defects & root-cause hypotheses.
3. [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md) — exact engineering plan to fix motion jitter first.
4. [`CODEX_HANDOFF.md`](CODEX_HANDOFF.md) — complete system & history reference.
5. [`docs/BENCHMARK_REGISTRY.md`](docs/BENCHMARK_REGISTRY.md) — all measured numbers & Google Drive links.

## 5. Exact Commands to Reproduce Latest Benchmarks
```bash
cd /home/viki/.gemini/antigravity/scratch/lov_animation_studio

# 1. Verify environment & unit smoke tests (0.25s)
PYTHONPATH=src "/home/viki/Projects/youtube content/.venv/bin/pytest" -v tests/test_contracts_and_compiler.py

# 2. Re-render Motion Graph 10s V1 + Zero-Diffusion V2 (uses cached transition, 0s diffusion!)
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_motion_graph_benchmark.py

# 3. Re-run Isolated 4s Wan 2.2 S2V Audio-Conditioned Close-Up (~8.6 min GPU)
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_wan_s2v_benchmark.py
```

## 6. How to Resume Unfinished Tasks
- **Zero unfinished tasks or downloads.** Both Track 1 (Motion Graph) and Track 2 (`Wan 2.2 S2V`) completed cleanly (`docs/SESSION_STATE.json`). All cached assets in `/home/viki/.gemini/antigravity/scratch/output/` and all checkpoints in `/home/viki/.gemini/antigravity/scratch/yt_autopilot/ComfyUI/models/` are intact.

## 7. Recommended Next Engineering Task
**P0: Eliminate Motion Jitter & Stuttering in Cached Transparent Assets (Controlled A/B Test on Barnaby Walk + Motion Graph 10s):**
1. Extract raw `16 fps` native Wan frames directly (NO `-r 24` frame duplication!), and test **optical-flow frame interpolation (RIFE or FFmpeg `minterpolate` / `24fps` native Wan or `16fps→24fps` smooth optical flow)** vs `16fps` native cadence.
2. Replace per-frame bounding-box cropping in `scripts/extract_motion_assets.py` with **fixed-canvas full-frame RGBA extraction + Savitzky-Golay / EMA-smoothed root trajectory** so the character's internal pixel registration stays 100% locked to the original Wan video!
3. Compare before-vs-after side-by-side (`jitter_fix_comparison.mp4`) and upload to Google Drive for **human visual approval**.

## 8. Decisions Requiring Human Approval
- Approving the jitter-fixed reusable cached-asset motion quality before integrating the Motion Graph into the main production pipeline.
- Deciding whether to pursue `Wan2.2-S2V` tuning (e.g., 4-step S2V distillation LoRA + stronger audio guidance / `WanInfiniteTalkToVideo`) or an alternative cartoon lip-sync strategy for talking close-ups.
- Any remote Git push or YouTube publishing (strictly forbidden without explicit human approval).
