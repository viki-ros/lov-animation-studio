# LOV Animation Studio — Prioritised Technical Issue Register

## Latest P0.5.2 review gate — 2026-11-28

P052 control-first investigation and three isolated 4.5s/native16fps tests are complete. **STOP for human owner and ChatGPT review.** Visual feasibility was not demonstrated: shoulder gaps, mesh folds, closed-paw grasp and faulty eyelid reconstruction remain. Exact socket offsets do not validate contact. A has2unreachable retraction frames; independent pot template observations fail under occlusion. P04 remains accepted experimental appearance baseline; P05 rejected and P051 interaction criteria unmet. No full scene/P06/production integration/lip-sync/3D/new downloads/manual frame repair. An installed S2V control-video probe failed during VAE encoding with another Ollama model occupying VRAM; result is inconclusive, not proof of hardware incompatibility. No retry or other-job termination. Proposed hybrid requires reviewed layered reference art first; compiler annotations are agent-authored and unreviewed.45tests pass, new code Ruff clean,79baseline/source hashes unchanged. Report: `docs/reports/2026-11-28_LOV_P052_v001_REPORT.md`; architecture: `docs/P052_CONTROL_FIRST_ARCHITECTURE.md`; archive: `benchmarks/2026-11-28_P052_v001/`. Historical gates below are preserved and superseded.


## Latest P0.5.1 review gate — 2026-11-28

P051 isolated A/B/C experiments complete; **STOP for human owner and ChatGPT review**. P05 remains human REJECTED; P04 remains accepted experimental appearance baseline only. Full26s scene was NOT rebuilt: semantic hand/contact control and convincing reciprocal gaze failed feasibility. A rejects both known human/gift and duplicate-Pip negatives, but defers4/5content-clear clips;407frames feature-screened,171semantic-reviewed, no library admissions. B0/10independent contacts; hand disagreement16–51worldpx, object execution blocked. C reuses3.0625s single-character body; subtle local facial trial, true gaze unmeasured.40tests pass; no artistic approval. No new model/download/diffusion/manual frame repair/production changes/lip-sync/P06. Report: `docs/reports/2026-11-28_LOV_P051_v001_REPORT.md`; contract: `docs/P051_CONSTRAINED_PERFORMANCE_CONTRACT.md`; archive: `benchmarks/2026-11-28_P051_v001/`. Human decision required on independent semantic annotation/model-evaluation path. Historical gates below are superseded, retained as history.


## Latest P0.5 review gate — 2026-11-28

P05 v001 continuous26s/native16fps benchmark rendered. Local diagnostic verdict: FAILED interaction. Partner reaction adds a human/gift; largest-component extraction replaces Pip with the intruder at f297(18.5625s). Pot tracking follows a costume strap; exact placement misses by44px. Destination root proxies land within1.3px; these metrics do not validate acting. P04 appearance remains accepted experimental baseline. No production integration. STOP for human/ChatGPT review before P05 revision or P06. Report: `docs/reports/2026-11-28_LOV_P05_v001_REPORT.md`; archive: `benchmarks/2026-11-28_P05_v001/`; contract: `docs/P05_PERFORMANCE_CONTRACT.md`. Historical gate entries below are superseded by this gate.


> Clearly separates **Confirmed Defects** (observed directly in human visual review or telemetry) from **Suspected Root Causes** (to be tested via controlled experiments).

## P0 — CRITICAL BLOCKER (Must Solve Before Expanding Architecture)

### Issue 1: Visible Character Motion Jitter & Stuttering in Cached Transparent Motion Assets
- **Status:** **CONFIRMED DEFECT (Human Visual Review — Motion Graph 10s Benchmark NOT APPROVED).**
- **Symptom:** Characters in `mg_bench_10s_v1.mp4` and `mg_bench_10s_v2_zero_diff.mp4` visibly jitter, micro-hop, and stutter compared to raw Direct Wan 2.2 clips.
- **Suspected Root Causes (ranked by likelihood):**
  1. **Uneven `16 fps → 24 fps` Frame-Duplication Cadence Judder (HIGH):** `Wan 2.2` natively outputs `16 fps` (`57` frames). `_run_wan_job()` currently converts `16 fps` to `24 fps` via FFmpeg `-r 24` (nearest-frame duplication `A, A, B, C, C, D`), creating a rhythmic `1-2-1-2` stutter. Then `motion_graph_compositor.html` plays back those duplicated frames at `speed=1.15–1.25` with `Math.floor(...)`, compounding the uneven frame holds!
  2. **Per-Frame Bounding-Box Re-Cropping & Foot-Anchor Wobble (HIGH):** In `scripts/extract_motion_assets.py`, every frame independently computes `(x0, y0, x1, y1)` and `fx = median(xs[bot_mask])` from the BiRefNet silhouette, then pastes the cropped sprite into a `440×440` tile. Any 2–5px fluctuation in BiRefNet's mask at the toes, apron hem, or wing tips shifts the entire character body by 2–5px frame-to-frame (classic anchor jitter!).
  3. **Linear Root Velocity vs Organic Stride Velocity (MEDIUM):** `motion_graph_compositor.html` moves `x = lerp(x_start, x_end, u)` linearly during `barnaby_walk`, while Wan's native walk has natural acceleration/deceleration per step, causing subtle foot-plant slippage.
  4. **2-Frame Seam Snap at Action Boundaries (LOW-MEDIUM):** Even between `front_3q → front_3q` clips, slight differences in breathing posture or scale (`char_ref_h` computed independently per clip!) can cause a 1-frame scale/position pop at transition boundaries.

---

## P1 — HIGH PRIORITY

### Issue 2: Conservative Audio-Conditioned Lip-Sync on Non-Human Cartoon Characters (`Wan 2.2 S2V`)
- **Status:** **CONFIRMED (Measured Telemetry + Visual Audit).**
- **Symptom:** `Wan2.2-S2V-14B-Q4_K_M` + `Wav2Vec2` ran cleanly on 16 GB VRAM (`14,469 MB` peak) and preserved Barnaby's gouache texture cleanly, with `r = +0.116` (vs `-0.008` text-only I2V) and an authentic rounded `"O"` at `t=2.7s`, **but** mouth amplitude remained overly closed/subtle on most frames and took `516.75s` (`8.6 min`) for 4 seconds.
- **Suspected Root Causes:**
  1. `Wan2.2-S2V` training distribution is predominantly human faces; stylized non-human snouts with painted closed-smile ink lines resist opening at `CFG 4.5` / `14` steps.
  2. No 4-step S2V distillation LoRA was applied (unlike I2V's 4-step Lightx2v LoRAs).

### Issue 3: Hand-to-Prop Contact Realism in Cached Asset Composition
- **Status:** **CONFIRMED (Visual Comparison: Direct Wan vs Cached Scene A).**
- **Symptom:** Hand-socket prop attachment tracks character hand zones cleanly, but cannot physically wrap painted fingers around a 3D-rotated prop like Direct Wan (`test2_two_char_handoff.mp4`).
- **Mitigation:** Architectural hybrid — use cached assets for 90% of programmable staging/movement, and route bespoke close-up hand-on-prop contact shots selectively to Direct Wan.

---

## P2 — MEDIUM PRIORITY

### Issue 4: 16 GB VRAM Headroom & Model Swapping
- **Status:** **CONFIRMED CONSTRAINT.**
- **Details:** Both `Wan2.2-I2V-A14B` (`14.55 GB` peak) and `Wan2.2-S2V-14B-Q4_K_M` (`14.47 GB` peak) sit within `~1.8 GB` of our `16,376 MiB` GPU ceiling. Ollama (`gemma4:26b`) MUST be unloaded (`unload_gemma()`) before launching ComfyUI, Z-Image, BiRefNet, or Orpheus 3B.

### Issue 5: Generalisation to Unseen Characters & Worlds
- **Status:** **OPEN QUESTION (Not Yet Tested on Motion Graph).**
- **Details:** Engines 1 & 2 already generalize with zero hardcoding; the Motion Graph (`motion_graph.py`) has so far been validated on Barnaby + Pip in *The Whispering Willow Grove*. After P0 jitter is resolved, it must be validated on 2 completely new Gemma-invented characters in a new environment with zero hardcoded coordinates or hand-socket offsets.

## P0 candidate update — 2026-11-28

Fixed-union registration and exact-speed RGB optical-flow retiming are implemented and a controlled comparison is [ready for human review](https://drive.google.com/file/d/1rv-IcO0OF1x7dT7wxATRRzisTwfxC9Ba/view). Baseline assets/video remain intact. This does **not** close the confirmed jitter issue: optical-flow disocclusions, generated pose seams and perceived foot contact still require human visual approval. No new diffusion or architecture expansion was performed.


## Current P0.3 gate — 2026-11-28

P0.2 was provisionally accepted; P0.3 isolated30s stress test is complete and uploaded. STOP pending human and ChatGPT review. No production integration or lip-sync work. Report: `docs/reports/2026-11-28_LOV_P03_v001_REPORT.md`; index: `docs/DEVELOPMENT_INDEX.md`; local media: `benchmarks/2026-11-28_P03_v001/`. Native16fps,480frames;21tests pass. Carry travel, pot size during setdown, reciprocal gaze and stride/contact dynamics remain unresolved. Software tests are diagnostic only. Historical older gate entries below/above are superseded by this current state, not erased.


## Current P0.4 gate — 2026-11-28

The user supplied independent P0.3 review (overall6.5/10, unresolved color/lighting/identity/grounding/prop/interaction defects) and explicitly authorized P0.4 appearance processing on the exact same30s sequence. P0.4 is complete and uploaded; STOP pending human and ChatGPT review. No production integration or new motion/model generation. See `docs/reports/2026-11-28_LOV_P04_v001_REPORT.md`, `docs/P04_APPEARANCE_CONTRACT.md`, and `docs/DEVELOPMENT_INDEX.md`. Same480frames/native16fps,0px trajectory change; lower sampled appearance variation but15/27material seam jumps regress; anatomy/prop/gaze/foot dynamics/staging unresolved. 27software tests pass; artistic quality UNAPPROVED. Older gate entries describe history and are superseded by this current state.
