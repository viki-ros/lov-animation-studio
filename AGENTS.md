## Production-readiness commissioning — 2026-11-30

Owner explicitly requested standalone LOV production readiness before YTA integration. Renewed asset/readiness engineering is authorized; historical P052 failures and P04 appearance acceptance remain unchanged. Stage 1 audits/defines reviewed layered assets; no artistic approval, P06, lip-sync, downloads or integration implied. Current work: `docs/PAINTED_REFERENCE_PACK.md` and `docs/reports/2026-11-30_LOV_READINESS_v001_REPORT.md`.

# AGENTS.md — LOV Animation Studio (OpenAI Codex Instructions)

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


> **START HERE:** Read [`CODEX_START_HERE.md`](CODEX_START_HERE.md) first, then [`CODEX_HANDOFF.md`](CODEX_HANDOFF.md) and [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).

> **EVERY SESSION, INCLUDING CONTEXT RESETS:** Section 6 is mandatory. A development task is not complete until its report, deliverables, verified Drive links and chronological index are recorded.

## 1. Mission & Engineering Philosophy
- **Confirmed production vision:** [docs/STUDIO_VISION.md](docs/STUDIO_VISION.md): LOV Originals are complete8m50s(530s) original episodes with recurring characters/persistent worlds; YTA Shorts will consume LOV through a separate adapter. Keep the engine independent of both pipelines. Human creative direction and final approval remain mandatory.
- **LOV Animation Studio** is a standalone, local, autonomous **2D animation production engine** where the human is the Writer, Executive Producer, and Creative Director, and AI handles production.
- **Quality first. Duration and speed later.** Even a 10-second clip is sufficient validation if character art, environments, motion, lip-sync, voice, music, and sound design are genuinely `≥ 8/10` on **human visual review**.
- **Keep LOV Animation Studio strictly separate** from `/home/viki/.gemini/antigravity/scratch/yt_autopilot` (only shared read-only resources are ComfyUI models/venvs and the Google Drive upload client).
- **Never upload or publish to YouTube** without explicit human approval.

## 2. CRITICAL CURRENT STATUS (DO NOT IGNORE)
- **Motion Graph & Wan 2.2 S2V benchmarks are BOTH complete** (zero running jobs or pending downloads; see [`docs/SESSION_STATE.json`](docs/SESSION_STATE.json)).
- **CRITICAL HUMAN FEEDBACK:** Character animation in the Motion Graph reusable-asset benchmark remains **visibly jittery and stuttering**. Despite successful asset reuse and improved consistency, **motion quality has NOT received human approval. Do NOT mark character animation as solved.**
- **Wan 2.2 S2V (`Q4_K_M` + `Wav2Vec2`)** ran cleanly in `14.47 GB` VRAM (`516.8s` for 4s) with excellent gouache texture preservation, but mouth articulation on Barnaby's non-human cartoon snout was overly conservative (`r = +0.116`).
- **Immediate P0 Priority:** Diagnose and eliminate the visible motion jitter/stuttering in the cached transparent motion asset pipeline (`16fps` native Wan generation → `24fps` duplicate-frame cadence, per-frame BiRefNet bounding-box/foot-anchor jitter, and root-velocity mismatch) using controlled side-by-side comparisons before expanding the architecture.

## 3. Repository Structure & Key Entry Points
- `src/lov_anim/` — Core studio schemas (`schemas.py`), SQLite persistence (`store.py`), Gemma director (`director.py`), Wan 2.2 backend (`wan22_backend.py`), Z-Image/BiRefNet factory (`painted_assets.py`), QA (`vision_qa.py`, `identity_qa.py`), color grading (`color_grade.py`).
- `src/lov_anim/engines/` — Active specialist engines:
  - `character_art.py` (Engine 1 — Z-Image-Turbo + BiRefNet + Vision QA loop; **APPROVED**)
  - `environment_art.py` (Engine 2 — Z-Image-Turbo + Depth-Anything-V2 3-plane parallax; **APPROVED**)
  - `motion_graph.py` (Motion Graph & Transition Compiler — **PROVISIONAL, P0 jitter fix needed**)
  - `semantic_rig.py`, `character_animation.py` (**FROZEN FALLBACK** — do not delete)
  - `facial_performance.py`, `voice_engine.py`, `music_engine.py`, `sound_design.py`
- `runtime/` — Deterministic Playwright/Canvas2D compositors (`motion_graph_compositor.html` + `render_motion_graph.mjs`, plus frozen V3/V4/organic fallbacks).
- `scripts/` — Isolated GPU workers (`painted_factory_worker.py`, `depth_layer_worker.py`, `extract_motion_assets.py`) and benchmark runners (`run_motion_graph_benchmark.py`, `run_wan_s2v_benchmark.py`, `run_char_anim_benchmark.py`, `run_wan_control_benchmark.py`).
- `docs/` — Single-source-of-truth technical registries (`ARCHITECTURE.md`, `EXPERIMENT_HISTORY.md`, `BENCHMARK_REGISTRY.md`, `KNOWN_ISSUES.md`, `NEXT_STEPS.md`, `ENVIRONMENT.md`, `MODEL_REGISTRY.json`, `ASSET_REGISTRY.json`, `SESSION_STATE.json`).

## 4. Environments & Execution Commands
This machine uses **three separate Python virtual environments** + **Node.js v24.18.0**:
1. **Main Orchestrator & Audio/CPU venv:** `"/home/viki/Projects/youtube content/.venv/bin/python"` (Python 3.12.3 — pydantic, pillow, numpy, scipy, opencv, faster-whisper, pytest).
2. **GPU Diffusion / Vision / ComfyUI venv:** `"/home/viki/.gemini/antigravity/scratch/yt_autopilot/.studio_ai_venv/bin/python"` (Python 3.12.9 — torch 2.15.0+cu132, diffusers 0.43.0, transformers 5.23.0, ComfyUI).
3. **Orpheus 3B TTS venv:** `"/home/viki/.gemini/antigravity/scratch/yt_autopilot/.qwen_tts_venv/bin/python"` (Python 3.12.9 — torch, transformers 4.57.3, Orpheus 3B).

```bash
# Run unit smoke tests (verified: 3 passed in 0.25s)
cd /home/viki/.gemini/antigravity/scratch/lov_animation_studio
PYTHONPATH=src "/home/viki/Projects/youtube content/.venv/bin/pytest" -v tests/test_contracts_and_compiler.py

# Re-run Track 1 Motion Graph 10s Benchmark (0s diffusion once transition is cached)
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_motion_graph_benchmark.py

# Re-run Track 2 Isolated 4s Wan 2.2 S2V Benchmark
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_wan_s2v_benchmark.py
```

## 5. Hardware Constraints & Non-Negotiables
- **GPU:** NVIDIA RTX 5000 Ada Generation Laptop GPU (`16,376 MiB` VRAM), **RAM:** `62 GiB`, **Disk:** `~216 GB` free.
- **Strict GPU Hygiene:** Always call `lov_anim.director.unload_gemma()` before loading `Z-Image-Turbo`, `BiRefNet`, `Wan 2.2`, or `Orpheus 3B` (peak Wan VRAM is `~14.5 GB`).
- **Playwright Chrome:** Always launch with `executablePath: "/usr/bin/google-chrome"` and `cwd=runtime/`.
- **Architectural Non-Negotiables:**
  1. **2D animation ONLY** — do NOT return to 3D / Blender / TRELLIS.2 character pipelines.
  2. **Zero story-specific or character-specific hardcoding** in engine modules.
  3. **Automated QA scores are NOT proof of artistic quality** — always visually inspect rendered frames and require human review before declaring success.
  4. **Do not delete existing working implementations** (keep mesh/vector/3D fallbacks frozen/archived).
  5. **Do not repeat rejected experiments** (see [`docs/EXPERIMENT_HISTORY.md`](docs/EXPERIMENT_HISTORY.md)) without a concrete new hypothesis.


## 6. Mandatory Engineering Reporting and Google Drive Upload Protocol

This protocol applies after **every completed development task, experiment or benchmark**, including documentation/process changes, and persists across future sessions and context resets. Read this section and `docs/DEVELOPMENT_INDEX.md` on takeover. Preserve existing safety rules and designated human review gates.

### Engineering report required for completion

Write a detailed, standalone Markdown report sufficient for **ChatGPT, the project's independent technical reviewer and creative advisor**, to evaluate the engineering decisions without access to the local Codex conversation. Include:

1. Objective, hypothesis, scope, baseline and current human feedback.
2. Implementation changes and affected files; exact commands/configuration, source/asset versions, Git revision or diff and environment details needed to reproduce the result.
3. Before/after comparisons with matching conditions, sampling/measurement definitions, confounds and visual inspection notes.
4. Measured performance, rendering time, total wall time and peak VRAM, with units and measurement method/sampling interval. Capture these during new runs. If a value was not measured, explicitly write **not measured**, explain why, and distinguish estimates or observed samples from a true measured peak. Never invent or infer a peak from a later idle reading. Use **not applicable** for tasks without rendering/GPU work.
5. Test commands, results and failures; separate software correctness from perceptual quality.
6. Known limitations, unresolved defects and regressions, including failed/rejected hypotheses.
7. Recommended next steps and the exact next human decision required.
8. Explicit human approval status (`UNAPPROVED`, `APPROVED`, or `REJECTED`), who gave it and scope/evidence when available. Automated QA and a local agent's inspection never grant human approval.

### Deliverables, local archive and versioning

- Designated report directory: `docs/reports/` inside this repository.
- Designated benchmark archive: `benchmarks/YYYY-MM-DD_<task>_vNNN/` inside this repository. Keep actual local copies of final videos, before/after videos, visual audit sheets, relevant diagnostic plots, metrics, logs and a manifest, not only external scratch links. Large generated media may remain Git-ignored; do not commit binaries or models merely to satisfy local retention.
- Use clearly versioned names, for example `YYYY-MM-DD_LOV_P02_v001_REPORT.md` and `YYYY-MM-DD_LOV_P02_v001_candidate_UNAPPROVED_1080p16.mp4`. Preserve earlier versions and frozen fallbacks. Never replace a rejected baseline with its candidate.
- Maintain `docs/DEVELOPMENT_INDEX.md` as the chronological development/benchmark index, oldest first, with date, task/version, objective, verdict, local paths, measurement summary and **all verified Drive links**. Keep existing `docs/BENCHMARK_REGISTRY.md` history; link it rather than erasing or inventing unreviewed historical entries.
- Record source hashes and uploaded file IDs/URLs/parents/sizes in the benchmark manifest. Update `docs/SESSION_STATE.json` with report/index paths, upload state and the human review gate so resumption does not depend on chat memory.

### Google Drive publication and verification

- Dedicated root folder: **LOV Studio Development**. Its verified ID and URL are recorded in `docs/DRIVE_LOCATIONS.json`; reuse it after resets rather than creating duplicates. Keep LOV separate from YTA publishing folders.
- Use the category IDs in `docs/DRIVE_LOCATIONS.json`: `01_Current_Human_Review`, `02_Benchmark_Archive`, `03_Project_Docs_and_Handoffs`, and `04_Engineering_and_Process`. Keep the root guide/index easy to find; see `docs/DRIVE_GUIDE.md`.
- Group each task/version's report and relevant deliverables in a dated version subfolder. Upload the Markdown report **alongside** final rendered videos, before/after comparisons, visual audit sheets and relevant diagnostic plots/metrics. For code-only tasks, report/tests/diff or relevant diagnostics are sufficient; do not create unnecessary renders.
- Keep a chronological `LOV_DEVELOPMENT_INDEX.md` in the dedicated Drive root, synchronized with the local index. Reuse/update its recorded file ID rather than creating duplicate indexes.
- Use the connected Drive tools where available. Before moving existing files, read their metadata; preserve their file IDs and links and remove only verified source parents. Do not alter sharing settings unless authorized.
- Verify every upload/update by reading Drive metadata: correct file ID/name, nonzero size for files, MIME type and expected parent folder. Compare reported size to the local file where available; keep checksum evidence when supported. A tool call being accepted is not proof of upload completion.
- Return direct verified Google Drive links for **every uploaded deliverable** in the completion response, either individually or in a clearly linked exhaustive deliverable index. Include the principal report/video links directly. Do not claim completion when uploads or verification fail; retain local files and report the exact pending state.

### Human review gates

- Automated QA is diagnostic only. Passing pytest, Ruff, render checks or numerical metrics does **not** validate artistic quality. Keep this distinction explicit in reports, indexes and user responses.
- Stop at designated human review gates and do not begin the next development phase, production integration, architecture expansion or full-cartoon production without the required human approval. Report/upload work for the completed phase does not itself authorize another phase.
- YouTube publication remains forbidden without explicit human approval. Uploading review artifacts to Drive never constitutes publishing approval.
