# CODEX_HANDOFF.md — LOV Animation Studio Master Engineering Handoff

**Repository:** `/home/viki/.gemini/antigravity/scratch/lov_animation_studio`
**External Outputs & Caches:** `/home/viki/.gemini/antigravity/scratch/output/`
**Handoff Timestamp:** `2026-11-28T11:45+05:30`
**Status:** All active benchmarks completed cleanly; **Character Motion Quality is UNAPPROVED (P0 jitter/stuttering defect)** — see Section F & [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).

---

## A. Project Vision
LOV Animation Studio is a standalone, local, autonomous **2D animation production engine**.
- **Creative Model:** The human acts as Writer, Executive Producer, and Creative Director; local AI handles production with zero manual rigging or story-specific hardcoding.
- **Immediate Objective:** Achieve **genuinely studio-quality (`≥ 8/10` on human review)** 2D character art, hand-painted environments, fluid character motion, accurate audio-conditioned lip-sync, expressive voices, original music, Foley/sound design, and cinematic compositing — even in a 10–15 second benchmark — **before** scaling to long-form episodes.
- **Strict Separation:** Keep `lov_animation_studio` completely separate from `/home/viki/.gemini/antigravity/scratch/yt_autopilot` (YouTube Shorts pipeline). Only share read-only ComfyUI model weights/venvs and the Google Drive upload client (`yt_autopilot.clients.gdrive.upload_to_drive`).

---

## B. Architecture & Engineering History (Summary — Full Details in [`docs/EXPERIMENT_HISTORY.md`](docs/EXPERIMENT_HISTORY.md))
Ten major animation architectures were implemented and empirically benchmarked. **Do NOT repeat rejected approaches without a justified new hypothesis:**
1. **Procedural Vector / Phase A (`runtime/engine.js`)** — Retained as legacy baseline; visually too geometric/rigid.
2. **Segmented PNG Cutout Puppets (`painted_assets.py`, Phase B–B.5)** — High painted texture quality, but characters moved like flat paper cutouts.
3. **Experimental 3D Volumetric & TRELLIS.2 (`volumetric_factory.py`, `trellis2_backend.py`, Phases B.6–B.8)** — **REJECTED & ARCHIVED.** Primitive plastic look (B.6) and concrete-sculpture artifacts (B.7–B.8). Human explicitly ruled out 3D.
4. **Organic Bézier 2D Vector (`organic_vector_engine.html`, `organic_vector_v2.html`)** — Fast (`17.3 FPS`, `0 MB` VRAM) and zero-hardcoding, but too visually simple compared to hand-painted feature animation.
5. **Live2D-Style 2D Deformable Mesh (`cinematic_compositor_v3.html`)** — Preserved gorgeous `Z-Image-Turbo` painted art (`9/10` character & background art), but global mesh warp felt floaty (`6/10` motion).
6. **Autonomous Semantic Hierarchical Rig (`semantic_rig.py` + `cinematic_compositor_v4.html`)** — **FROZEN AS FALLBACK (do not delete).** Added independent limbs/wings, local head jaw/cheek/brow mesh, and `faster-whisper` phoneme alignment, but still looked like a moving sticker in full-body motion.
7. **Generative Key Poses + `WanFirstLastFrameToVideo` (Approach B)** — **REJECTED for general animation.** `Z-Image-Turbo` Img2Img key poses caused severe identity drift and took `2×` longer (`192.8s`). (Retained strictly for short `29f` pose-to-pose transition bridges where start & end images are already exact character frames!)
8. **Direct `Wan 2.2` I2V (`wan22_backend.py`, Approach C)** — **QUALITY BASELINE (`9.0–9.5/10` visual motion).** Passed all 5 isolated tests (Walk, Turn, Jump, Object Pickup, Emotional Acting) and 3 of 4 control tests (Background Preservation, Two-Character Lantern Handoff, 3-Cut Cross-Shot Continuity). Not adopted as primary full-scene engine due to lack of deterministic programmability and `~100s`/3.5s compute cost.
9. **Reusable Transparent RGBA Motion Assets + Motion Graph (`extract_motion_assets.py`, `motion_graph.py`, `motion_graph_compositor.html`)** — **PROVISIONALLY APPROVED ARCHITECTURE, P0 JITTER DEFECT UNRESOLVED.** Reuses cached Wan studio clips extracted via BiRefNet in a deterministic 1080p zero-diffusion runtime (`31.95s` V1, `36.71s` V2 zero-diffusion).
10. **Audio-Conditioned `Wan 2.2 S2V` (`run_wan_s2v_benchmark.py`)** — **VERIFIED FEASIBLE ON 16 GB VRAM (`14.47 GB`), CONSERVATIVE LIP-SYNC.** Preserved Barnaby's gouache texture cleanly, improved audio correlation (`r = +0.116` vs `-0.008`), but mouth movement was too subtle and slow (`516.8s` for 4s).

---

## C. Current Production Architecture (Summary — Full Diagrams & Interfaces in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md))
- **Director & 5 Data Contracts:** `src/lov_anim/director.py` (`gemma4:26b` via Ollama, `"think": False`), `schemas.py` (`WorldSpec`, `AssetSpec`, `RigSpec`, `ShotSpec`, `EpisodeSpec`), `store.py` (SQLite).
- **Engine 1 — Character Art (`src/lov_anim/engines/character_art.py`):** **Implemented & Approved.** `Z-Image-Turbo` + `BiRefNet` + alpha decontamination + autonomous Vision QA loop (`≥ 8.0/10`) + facial landmark/color sampling.
- **Engine 2 — Environment Art (`src/lov_anim/engines/environment_art.py`):** **Implemented & Approved.** `Z-Image-Turbo` (`1344×768 → 1920×1080`) + `Depth-Anything-V2-Small-hf` 3-plane 2.5D parallax decomposition + lighting extraction.
- **Engine 3 — Motion Cache & Motion Graph (`scripts/extract_motion_assets.py`, `src/lov_anim/engines/motion_graph.py`):** **Implemented (Provisional — P0 jitter fix required).** Canonical pose graph, demand-driven `WanFirstLastFrameToVideo` transition synthesis, root-velocity matching, hand-socket tracking.
- **Engine 4 — Facial Performance (`src/lov_anim/engines/facial_performance.py` + `scripts/run_wan_s2v_benchmark.py`):** **Experimental / Open.** `faster-whisper-base.en` phoneme alignment works for frozen rig fallback; `Wan 2.2 S2V` works on 16 GB VRAM but needs tuning for stylized non-human cartoon snouts.
- **Engine 5 — Cartoon Voice (`src/lov_anim/engines/voice_engine.py`):** **Implemented.** `Orpheus 3B` multi-voice (`leo`, `jess`, `tara`, `mia`, `dan`, `zac`, `zoe`) + nonverbal tags (`<laugh>`, `<chuckle>`, `<gasp>`, `<sigh>`).
- **Engine 6 — Music (`src/lov_anim/engines/music_engine.py`):** **Implemented.** Deterministic 48kHz stereo celesta/Karplus-Strong harp/flute/bass + hall reverb + beat-synced accents.
- **Engine 7 — Sound Design (`src/lov_anim/engines/sound_design.py`):** **Implemented.** Procedural ambience + synced Foley/cartoon SFX + sidechain-ducked `-16 LUFS` stereo master + 4 separate stem exports.
- **Cinematic Compositor (`runtime/motion_graph_compositor.html` + `render_motion_graph.mjs`):** **Implemented.** 1080p Playwright/Canvas2D + FFmpeg `image2pipe` (`libx264 -crf 16`), 2.5D parallax, foreground occlusion, environmental colour matching, dynamic contact shadows.

---

## D. Environment Reproduction (Full Setup in [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) & [`docs/MODEL_REGISTRY.json`](docs/MODEL_REGISTRY.json))
- **Host:** Ubuntu Linux `6.8.0-136-generic` (`x86_64`), **NVIDIA RTX 5000 Ada Laptop GPU (`16,376 MiB` VRAM, Driver `595.99.02`, CUDA `13.2`)**, `62 GiB` RAM, `216 GB` free NVMe.
- **3 Python Venvs + Node v24.18.0 + FFmpeg 6.1.1 + Ollama (`gemma4:26b`):** Exact paths, package versions, ComfyUI custom nodes (`ComfyUI-GGUF`), and checkpoint paths are documented in [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) and [`docs/MODEL_REGISTRY.json`](docs/MODEL_REGISTRY.json).
- **Smoke Tests Verified:** `pytest -v tests/test_contracts_and_compiler.py` → **`3 passed in 0.25s`**; all 9 modules in `src/lov_anim/engines/` import cleanly.

---

## E. Benchmark Registry (Full Table & Drive Links in [`docs/BENCHMARK_REGISTRY.md`](docs/BENCHMARK_REGISTRY.md))
All measured benchmarks (Phase B.4–B.8, Organic Vector V1/V2, 7-Engine Integrated V3, Performance Upgrade V4, Isolated Barnaby A/B/C + 4 Actions, Wan 4-Test Control Benchmark, Reusable Asset Scene A/B, Motion Graph 10s V1/V2, and Wan 2.2 S2V 4s) are recorded with exact times, peak VRAM, local paths, Google Drive links, and human vs automated feedback in [`docs/BENCHMARK_REGISTRY.md`](docs/BENCHMARK_REGISTRY.md).

---

## F. Current State — CRITICAL
1. **Track 1 — Motion Graph 10s Benchmark (`COMPLETED`):**
   - One-time `barnaby_side_profile_to_front_3q` bridge generated via `WanFirstLastFrameToVideo` (`76.56s`, `14,116 MB` VRAM) + BiRefNet (`8.55s`) and permanently cached.
   - **V1 (`10.0s @ 1080p`, 6 transitions):** `31.95s` (`0 MB` VRAM) — [Drive](https://drive.google.com/file/d/1pLUI0-oZwdZXeZXtXpjZ_0M99kFHE6zA/view)
   - **V2 Zero-Diffusion Redirection (`10.0s @ 1080p`, 6 transitions, reused cached bridge):** `36.71s` (`0.0s` diffusion, `0 MB` VRAM) — [Drive](https://drive.google.com/file/d/1MRAqymagTrZmPB7bm3Y2I8Pwh13Azywu/view)
   - **Side-by-Side V1 vs V2:** [Drive](https://drive.google.com/file/d/1r0fM6c0rNCXkM0b1LsvSTAKOaSD2n6Zz/view)
   - **CRITICAL HUMAN FEEDBACK:** **Character animation remains visibly jittery and stuttering.** Despite successful asset reuse, eliminated side-to-front ghosting, foreground occlusion, and colour matching, **motion quality has NOT received human approval. Do NOT mark character animation as solved.**
2. **Track 2 — Isolated 4-Second `Wan 2.2 S2V` Benchmark (`COMPLETED`):**
   - Ran cleanly on 16 GB RTX 5000 Ada: `516.75s` (`14` Euler steps, `CFG 4.5`), **`14,469 MB` peak VRAM**, `65` frames (`768×448 → 832×480 @ 24fps`).
   - **Result:** Excellent gouache texture & identity preservation (`9/10`), audio-to-mouth correlation rose from `r = -0.008` (I2V) to `r = +0.116` (S2V) with an authentic audio-triggered `"O"` + blink at `t=2.7s`, **but** mouth amplitude on Barnaby's non-human cartoon snout was too conservative across most frames and `8.6 min` per 4s is slow without a distillation LoRA.
   - **Side-by-Side I2V vs S2V:** [Drive](https://drive.google.com/file/d/1wqOctgv--5o26W_ShwXjs3GJXjsAsmys/view) · **S2V 4s Clip:** [Drive](https://drive.google.com/file/d/1XSAvjmb-I6mz0QJ3QOifcEsArq_geX_R/view)

---

## G. Known Problems & Open Questions (Full Register in [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md))
Top 3 priorities before any architectural expansion:
1. **P0 — Character Motion Jitter & Stuttering in Cached Assets** (Confirmed defect; suspected causes: `16fps → 24fps` FFmpeg frame-duplication cadence judder, per-frame BiRefNet bbox/foot-anchor crop wobble, and linear vs organic stride velocity mismatch).
2. **P1 — Audio-Conditioned Cartoon Lip-Sync Amplitude & Speed** (`Wan 2.2 S2V` works on 16 GB VRAM but under-articulates non-human cartoon snouts and takes `516.8s`/4s).
3. **P2 — Generalisation & Automated Motion Asset Factory** (Once P0 jitter is solved and human-approved, validate on a brand-new unseen character + environment with zero manual intervention).

---

## H. Architectural Non-Negotiables
- **2D hand-painted animation ONLY** — no 3D character pipelines.
- **Zero story-specific or character-specific hardcoding** in engine code.
- **Reusable cached motion assets** as primary programmable engine (once P0 jitter is fixed and human-approved), with selective **Direct Wan** for bespoke close-up physical contact shots.
- **Deterministic composition** for precise scene direction.
- **Human review is mandatory** before declaring any artistic milestone solved; automated QA is diagnostic only.
- **Preserve all working implementations** and validate improvements via controlled side-by-side comparisons.
