# LOV Animation Studio — Production Architecture & Module Interfaces

## 1. System Data-Flow Diagram
```text
Human Creative Brief
        │
        ▼
┌──────────────────────┐    SQLite (WorldSpec, AssetSpec, RigSpec, ShotSpec, EpisodeSpec)
│  Gemma 4 26B Director│────────────────────────────────────────────────────────────────┐
│  (src/lov_anim/      │                                                                │
│   director.py)       │                                                                ▼
└──────────┬───────────┘                                                        ┌──────────────┐
           │                                                                    │ StudioStore  │
           ├───────────────────────────────┬────────────────────────────────────┤ (store.py)   │
           ▼                               ▼                                    └──────────────┘
┌──────────────────────┐       ┌────────────────────────┐
│ Engine 1: Char Art   │       │ Engine 2: Env Art      │
│ character_art.py     │       │ environment_art.py     │
│ Z-Image + BiRefNet   │       │ Z-Image + DepthAny V2  │
│ + Vision QA Loop     │       │ -> 3 Parallax Layers   │
└──────────┬───────────┘       └───────────┬────────────┘
           │ Canonical RGBA                │ Far / Mid / Fore + Lighting
           ▼                               │
┌──────────────────────────────┐           │
│ Motion Asset Factory         │           │
│ Wan 2.2 Direct I2V (studio)  │           │
│ + extract_motion_assets.py   │           │
│ (BiRefNet + Temporal Alpha)  │           │
└──────────┬───────────────────┘           │
           │ Cached Transparent Clips      │
           ▼                               │
┌──────────────────────────────┐           │
│ Motion Graph & Compiler      │           │
│ engines/motion_graph.py      │           │
│ (Pose Match + On-Demand      │           │
│  Wan FLF2V Transitions +     │           │
│  Root Velocity + Sockets)    │           │
└──────────┬───────────────────┘           │
           │ Compiled Scene JSON           │
           ├───────────────────────────────┤
           ▼                               ▼
┌────────────────────────────────────────────────────────┐
│ Deterministic Cinematic Compositor (1920x1080)         │
│ runtime/motion_graph_compositor.html + render_*.mjs    │
│ (2.5D Parallax, Occlusion, Env Color Match, Shadows)   │
└──────────────────────────┬─────────────────────────────┘
                           │ Silent H.264 MP4 (CRF 16)
                           ▼
┌────────────────────────────────────────────────────────┐
│ Audio Stack (Engines 5, 6, 7) + FFmpeg Broadcast Mux   │
│ voice_engine.py (Orpheus 3B) + music_engine.py (48kHz) │
│ + sound_design.py (Foley, Ambience, -16 LUFS, 4 Stems) │
└────────────────────────────────────────────────────────┘
```

## 2. Module Status Matrix (Implemented vs Experimental vs Frozen vs Archived)
| Component | File Path(s) | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Data Contracts & Store** | `src/lov_anim/schemas.py`, `store.py` | **Implemented & Verified** | 5 core Pydantic contracts + SQLite persistence (`pytest` 3/3 pass). |
| **Gemma 4 26B Director** | `src/lov_anim/director.py` | **Implemented** | Local Ollama (`gemma4:26b`, `think: False`), 3-retry JSON parser, `unload_gemma()` VRAM release. |
| **Engine 1 — Character Art** | `src/lov_anim/engines/character_art.py`, `scripts/painted_factory_worker.py` | **Implemented & Human-Approved** | `Z-Image-Turbo` + `BiRefNet` + edge decontamination + iterative Vision QA refinement (`≥ 8.0/10`) + facial landmark/color sampling. |
| **Engine 2 — Environment Art** | `src/lov_anim/engines/environment_art.py`, `scripts/depth_layer_worker.py` | **Implemented & Human-Approved** | `Z-Image-Turbo` `1344×768 → 1080p` + `Depth-Anything-V2-Small-hf` 3-plane parallax + automatic lighting/ground extraction. |
| **Wan 2.2 Direct I2V / FLF2V** | `src/lov_anim/wan22_backend.py`, `scripts/run_char_anim_benchmark.py` | **Implemented (Quality Baseline)** | Single-session ComfyUI worker (`Wan2.2-I2V-A14B` Q4_K_M + 4-step Lightx2v LoRAs, `~14.5 GB` VRAM). |
| **Motion Asset Extractor** | `scripts/extract_motion_assets.py` | **Provisional (P0 Jitter Fix Needed)** | Per-frame `BiRefNet` + 3-frame temporal alpha filter + foot-anchor normalization (`15s`/84f). Needs raw 16fps + fixed-canvas stabilization. |
| **Motion Graph & Compiler** | `src/lov_anim/engines/motion_graph.py` | **Provisional (P0 Jitter Fix Needed)** | Pose state machine (`front_3q`, `side_profile`), on-demand `WanFirstLastFrameToVideo` bridge synthesis, root-velocity matching, hand sockets. |
| **Motion Graph Compositor** | `runtime/motion_graph_compositor.html`, `runtime/render_motion_graph.mjs` | **Provisional (P0 Jitter Fix Needed)** | Deterministic 1080p Playwright/Canvas2D renderer (`0 MB` VRAM, `6.5–8.5 FPS`), 2.5D parallax, foreground occlusion, colour matching, contact shadows. |
| **Engine 4 — Facial / Lip-Sync** | `src/lov_anim/engines/facial_performance.py`, `scripts/run_wan_s2v_benchmark.py` | **Experimental / Open** | `faster-whisper-base.en` phoneme coarticulation works on frozen V4 rig; `Wan2.2-S2V` works in `14.47 GB` VRAM but needs cartoon mouth-amplitude tuning. |
| **Engine 5 — Cartoon Voice** | `src/lov_anim/engines/voice_engine.py`, `src/lov_anim/audio_lipsync.py` | **Implemented** | `Orpheus 3B` multi-voice + `<laugh>`, `<chuckle>`, `<gasp>`, `<sigh>` + silence trim + peak-safe polish. |
| **Engine 6 — Music** | `src/lov_anim/engines/music_engine.py` | **Implemented** | 48kHz stereo celesta, Karplus-Strong harp, flute, bass + Schroeder hall reverb + beat-synced accents. |
| **Engine 7 — Sound Design** | `src/lov_anim/engines/sound_design.py` | **Implemented** | Procedural ambience + synced Foley/cartoon SFX + sidechain music ducking + `-16 LUFS` master + 4 separate WAV stems. |
| **QA & Color Grade** | `src/lov_anim/vision_qa.py`, `identity_qa.py`, `color_grade.py` | **Implemented** | Temporal motion/audio QA, Gemma Vision QA (diagnostic only), 3D LUT `.cube` grading. |
| **Mesh / Semantic Rig V3–V4** | `engines/semantic_rig.py`, `engines/character_animation.py`, `runtime/cinematic_compositor_v3/v4.html` | **Frozen Fallback (Do Not Delete)** | Preserved as deterministic fallback; rejected as primary motion engine due to moving-sticker look. |
| **Organic Vector V1–V2** | `src/lov_anim/vector_compiler.py`, `runtime/organic_vector_v2.html` | **Archived Fallback** | Fast (`17.3 FPS`), zero-hardcoding Bézier 2D engine; visually simpler than hand-painted target. |
| **3D / Blender / TRELLIS.2** | `src/lov_anim/volumetric_factory.py`, `trellis2_backend.py`, `scripts/blender_*.py` | **Archived / Rejected** | Explicitly paused by human; do NOT return to 3D character development. |
