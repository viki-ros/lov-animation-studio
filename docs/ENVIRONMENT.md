# LOV Animation Studio — Reproducible Environment Setup

## 1. Verified Hardware & Operating System
- **OS:** Ubuntu Linux (`Linux lnt 6.8.0-136-generic #136-Ubuntu SMP PREEMPT_DYNAMIC x86_64`)
- **GPU:** NVIDIA RTX 5000 Ada Generation Laptop GPU (`16,376 MiB` VRAM)
- **NVIDIA Driver / CUDA:** Driver `595.99.02` · PyTorch CUDA `13.2`
- **System RAM:** `62 GiB` (`~49 GiB` available)
- **Disk:** `1.2 TB` NVMe (`216 GB` free on `/`)

## 2. Runtimes & Virtual Environments
| Environment | Path | Version | Role |
| :--- | :--- | :--- | :--- |
| **Main Orchestrator / Audio / CPU venv** | `"/home/viki/Projects/youtube content/.venv/bin/python"` | Python `3.12.3` | Orchestration, Pydantic `2.14.4`, Pillow `13.0.0`, NumPy `2.5.3`, SciPy `1.18.1`, OpenCV, `faster-whisper 1.2.1`, `soundfile 0.14.0`, `pytest 9.2.0`, Google Drive client |
| **GPU Diffusion / Vision / ComfyUI venv** | `"/home/viki/.gemini/antigravity/scratch/yt_autopilot/.studio_ai_venv/bin/python"` | Python `3.12.9` | `torch 2.15.0+cu132`, `diffusers 0.43.0`, `transformers 5.23.0`, `Z-Image-Turbo`, `BiRefNet`, `Depth-Anything-V2`, ComfyUI (`Wan 2.2 I2V` & `Wan 2.2 S2V`) |
| **Orpheus 3B TTS venv** | `"/home/viki/.gemini/antigravity/scratch/yt_autopilot/.qwen_tts_venv/bin/python"` | Python `3.12.9` | `torch 2.15.0+cu132`, `transformers 4.57.3`, `torchaudio 2.11.1+cu132`, `unsloth/orpheus-3b-0.1-ft` |
| **Node.js + Playwright** | `/home/viki/.nvm/versions/node/v24.18.0/bin/node` | `v24.18.0` | Headless Chrome (`/usr/bin/google-chrome`) Canvas2D compositors in `runtime/` |
| **FFmpeg** | `/usr/bin/ffmpeg` | `6.1.1` | Video encoding (`libx264 -crf 16`), audio muxing, EBU R128 `-16 LUFS` loudness normalization |

## 3. Local Services & Ports
- **Ollama (Local LLM & Vision QA):** `http://127.0.0.1:11434` (systemd service; models: `gemma4:26b` `18 GB`, `gemma4-26b-32k:latest` `18 GB`).
  - Always pass `"think": false` for fast structured JSON calls (`src/lov_anim/director.py`).
  - **VRAM Rule:** Always call `lov_anim.director.unload_gemma()` (sends `keep_alive: 0`) before loading any GPU diffusion/TTS model!
- **ComfyUI (On-Demand Local Server):** Installed at `/home/viki/.gemini/antigravity/scratch/yt_autopilot/ComfyUI`.
  - Custom nodes: `ComfyUI-GGUF` (provides `UnetLoaderGGUF`).
  - Built-in Wan nodes used: `WanImageToVideo`, `WanFirstLastFrameToVideo`, `WanSoundImageToVideo`, `LoadAudio`, `AudioEncoderLoader`, `AudioEncoderEncode`.
  - Started and torn down automatically per script on ports `8192` / `8193` (do NOT leave ComfyUI running idle while running Ollama/Z-Image).
- **Separate Unrelated Daemons (DO NOT TOUCH):** `yt-dashboard` (`0.0.0.0:8765`) and `cloudflared` tunnel belong to `yt_autopilot`.

## 4. Environment Variables (Names Only — No Secrets)
- Google Drive upload reuses `yt_autopilot.clients.gdrive.upload_to_drive` (OAuth token stored inside `yt_autopilot` credentials directory; never commit tokens to Git).
- `PYTHONPATH=.:src` (or `PYTHONPATH=src`) when invoking scripts from `/home/viki/.gemini/antigravity/scratch/lov_animation_studio`.

## 5. Verified Fresh-Terminal Commands
```bash
cd /home/viki/.gemini/antigravity/scratch/lov_animation_studio

# 1. Run core unit smoke tests
PYTHONPATH=src "/home/viki/Projects/youtube content/.venv/bin/pytest" -v tests/test_contracts_and_compiler.py

# 2. Verify all specialist engines import cleanly
PYTHONPATH=src "/home/viki/Projects/youtube content/.venv/bin/python" -c "
import lov_anim.engines.character_art, lov_anim.engines.environment_art, lov_anim.engines.motion_graph, lov_anim.engines.voice_engine, lov_anim.engines.music_engine, lov_anim.engines.sound_design
print('OK')
"

# 3. Reproduce Track 1 Motion Graph 10s Benchmark (0s diffusion using cached bridge)
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_motion_graph_benchmark.py

# 4. Reproduce Track 2 Wan 2.2 S2V 4s Benchmark (~8.6 min GPU)
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_wan_s2v_benchmark.py
```
