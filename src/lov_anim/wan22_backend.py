"""16:9 Landscape Wan 2.2 I2V-A14B (Q4_K_M Dual-Expert + 4-Step Lightx2v LoRA) Backend for LOV Animation Studio.

Supports single-session batched shot rendering (keeping T5 + VAE warm in 62 GB RAM),
start-frame chaining for cross-shot continuity, peak GPU VRAM telemetry, and automatic cleanup.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from lov_anim.director import unload_gemma

YTA_ROOT = Path("/home/viki/.gemini/antigravity/scratch/yt_autopilot")
COMFY_DIR = YTA_ROOT / "ComfyUI"
STUDIO_PYTHON = YTA_ROOT / ".studio_ai_venv" / "bin" / "python"

HIGH_NOISE_GGUF = "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"
LOW_NOISE_GGUF = "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf"
HIGH_NOISE_LORA = "wan22_i2v_4step_high_noise.safetensors"
LOW_NOISE_LORA = "wan22_i2v_4step_low_noise.safetensors"
T5_CLIP_NAME = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE_NAME = "wan_2.1_vae.safetensors"

_NEG = (
    "text, words, letters, numbers, captions, subtitles, watermark, logo, "
    "blurry, smudged, warped, morphing anatomy, extra limbs, glitch, static frozen image, low quality"
)


def _gpu_vram_used_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def extract_last_frame(mp4_path: Path, out_png: Path) -> Path:
    """Extracts the exact final frame of a rendered shot for seamless start-frame chaining."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-sseof", "-0.12", "-i", str(mp4_path), "-frames:v", "1", "-q:v", "2", str(out_png)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return out_png


def _build_workflow(
    in_name: str,
    motion_prompt: str,
    width: int,
    height: int,
    length: int,
    seed: int,
    prefix: str,
) -> dict[str, Any]:
    return {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": T5_CLIP_NAME, "type": "wan", "device": "cpu"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
        "3": {"class_type": "LoadImage", "inputs": {"image": in_name}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": motion_prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": _NEG}},
        "6": {
            "class_type": "WanImageToVideo",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["2", 0],
                "width": width,
                "height": height,
                "length": length,
                "batch_size": 1,
                "start_image": ["3", 0],
            },
        },
        "10": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": HIGH_NOISE_GGUF}},
        "11": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["10", 0], "lora_name": HIGH_NOISE_LORA, "strength_model": 1.0},
        },
        "12": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["11", 0], "shift": 5.0}},
        "13": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["12", 0],
                "add_noise": "enable",
                "noise_seed": seed,
                "steps": 4,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["6", 0],
                "negative": ["6", 1],
                "latent_image": ["6", 2],
                "start_at_step": 0,
                "end_at_step": 2,
                "return_with_leftover_noise": "enable",
            },
        },
        "20": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": LOW_NOISE_GGUF}},
        "21": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["20", 0], "lora_name": LOW_NOISE_LORA, "strength_model": 1.0},
        },
        "22": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["21", 0], "shift": 5.0}},
        "23": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["22", 0],
                "add_noise": "disable",
                "noise_seed": seed,
                "steps": 4,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["6", 0],
                "negative": ["6", 1],
                "latent_image": ["13", 0],
                "start_at_step": 2,
                "end_at_step": 4,
                "return_with_leftover_noise": "disable",
            },
        },
        "30": {"class_type": "VAEDecode", "inputs": {"samples": ["23", 0], "vae": ["2", 0]}},
        "31": {"class_type": "CreateVideo", "inputs": {"images": ["30", 0], "fps": 16}},
        "32": {
            "class_type": "SaveVideo",
            "inputs": {"video": ["31", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"},
        },
    }


def render_wan22_landscape_batch(
    jobs: list[dict[str, Any]],
    port: int = 8189,
    width: int = 832,
    height: int = 480,
) -> list[dict[str, Any]]:
    """Renders 16:9 landscape Wan 2.2 I2V-A14B shots sequentially in one ComfyUI session.

    Supports chaining: if a job sets `chain_from_prev: True`, its `start_image` is automatically
    extracted from the exact last frame of the immediately preceding rendered MP4!
    """
    if not jobs:
        return []
    unload_gemma()

    proc = subprocess.Popen(
        [
            str(STUDIO_PYTHON),
            str(COMFY_DIR / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(port),
            "--reserve-vram",
            "1.5",
        ],
        cwd=str(YTA_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    results: list[dict[str, Any]] = []
    try:
        # Wait for ComfyUI HTTP ready
        deadline = time.time() + 60.0
        ready = False
        while time.time() < deadline:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=2)
                ready = True
                break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise RuntimeError("ComfyUI failed to start within 60s")

        comfy_in = COMFY_DIR / "input"
        comfy_out = COMFY_DIR / "output"
        comfy_in.mkdir(parents=True, exist_ok=True)
        prev_mp4: Path | None = None

        for idx, job in enumerate(jobs, start=1):
            sid = str(job["shot_id"])
            out_mp4 = Path(job["out_mp4"]).resolve()
            dur_s = float(job.get("duration_s", 5.0))
            length = 81 if dur_s >= 4.2 else 65 if dur_s >= 3.2 else 49

            if out_mp4.is_file() and out_mp4.stat().st_size > 150_000 and not job.get("force"):
                print(f"[WAN22_16x9] Reuse {out_mp4.name}", flush=True)
                prev_mp4 = out_mp4
                results.append({"shot_id": sid, "ok": True, "out_mp4": str(out_mp4), "wall_s": 0.0, "peak_vram_mb": 0.0, "reused": True})
                continue

            if job.get("chain_from_prev") and prev_mp4 and prev_mp4.is_file():
                start_img = out_mp4.with_suffix(".chain_start.png")
                extract_last_frame(prev_mp4, start_img)
            else:
                start_img = Path(job["start_image"]).resolve()

            in_name = f"lov_b4_{sid}_{int(time.time())}.png"
            prefix = f"lov_b4_{sid}_{int(time.time())}"
            shutil.copy2(start_img, comfy_in / in_name)

            wf = _build_workflow(
                in_name=in_name,
                motion_prompt=str(job["motion_prompt"]),
                width=width,
                height=height,
                length=length,
                seed=int(job.get("seed", 42 + idx * 31)),
                prefix=prefix,
            )
            t0 = time.time()
            peak_vram = _gpu_vram_used_mb()
            print(f"[WAN22_16x9] ({idx}/{len(jobs)}) Rendering {sid} ({width}x{height}, {length}f / {length/16:.2f}s)...", flush=True)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/prompt",
                data=json.dumps({"prompt": wf}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            pid = json.loads(urllib.request.urlopen(req, timeout=20).read())["prompt_id"]
            job_deadline = time.time() + 480.0
            ok = False
            while time.time() < job_deadline:
                time.sleep(3.0)
                peak_vram = max(peak_vram, _gpu_vram_used_mb())
                hist = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/history/{pid}", timeout=10).read())
                if pid in hist:
                    ok = hist[pid].get("status", {}).get("status_str") == "success"
                    break
            (comfy_in / in_name).unlink(missing_ok=True)
            if not ok:
                results.append({"shot_id": sid, "ok": False, "error": "wan22_timeout_or_fail", "peak_vram_mb": peak_vram})
                continue

            matches = sorted(comfy_out.glob(f"{prefix}*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            raw_mp4 = matches[0]
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            # Upscale crisply to 1920x1080 @ 30fps and trim to exact target duration
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw_mp4),
                    "-t",
                    f"{dur_s:.2f}",
                    "-vf",
                    "scale=1920:1080:flags=lanczos,fps=30",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    str(out_mp4),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            raw_mp4.unlink(missing_ok=True)
            wall_s = round(time.time() - t0, 2)
            prev_mp4 = out_mp4
            print(f"[WAN22_16x9] {sid} done in {wall_s}s | peak_vram={peak_vram:.0f} MB", flush=True)
            results.append({"shot_id": sid, "ok": True, "out_mp4": str(out_mp4), "wall_s": wall_s, "peak_vram_mb": peak_vram})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    return results
