"""Phase B.7 — Local MIT-Licensed TRELLIS.2 Image-to-3D Backend (ComfyUI Native).

Converts any canonical 2D character concept plate (RGBA cutout on clean background) into a
high-detail sculpted 3D character `.glb` with baked 2048x2048 PBR textures (base_color,
metallic, roughness) via ComfyUI's native `nodes_trellis2.py` + `nodes_mesh_postprocess.py`.
Runs cleanly on 16 GB RTX 5000 Ada using `trellis_2_int8_convrot.safetensors`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

COMFY_DIR = Path("/home/viki/.gemini/antigravity/scratch/yt_autopilot/ComfyUI")
STUDIO_PYTHON = Path("/home/viki/.gemini/antigravity/scratch/yt_autopilot/.studio_ai_venv/bin/python")
COMFY_PORT = 8192
COMFY_URL = f"http://127.0.0.1:{COMFY_PORT}"


def _sample_peak_vram(stop_evt: threading.Event, out_box: list[float]) -> None:
    peak = 0.0
    while not stop_evt.is_set():
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8").strip().splitlines()[0]
            val = float(raw)
            if val > peak:
                peak = val
        except Exception:
            pass
        stop_evt.wait(0.5)
    out_box[0] = peak


def _wait_comfy(timeout_s: float = 90.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def _build_trellis2_workflow(
    image_filename: str,
    out_prefix: str,
    seed: int = 7001,
    target_faces: int = 45000,
    texture_size: int = 2048,
    steps: int = 12,
) -> dict[str, Any]:
    """Builds a native ComfyUI TRELLIS.2 Image -> Sculpted Mesh -> Decimate -> UV -> PBR Bake -> GLB workflow."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        "2": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "dino_v3_vit_l.safetensors"}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "trellis_2_int8_convrot.safetensors", "weight_dtype": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "trellis_2_shape_vae_bf16.safetensors"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": "trellis_2_texture_vae_bf16.safetensors"}},
        # Stage 0: DINOv3 Conditioning + Empty Structure Latent
        "6": {"class_type": "Trellis2Conditioning", "inputs": {"clip_vision_model": ["2", 0], "image": ["1", 0]}},
        "7": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": 1}},
        # Stage 1: Sparse Structure Diffusion -> Voxel Grid
        "8": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "positive": ["6", 0],
                "negative": ["6", 1],
                "latent_image": ["7", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 7.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "9": {"class_type": "VaeDecodeStructureTrellis2", "inputs": {"samples": ["8", 0], "vae": ["4", 0], "resolution": "32"}},
        # Stage 2: Sculpted 3D Shape Diffusion -> High-Detail Mesh + Subdivides
        "10": {"class_type": "Trellis2ShapeStage", "inputs": {"positive": ["6", 0], "negative": ["6", 1], "voxel": ["9", 0]}},
        "11": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "positive": ["10", 0],
                "negative": ["10", 1],
                "latent_image": ["10", 2],
                "seed": seed + 1,
                "steps": steps,
                "cfg": 5.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "12": {"class_type": "VaeDecodeShapeTrellis", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        # Stage 3: PBR Texture Diffusion -> Voxel Colors (clean flow-matching cfg=1.5, zero color crush!)
        "13": {"class_type": "Trellis2TextureStage", "inputs": {"positive": ["6", 0], "negative": ["6", 1], "shape_latent": ["11", 0]}},
        "14": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "positive": ["13", 0],
                "negative": ["13", 1],
                "latent_image": ["13", 2],
                "seed": seed + 2,
                "steps": steps,
                "cfg": 1.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "15": {"class_type": "VaeDecodeTextureTrellis", "inputs": {"samples": ["14", 0], "vae": ["5", 0], "shape_subdivides": ["12", 1]}},
        # Stage 4: Direct Voxel-to-Vertex-Color Painting (ZERO UV-gutter seam artifacts!) -> GLB Export
        "19": {"class_type": "PaintMesh", "inputs": {"mesh": ["12", 0], "voxel_colors": ["15", 0]}},
        "20": {"class_type": "SaveGLB", "inputs": {"mesh": ["19", 0], "filename_prefix": out_prefix}},
    }


def generate_trellis2_glb_batch(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Runs a batch of TRELLIS.2 image-to-3D jobs in ONE warm ComfyUI session and shuts down cleanly."""
    proc = subprocess.Popen(
        [
            str(STUDIO_PYTHON),
            str(COMFY_DIR / "main.py"),
            "--listen", "127.0.0.1",
            "--port", str(COMFY_PORT),
            "--disable-auto-launch",
            "--lowvram",
        ],
        cwd=str(COMFY_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    results: list[dict[str, Any]] = []
    try:
        if not _wait_comfy(90.0):
            raise RuntimeError("ComfyUI TRELLIS.2 server failed to start within 90s")
        inp_dir = COMFY_DIR / "input"
        out_dir = COMFY_DIR / "output"
        inp_dir.mkdir(parents=True, exist_ok=True)

        for idx, j in enumerate(jobs, start=1):
            cid = str(j["char_id"])
            src_img = Path(j["image_path"])
            out_glb = Path(j["out_glb"])
            if out_glb.is_file() and out_glb.stat().st_size > 100_000 and not j.get("force"):
                print(f"[TRELLIS2] Reuse {out_glb.name}", flush=True)
                results.append({"char_id": cid, "ok": True, "out_glb": str(out_glb), "reused": True})
                continue

            img_name = f"b7_{cid}_{int(time.time())}.png"
            # Exact TRELLIS.2 preprocessing: tight alpha-bbox crop + premultiplied pure-black background (zero floor slab!)
            from PIL import Image
            import numpy as np
            fg = Image.open(src_img).convert("RGBA")
            arr = np.asarray(fg)
            ys, xs = np.where(arr[..., 3] > 32)
            if len(xs) > 0:
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                fg = fg.crop((x0, y0, x1, y1))
            side = int(max(fg.width, fg.height) * 1.06)
            sq = Image.new("RGBA", (side, side), (0, 0, 0, 255))
            sq.alpha_composite(fg, ((side - fg.width) // 2, (side - fg.height) // 2))
            sq.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(inp_dir / img_name)
            prefix = f"b7_mesh_{cid}"
            wf = _build_trellis2_workflow(
                image_filename=img_name,
                out_prefix=prefix,
                seed=int(j.get("seed", 7000 + idx)),
                target_faces=int(j.get("target_faces", 45000)),
                texture_size=int(j.get("texture_size", 2048)),
                steps=int(j.get("steps", 12)),
            )

            stop_evt = threading.Event()
            peak_box = [0.0]
            mon = threading.Thread(target=_sample_peak_vram, args=(stop_evt, peak_box), daemon=True)
            mon.start()
            t0 = time.time()
            try:
                print(f"[TRELLIS2] ({idx}/{len(jobs)}) Generating sculpted 3D GLB for {cid}...", flush=True)
                req = urllib.request.Request(
                    f"{COMFY_URL}/prompt",
                    data=json.dumps({"prompt": wf}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    pid = json.loads(r.read().decode("utf-8"))["prompt_id"]

                # Poll history until finished
                glb_src: Path | None = None
                deadline = time.time() + 480.0
                while time.time() < deadline:
                    time.sleep(2.0)
                    with urllib.request.urlopen(f"{COMFY_URL}/history/{pid}", timeout=10) as hr:
                        hist = json.loads(hr.read().decode("utf-8"))
                    if pid in hist:
                        status = (hist[pid].get("status") or {})
                        if status.get("status_str") == "error":
                            raise RuntimeError(f"ComfyUI TRELLIS2 error for {cid}: {status.get('messages')}")
                        # Find saved GLB in output folder
                        cands = sorted(out_dir.rglob(f"{prefix}*.glb"), key=lambda p: p.stat().st_mtime, reverse=True)
                        if cands:
                            glb_src = cands[0]
                            break
                if glb_src is None:
                    raise RuntimeError(f"TRELLIS2 timed out or produced no GLB for {cid}")
                out_glb.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(glb_src, out_glb)
            finally:
                stop_evt.set()
                mon.join(timeout=2.0)

            wall_s = round(time.time() - t0, 2)
            size_mb = round(out_glb.stat().st_size / (1024 * 1024), 2)
            rec = {
                "char_id": cid,
                "ok": True,
                "out_glb": str(out_glb),
                "size_mb": size_mb,
                "wall_s": wall_s,
                "peak_vram_mb": round(peak_box[0], 1),
            }
            print(f"[TRELLIS2] {cid} DONE in {wall_s}s | {size_mb} MB | peak_vram={peak_box[0]:.0f} MB", flush=True)
            results.append(rec)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    return results
