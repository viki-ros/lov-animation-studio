"""LOV Studio — Isolated Character Animation Benchmark (A: Baseline Rig vs B: Key-Poses+FLF2V vs C: Wan Direct I2V).

Controlled test setup:
  - Reuses existing Barnaby character artwork (`char_b_canonical.png`) on a plain neutral studio
    background with a visible ground plane. Fixed camera, full-body framing.
  - Zero dialogue, lip-sync, music, SFX, cinematic backgrounds, camera motion, 3D, or manual rigging.
  - Does NOT modify the main production pipeline.

Usage:
  1. Phase 1 (Walk Test across A, B, C):
       python scripts/run_char_anim_benchmark.py --phase walk
  2. Phase 2 (Remaining 4 tests on surviving approaches + Drive upload):
       python scripts/run_char_anim_benchmark.py --phase remaining --approaches C B
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from lov_anim.director import unload_gemma
from lov_anim.painted_assets import run_painted_factory
from lov_anim.wan22_backend import (
    COMFY_DIR,
    HIGH_NOISE_GGUF,
    HIGH_NOISE_LORA,
    LOW_NOISE_GGUF,
    LOW_NOISE_LORA,
    STUDIO_PYTHON,
    T5_CLIP_NAME,
    VAE_NAME,
    _gpu_vram_used_mb,
)

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "runtime"
OUT_DIR = ROOT.parent / "output" / "char_anim_benchmark"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

BARNABY_RGBA = Path("/home/viki/.gemini/antigravity/scratch/output/engines_v3/engine1_characters/char_b_canonical.png")
BARNABY_RIG_DIR = Path("/home/viki/.gemini/antigravity/scratch/output/perf_upgrade_v4/semantic_rigs/char_b")

YTA_SRC = "/home/viki/.gemini/antigravity/scratch/yt_autopilot/src"
if YTA_SRC not in sys.path:
    sys.path.append(YTA_SRC)

NEG_PROMPT = (
    "camera movement, camera pan, camera zoom, shaky camera, 3D render, photorealistic, "
    "extra limbs, fused legs, morphing clothes, changing colors, text, watermark, blurry, "
    "ghosting, double image, background scenery, trees, forest, static frozen pose"
)

BARNABY_IDENTITY = (
    "Charming 2D hand-painted gouache cartoon badger character wearing a worn brown leather gardener apron "
    "over mossy green-brown fur, black and white badger face stripes, warm ink outlines, "
    "plain solid warm cream studio background with a flat light beige ground plane and soft ground shadow, "
    "fixed locked-off static camera, full body head to feet clearly visible"
)


def _create_neutral_studio_bg(out_far: Path, out_mid: Path, w: int = 1920, h: int = 1080) -> tuple[Path, Path]:
    """Creates a clean neutral cream studio backdrop with a visible flat ground plane."""
    im = Image.new("RGB", (w, h), (242, 238, 229))
    draw = ImageDraw.Draw(im)
    ground_y = int(h * 0.72)
    draw.rectangle([0, ground_y, w, h], fill=(224, 217, 204))
    draw.line([(0, ground_y), (w, ground_y)], fill=(196, 188, 174), width=3)
    out_far.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_far)
    # Transparent mid/fore layer
    Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(out_mid)
    return out_far, out_mid


def _create_barnaby_studio_plate(
    out_png: Path,
    w: int = 832,
    h: int = 480,
    x_norm: float = 0.50,
    with_small_object: bool = False,
) -> Path:
    """Composites Barnaby full-body cleanly onto the neutral studio background with ground shadow."""
    bg = Image.new("RGBA", (w, h), (242, 238, 229, 255))
    draw = ImageDraw.Draw(bg)
    ground_y = int(h * 0.72)
    draw.rectangle([0, ground_y, w, h], fill=(224, 217, 204, 255))
    draw.line([(0, ground_y), (w, ground_y)], fill=(196, 188, 174, 255), width=2)

    char = Image.open(BARNABY_RGBA).convert("RGBA")
    ch_h = int(h * 0.68)
    char = char.resize((ch_h, ch_h), Image.Resampling.LANCZOS)

    feet_y = int(h * 0.88)
    cx = int(w * x_norm)
    # Soft grounded shadow oval
    sh_rx, sh_ry = int(ch_h * 0.24), int(ch_h * 0.045)
    draw.ellipse([cx - sh_rx, feet_y - sh_ry, cx + sh_rx, feet_y + sh_ry], fill=(182, 174, 160, 175))

    px = cx - ch_h // 2
    py = feet_y - int(ch_h * 0.94)
    bg.alpha_composite(char, (px, max(4, py)))

    if with_small_object:
        # Small terracotta flower pot / glowing acorn on ground in front of Barnaby
        ox, oy = cx + int(ch_h * 0.34), feet_y - 4
        draw.ellipse([ox - 16, oy - 5, ox + 16, oy + 6], fill=(175, 168, 155, 180))
        draw.polygon([(ox - 12, oy - 22), (ox + 12, oy - 22), (ox + 9, oy), (ox - 9, oy)], fill=(208, 114, 78, 255), outline=(60, 42, 34, 255))
        draw.rectangle([ox - 14, oy - 27, ox + 14, oy - 21], fill=(220, 128, 88, 255), outline=(60, 42, 34, 255))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(out_png)
    return out_png


# ----------------------------------------------------------------------------
# ComfyUI Wan 2.2 Single-Session Server (supports BOTH I2V and FLF2V!)
# ----------------------------------------------------------------------------

def _start_comfy(port: int = 8192) -> subprocess.Popen:
    unload_gemma()
    proc = subprocess.Popen(
        [str(STUDIO_PYTHON), "main.py", "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch"],
        cwd=str(COMFY_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1.0)
    proc.terminate()
    raise RuntimeError("ComfyUI failed to start within 90s")


def _build_wan_workflow(
    start_name: str,
    motion_prompt: str,
    width: int,
    height: int,
    length: int,
    seed: int,
    prefix: str,
    end_name: str | None = None,
) -> dict[str, Any]:
    wf: dict[str, Any] = {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": T5_CLIP_NAME, "type": "wan", "device": "cpu"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
        "3": {"class_type": "LoadImage", "inputs": {"image": start_name}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": motion_prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": NEG_PROMPT}},
    }
    if end_name:
        wf["3b"] = {"class_type": "LoadImage", "inputs": {"image": end_name}}
        wf["6"] = {
            "class_type": "WanFirstLastFrameToVideo",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["2", 0],
                "width": width,
                "height": height,
                "length": length,
                "batch_size": 1,
                "start_image": ["3", 0],
                "end_image": ["3b", 0],
            },
        }
    else:
        wf["6"] = {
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
        }

    wf.update({
        "10": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": HIGH_NOISE_GGUF}},
        "11": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["10", 0], "lora_name": HIGH_NOISE_LORA, "strength_model": 1.0}},
        "12": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["11", 0], "shift": 5.0}},
        "13": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["12", 0], "add_noise": "enable", "noise_seed": seed, "steps": 4, "cfg": 1.0,
                "sampler_name": "euler", "scheduler": "simple",
                "positive": ["6", 0], "negative": ["6", 1], "latent_image": ["6", 2],
                "start_at_step": 0, "end_at_step": 2, "return_with_leftover_noise": "enable",
            },
        },
        "20": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": LOW_NOISE_GGUF}},
        "21": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["20", 0], "lora_name": LOW_NOISE_LORA, "strength_model": 1.0}},
        "22": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["21", 0], "shift": 5.0}},
        "23": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["22", 0], "add_noise": "disable", "noise_seed": seed, "steps": 4, "cfg": 1.0,
                "sampler_name": "euler", "scheduler": "simple",
                "positive": ["6", 0], "negative": ["6", 1], "latent_image": ["13", 0],
                "start_at_step": 2, "end_at_step": 4, "return_with_leftover_noise": "disable",
            },
        },
        "30": {"class_type": "VAEDecode", "inputs": {"samples": ["23", 0], "vae": ["2", 0]}},
        "31": {"class_type": "SaveImage", "inputs": {"images": ["30", 0], "filename_prefix": prefix}},
    })
    return wf


def _run_wan_job(
    port: int,
    start_png: Path,
    out_mp4: Path,
    motion_prompt: str,
    length: int = 57,
    seed: int = 101,
    end_png: Path | None = None,
    width: int = 832,
    height: int = 480,
) -> dict[str, Any]:
    in_dir = COMFY_DIR / "input"
    out_dir_comfy = COMFY_DIR / "output"
    in_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = f"bm_{int(time.time() * 1000) % 1000000}"
    start_name = f"{ts_tag}_start.png"
    shutil.copy2(start_png, in_dir / start_name)
    end_name = None
    if end_png is not None:
        end_name = f"{ts_tag}_end.png"
        shutil.copy2(end_png, in_dir / end_name)

    prefix = f"lov_bm_{ts_tag}"
    wf = _build_wan_workflow(start_name, motion_prompt, width, height, length, seed, prefix, end_name=end_name)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    peak_vram = _gpu_vram_used_mb()
    with urllib.request.urlopen(req, timeout=30) as resp:
        pid = json.loads(resp.read().decode("utf-8"))["prompt_id"]

    deadline = time.time() + 420
    while time.time() < deadline:
        peak_vram = max(peak_vram, _gpu_vram_used_mb())
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/history/{pid}", timeout=10) as r:
            hist = json.loads(r.read().decode("utf-8"))
        if pid in hist:
            entry = hist[pid]
            if (entry.get("status") or {}).get("status_str") == "error":
                raise RuntimeError(f"ComfyUI Wan error: {entry.get('status')}")
            break
        time.sleep(1.5)

    imgs = sorted(out_dir_comfy.glob(f"{prefix}_*.png"))
    if not imgs:
        raise RuntimeError(f"No Wan frames found for {prefix}")

    tmp_seq = out_mp4.parent / f"_seq_{ts_tag}"
    tmp_seq.mkdir(parents=True, exist_ok=True)
    for i, im_p in enumerate(imgs):
        shutil.copy2(im_p, tmp_seq / f"f_{i:04d}.png")
        im_p.unlink(missing_ok=True)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "16", "-i", str(tmp_seq / "f_%04d.png"),
            "-vf", "scale=832:480:flags=lanczos",
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    shutil.rmtree(tmp_seq, ignore_errors=True)
    (in_dir / start_name).unlink(missing_ok=True)
    if end_name:
        (in_dir / end_name).unlink(missing_ok=True)
    return {
        "wall_s": round(time.time() - t0, 2),
        "peak_vram_mb": round(peak_vram, 1),
        "frames_raw": len(imgs),
        "out_mp4": str(out_mp4),
    }


# ----------------------------------------------------------------------------
# Approach A: Baseline Hierarchical Articulation & Mesh Deformation
# ----------------------------------------------------------------------------

def _render_approach_a_walk(out_mp4: Path) -> dict[str, Any]:
    t0 = time.time()
    bg_far, bg_blank = _create_neutral_studio_bg(OUT_DIR / "studio_bg.png", OUT_DIR / "studio_blank.png")
    rig_meta = json.loads((ROOT.parent / "output" / "perf_upgrade_v4" / "scene_perf_upgrade_v4.json").read_text(encoding="utf-8"))
    barnaby_ch = dict(rig_meta["characters"][1])
    barnaby_ch["render_height"] = 680
    barnaby_ch["facial_track"] = []
    barnaby_ch["keyframes"] = [
        {"t": 0.0, "x": 420, "y": 950, "facing": 1, "walk_speed": 1.0, "squash_y": 0.0, "lean_rad": 0.04, "head_tilt": 0.0, "head_nod": 0.0, "jump_y": 0, "gesture": 0.0, "arm_l_rot": 0.0, "arm_r_rot": 0.0, "emotion": "warm"},
        {"t": 3.5, "x": 1500, "y": 950, "facing": 1, "walk_speed": 1.0, "squash_y": 0.0, "lean_rad": 0.04, "head_tilt": 0.0, "head_nod": 0.0, "jump_y": 0, "gesture": 0.0, "arm_l_rot": 0.0, "arm_r_rot": 0.0, "emotion": "warm"},
    ]
    spec = {
        "fps": 24,
        "duration_s": 3.5,
        "title": "Approach A Baseline Walk",
        "environment": {
            "layer_far_url": "file://" + str(bg_far),
            "layer_mid_url": "file://" + str(bg_blank),
            "layer_fore_url": "file://" + str(bg_blank),
            "lighting": {"key_light_xy": [0.5, 0.2], "key_light_rgb": [245, 240, 230], "ambient_rgb": [242, 238, 229], "shadow_rgb": [155, 148, 136], "is_twilight": False},
        },
        "shots": [{"shot_id": "fixed", "t_start": 0.0, "t_end": 3.5, "camera": [{"t": 0.0, "x": 0, "y": 0, "zoom": 1.0}]}],
        "characters": [barnaby_ch],
    }
    spec_p = OUT_DIR / "walk_A_spec.json"
    spec_p.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    raw_mp4 = OUT_DIR / "walk_A_1080p.mp4"
    subprocess.run(
        ["node", str(RUNTIME_DIR / "render_compositor_v4.mjs"), str(spec_p), str(raw_mp4)],
        cwd=str(RUNTIME_DIR), check=True, stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_mp4), "-vf", "scale=832:480:flags=lanczos", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(out_mp4)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    return {"wall_s": round(time.time() - t0, 2), "peak_vram_mb": 0.0, "out_mp4": str(out_mp4)}


# ----------------------------------------------------------------------------
# Visual Contact Sheets & Side-by-Side Comparison Video
# ----------------------------------------------------------------------------

def _make_comparison_sheet(rows_spec: list[tuple[str, Path]], out_jpg: Path, n_cols: int = 5) -> Path:
    tw, th, pad, hh = 360, 208, 8, 24
    canvas = Image.new("RGB", (n_cols * tw + (n_cols + 1) * pad, len(rows_spec) * (th + hh + pad) + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    tmp = OUT_DIR / f"_sheet_{out_jpg.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    for r, (label, mp4_p) in enumerate(rows_spec):
        for c in range(n_cols):
            ts = 0.2 + c * 0.78
            fp = tmp / f"r{r}_c{c}.jpg"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4_p), "-frames:v", "1", "-q:v", "2", str(fp)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            x = pad + c * (tw + pad)
            y = pad + r * (th + hh + pad)
            draw.rectangle([x, y, x + tw, y + hh], fill=(30, 34, 44))
            draw.text((x + 8, y + 5), f"{label} | t={ts:.1f}s", fill=(242, 242, 242))
            canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=92)
    return out_jpg


def _make_side_by_side_mp4(clips: list[tuple[str, Path]], out_mp4: Path) -> Path:
    """Stacks 2 or 3 benchmark clips side-by-side with crisp header labels."""
    n = len(clips)
    inputs = []
    filters = []
    for i, (lbl, p) in enumerate(clips):
        inputs += ["-i", str(p)]
        safe_lbl = lbl.replace(":", " -").replace("'", "")
        filters.append(
            f"[{i}:v]scale=640:370:flags=lanczos,pad=640:410:0:40:color=#161922,"
            f"drawtext=text='{safe_lbl}':fontcolor=white:fontsize=20:x=14:y=10[v{i}]"
        )
    stack_in = "".join(f"[v{i}]" for i in range(n))
    fc = ";".join(filters) + f";{stack_in}hstack=inputs={n}[vout]"
    subprocess.run(
        ["ffmpeg", "-y", *inputs, "-filter_complex", fc, "-map", "[vout]", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-shortest", str(out_mp4)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    return out_mp4


def _concat_mp4s(mp4_list: list[Path], out_mp4: Path) -> Path:
    lst = out_mp4.with_suffix(".txt")
    lst.write_text("\n".join(f"file '{p.resolve()}'" for p in mp4_list), encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(out_mp4)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    lst.unlink(missing_ok=True)
    return out_mp4


# ----------------------------------------------------------------------------
# PHASE 1: Walk Test across A, B, C
# ----------------------------------------------------------------------------

def run_phase_walk() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== ISOLATED CHARACTER ANIMATION BENCHMARK — PHASE 1: WALK (A vs B vs C) ===", flush=True)

    # Create clean neutral studio start plates
    plate_walk_start = _create_barnaby_studio_plate(OUT_DIR / "plate_walk_start.png", x_norm=0.28)
    plate_walk_end = _create_barnaby_studio_plate(OUT_DIR / "plate_walk_end_ref.png", x_norm=0.72)

    # 1. Approach A: Baseline Hierarchical Rig
    print("[APPROACH A] Rendering Baseline Hierarchical Rig walk...", flush=True)
    res_a = _render_approach_a_walk(OUT_DIR / "walk_A_baseline.mp4")
    print("[APPROACH A] Done:", res_a, flush=True)

    # 2. Approach B (Step 1): Reference-Conditioned Key Poses via Z-Image-Turbo Img2Img
    print("[APPROACH B] Generating reference-conditioned Walk Key Poses via Z-Image-Turbo Img2Img...", flush=True)
    t_b0 = time.time()
    kp_mid = OUT_DIR / "walk_B_keypose_mid.png"
    kp_end = OUT_DIR / "walk_B_keypose_end.png"
    run_painted_factory(
        [
            {
                "init_image": str(plate_walk_start),
                "out_path": str(kp_mid),
                "prompt": f"{BARNABY_IDENTITY}, mid-stride walking right across the center of the neutral studio ground plane, right foot forward touching ground, left foot lifting behind, natural opposite arm swing, lively weight transfer",
                "width": 832, "height": 480, "steps": 9, "i2i_steps": 12, "strength": 0.62, "seed": 701, "force": True,
            },
            {
                "init_image": str(plate_walk_end),
                "out_path": str(kp_end),
                "prompt": f"{BARNABY_IDENTITY}, arriving on the right side of the neutral studio ground plane after walking right, left foot forward planted firmly on ground, arms swinging naturally, joyful relaxed posture",
                "width": 832, "height": 480, "steps": 9, "i2i_steps": 12, "strength": 0.45, "seed": 702, "force": True,
            },
        ],
        OUT_DIR / "_jobs_b",
    )
    z_vram = _gpu_vram_used_mb()
    # Save Approach B key-pose sheet for visual inspection
    kp_sheet = Image.new("RGB", (832 * 3 + 32, 480 + 44), (20, 22, 28))
    kd = ImageDraw.Draw(kp_sheet)
    for i, (lbl, p) in enumerate([("B Key Pose 1 (Start)", plate_walk_start), ("B Key Pose 2 (Mid Stride)", kp_mid), ("B Key Pose 3 (End Stride)", kp_end)]):
        x = 8 + i * (832 + 8)
        kd.text((x + 8, 10), lbl, fill=(242, 242, 242))
        kp_sheet.paste(Image.open(p).convert("RGB").resize((832, 480)), (x, 36))
    kp_sheet.save(ART_DIR / "benchmark_walk_B_keyposes.jpg", quality=92)

    # Start ComfyUI ONCE for both Approach B (FLF2V inbetweening) and Approach C (Direct Wan I2V)!
    comfy_proc = _start_comfy(port=8192)
    try:
        # Approach B (Step 2): Generative Inbetweening (Pose 1 -> Pose 2, Pose 2 -> Pose 3) via WanFirstLastFrameToVideo
        print("[APPROACH B] Running WanFirstLastFrameToVideo generative inbetweening (2 segments)...", flush=True)
        seg1 = _run_wan_job(
            8192, plate_walk_start, OUT_DIR / "walk_B_seg1.mp4",
            f"2D hand-drawn cartoon animation, {BARNABY_IDENTITY}, walking smoothly from left to center with natural weight transfer, alternating leg steps, foot contact on ground, opposite arm swing, locked static camera",
            length=29, seed=801, end_png=kp_mid,
        )
        seg2 = _run_wan_job(
            8192, kp_mid, OUT_DIR / "walk_B_seg2.mp4",
            f"2D hand-drawn cartoon animation, {BARNABY_IDENTITY}, continuing to walk smoothly from center to right with natural weight transfer, alternating leg steps, foot contact on ground, opposite arm swing, locked static camera",
            length=29, seed=802, end_png=kp_end,
        )
        _concat_mp4s([Path(seg1["out_mp4"]), Path(seg2["out_mp4"])], OUT_DIR / "walk_B_keypose_inbetween.mp4")
        res_b = {
            "wall_s": round(time.time() - t_b0, 2),
            "peak_vram_mb": max(z_vram, seg1["peak_vram_mb"], seg2["peak_vram_mb"]),
            "out_mp4": str(OUT_DIR / "walk_B_keypose_inbetween.mp4"),
        }
        print("[APPROACH B] Done:", res_b, flush=True)

        # Approach C: Direct Animation via Existing Wan 2.2 I2V Backend
        print("[APPROACH C] Running Wan 2.2 Direct I2V walk (57 frames)...", flush=True)
        res_c = _run_wan_job(
            8192, plate_walk_start, OUT_DIR / "walk_C_wan_direct.mp4",
            f"2D hand-painted cartoon animation, {BARNABY_IDENTITY}, the badger turns gently toward the right and walks naturally across the studio floor from left to right with bouncy weight transfer, clear footfalls touching the ground, swinging arms, subtle belly and apron bounce, locked-off fixed camera",
            length=57, seed=901, end_png=None,
        )
        print("[APPROACH C] Done:", res_c, flush=True)
    finally:
        comfy_proc.terminate()
        try:
            comfy_proc.wait(timeout=10)
        except Exception:
            comfy_proc.kill()

    # Build Side-by-Side A/B/C Video & 15-Frame Contact Sheet!
    sbs_mp4 = _make_side_by_side_mp4(
        [
            ("A: Baseline Rig", OUT_DIR / "walk_A_baseline.mp4"),
            ("B: KeyPoses + Wan FLF2V", OUT_DIR / "walk_B_keypose_inbetween.mp4"),
            ("C: Wan 2.2 Direct I2V", OUT_DIR / "walk_C_wan_direct.mp4"),
        ],
        OUT_DIR / "walk_ABC_side_by_side.mp4",
    )
    sheet_jpg = _make_comparison_sheet(
        [
            ("A: Baseline Rig", OUT_DIR / "walk_A_baseline.mp4"),
            ("B: KeyPoses + FLF2V", OUT_DIR / "walk_B_keypose_inbetween.mp4"),
            ("C: Wan Direct I2V", OUT_DIR / "walk_C_wan_direct.mp4"),
        ],
        ART_DIR / "benchmark_walk_ABC_audit.jpg",
        n_cols=5,
    )

    summary = {
        "phase": "walk_ABC",
        "A_baseline": res_a,
        "B_keypose_flf2v": res_b,
        "C_wan_direct": res_c,
        "side_by_side_mp4": str(sbs_mp4),
        "audit_sheet": str(sheet_jpg),
    }
    (OUT_DIR / "phase1_walk_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PHASE 1 (WALK A/B/C) COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


# ----------------------------------------------------------------------------
# PHASE 2: Remaining 4 Tests (Turn, Jump, Object Interaction, Emotional Acting)
# ----------------------------------------------------------------------------

REMAINING_TESTS = [
    {
        "id": "02_turn",
        "label": "Turn (Front -> Side -> Front)",
        "x_norm": 0.50,
        "with_object": False,
        "prompt": (
            f"2D hand-painted cartoon animation, {BARNABY_IDENTITY}, standing in place on the studio floor, "
            "the badger smoothly turns his entire body from front-facing to a clear side profile facing right, "
            "pauses briefly showing his rounded back and side snout silhouette, then smoothly turns back to front-facing, "
            "feet pivoting naturally on the ground plane, locked-off fixed static camera"
        ),
        "seed": 911,
    },
    {
        "id": "03_jump",
        "label": "Jump (Crouch -> Leap -> Land)",
        "x_norm": 0.50,
        "with_object": False,
        "prompt": (
            f"2D hand-painted cartoon animation, {BARNABY_IDENTITY}, standing in the center of the studio floor, "
            "the badger crouches low with knees bent and arms pulled back in anticipation, then springs upward into a joyful "
            "high vertical jump with stretched body and arms raised in mid-air, then lands softly back on the ground plane "
            "with squash-and-stretch knee bend and apron bounce before recovering upright, locked-off fixed static camera"
        ),
        "seed": 922,
    },
    {
        "id": "04_pickup",
        "label": "Object Interaction (Bend & Pick Up)",
        "x_norm": 0.44,
        "with_object": True,
        "prompt": (
            f"2D hand-painted cartoon animation, {BARNABY_IDENTITY}, noticing the small terracotta flower pot sitting on the studio floor "
            "in front of him, the badger bends down gracefully at the waist and knees, reaches both paws down to grasp the small pot firmly, "
            "and stands back upright holding the pot happily in both paws with natural weight shift, locked-off fixed static camera"
        ),
        "seed": 933,
    },
    {
        "id": "05_emotion",
        "label": "Emotional Acting (Neutral -> Surprise -> Laugh)",
        "x_norm": 0.50,
        "with_object": False,
        "prompt": (
            f"2D hand-painted cartoon animation, {BARNABY_IDENTITY}, starting with a calm neutral expression on the studio floor, "
            "the badger suddenly gasps in wide-eyed surprise with raised eyebrows, open mouth, and paws lifting up in a slight recoil, "
            "then bursts into hearty full-body joyful laughter, head tilting back, shoulders shaking, belly bouncing, and eyes crinkling happily, "
            "locked-off fixed static camera"
        ),
        "seed": 944,
    },
]


def run_phase_remaining(winning_approach: str = "C") -> None:
    print(f"\n=== ISOLATED CHARACTER ANIMATION BENCHMARK — PHASE 2: REMAINING 4 TESTS (Approach {winning_approach}) ===", flush=True)
    phase1 = json.loads((OUT_DIR / "phase1_walk_results.json").read_text(encoding="utf-8"))
    results: dict[str, Any] = {"winning_approach": winning_approach, "tests": {}}

    comfy_proc = _start_comfy(port=8192)
    try:
        for tspec in REMAINING_TESTS:
            tid = tspec["id"]
            plate_p = _create_barnaby_studio_plate(
                OUT_DIR / f"plate_{tid}.png", x_norm=tspec["x_norm"], with_small_object=tspec["with_object"]
            )
            out_mp4 = OUT_DIR / f"{tid}_{winning_approach}.mp4"
            print(f"[TEST {tid}] Running Wan 2.2 Direct I2V ({tspec['label']})...", flush=True)
            res = _run_wan_job(8192, plate_p, out_mp4, tspec["prompt"], length=57, seed=tspec["seed"])
            results["tests"][tid] = {**tspec, **res}
            print(f"[TEST {tid}] Done in {res['wall_s']}s (peak VRAM {res['peak_vram_mb']} MB)", flush=True)
    finally:
        comfy_proc.terminate()
        try:
            comfy_proc.wait(timeout=10)
        except Exception:
            comfy_proc.kill()

    # Build 20-frame contact sheet covering ALL 4 remaining tests!
    rem_rows = [(t["label"], Path(results["tests"][t["id"]]["out_mp4"])) for t in REMAINING_TESTS]
    rem_sheet = _make_comparison_sheet(rem_rows, ART_DIR / "benchmark_remaining_4tests_audit.jpg", n_cols=5)
    results["remaining_audit_sheet"] = str(rem_sheet)

    # Upload all benchmark deliverables to Google Drive for human review!
    from yt_autopilot.clients.gdrive import upload_to_drive
    from yt_autopilot.config import GDRIVE_FOLDERS

    uploads: dict[str, str] = {}
    upload_list = [
        ("walk_ABC_side_by_side", OUT_DIR / "walk_ABC_side_by_side.mp4"),
        ("walk_A_baseline", OUT_DIR / "walk_A_baseline.mp4"),
        ("walk_B_keypose_inbetween", OUT_DIR / "walk_B_keypose_inbetween.mp4"),
        ("walk_C_wan_direct", OUT_DIR / "walk_C_wan_direct.mp4"),
    ] + [(f"{t['id']}_{winning_approach}", Path(results["tests"][t["id"]]["out_mp4"])) for t in REMAINING_TESTS]

    for key, fpath in upload_list:
        did = upload_to_drive(fpath, GDRIVE_FOLDERS["queue"])
        uploads[key] = f"https://drive.google.com/file/d/{did}/view"
        time.sleep(0.8)

    results["drive_links"] = uploads
    results["phase1_walk"] = phase1
    (OUT_DIR / "phase2_full_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== PHASE 2 (ALL 5 ANIMATION TESTS) COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["walk", "remaining"], required=True)
    ap.add_argument("--winner", default="C")
    args = ap.parse_args()
    if args.phase == "walk":
        run_phase_walk()
    else:
        run_phase_remaining(args.winner)
