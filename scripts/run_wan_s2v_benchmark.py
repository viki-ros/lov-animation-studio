"""Track 2 — Isolated 4-Second Audio-Conditioned Facial Animation Benchmark (Wan 2.2 S2V).

Verifies ACTUAL Wan2.2-S2V-14B-Q4_K_M + Wav2Vec2 compatibility, 16 GB VRAM feasibility,
phoneme-to-audio lip-sync alignment, character identity, facial expressiveness, and gouache
texture preservation on Barnaby's exact close-up plate + Orpheus 3B voice line.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from lov_anim.wan22_backend import (
    COMFY_DIR,
    T5_CLIP_NAME,
    VAE_NAME,
    _gpu_vram_used_mb,
)
from scripts.run_char_anim_benchmark import _make_side_by_side_mp4, _start_comfy
from scripts.run_wan_control_benchmark import (
    BARNABY_DESC,
    GROVE_DESC,
    _measure_lipsync_correlation,
)

ROOT = Path(__file__).resolve().parents[1]
CTRL_DIR = ROOT.parent / "output" / "wan_control_benchmark"
OUT_DIR = ROOT.parent / "output" / "wan_s2v_benchmark"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

S2V_GGUF = "Wan2.2-S2V-14B-Q4_K_M.gguf"
WAV2VEC_NAME = "wav2vec2_large_english_fp16.safetensors"

YTA_SRC = "/home/viki/.gemini/antigravity/scratch/yt_autopilot/src"
if YTA_SRC not in sys.path:
    sys.path.append(YTA_SRC)

NEG_S2V = (
    "blurry, smudged, morphing face, 3D render, photorealistic, extra eyes, double mouth, "
    "warped teeth, text, watermark, camera movement, static frozen mouth, low quality"
)


def _build_s2v_workflow(
    img_name: str,
    audio_name: str,
    prompt: str,
    width: int,
    height: int,
    length: int,
    seed: int,
    prefix: str,
    steps: int = 14,
    cfg: float = 4.5,
) -> dict[str, Any]:
    return {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": T5_CLIP_NAME, "type": "wan", "device": "cpu"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
        "3": {"class_type": "LoadImage", "inputs": {"image": img_name}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": NEG_S2V}},
        "6": {"class_type": "LoadAudio", "inputs": {"audio": audio_name}},
        "7": {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": WAV2VEC_NAME}},
        "8": {"class_type": "AudioEncoderEncode", "inputs": {"audio_encoder": ["7", 0], "audio": ["6", 0]}},
        "9": {
            "class_type": "WanSoundImageToVideo",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["2", 0],
                "width": width,
                "height": height,
                "length": length,
                "batch_size": 1,
                "audio_encoder_output": ["8", 0],
                "ref_image": ["3", 0],
            },
        },
        "10": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": S2V_GGUF}},
        "11": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["10", 0], "shift": 8.0}},
        "12": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["11", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["9", 0],
                "negative": ["9", 1],
                "latent_image": ["9", 2],
                "denoise": 1.0,
            },
        },
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["2", 0]}},
        "14": {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": prefix}},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref_img = CTRL_DIR / "plate_test3_closeup.png"
    voice_wav = CTRL_DIR / "test3_barnaby_voice.wav"
    i2v_ref_mp4 = CTRL_DIR / "test3_facial_lipsync.mp4"

    # Verify downloaded models exist
    unet_p = COMFY_DIR / "models" / "unet" / S2V_GGUF
    aud_p = COMFY_DIR / "models" / "audio_encoders" / WAV2VEC_NAME
    if not unet_p.is_file() or not aud_p.is_file():
        raise FileNotFoundError(f"Missing S2V weights: unet={unet_p.is_file()}, wav2vec={aud_p.is_file()}")

    print("\n=== TRACK 2: ISOLATED 4-SECOND AUDIO-CONDITIONED WAN 2.2 S2V BENCHMARK ===", flush=True)
    in_dir = COMFY_DIR / "input"
    out_comfy = COMFY_DIR / "output"
    in_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = f"s2v_{int(time.time()) % 100000}"
    img_name = f"{ts_tag}_ref.png"
    aud_name = f"{ts_tag}_voice.wav"
    shutil.copy2(ref_img, in_dir / img_name)
    shutil.copy2(voice_wav, in_dir / aud_name)

    prompt = (
        f"2D hand-painted gouache cartoon animation close-up portrait of {BARNABY_DESC} {GROVE_DESC}, "
        "Barnaby speaks warmly and expressively directly synchronized to his voice, clear natural painted mouth "
        "movements, animated expressive eyebrows, gentle blinking eyes, warm head nods, preserving exact gouache "
        "brushstrokes and character identity, locked-off fixed static camera"
    )

    comfy = _start_comfy(port=8193)
    t0 = time.time()
    peak_vram = _gpu_vram_used_mb()
    prefix = f"lov_{ts_tag}"
    try:
        wf = _build_s2v_workflow(img_name, aud_name, prompt, width=768, height=448, length=65, seed=2101, prefix=prefix, steps=14, cfg=4.5)
        req = urllib.request.Request(
            "http://127.0.0.1:8193/prompt",
            data=json.dumps({"prompt": wf}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            pid = json.loads(resp.read().decode("utf-8"))["prompt_id"]

        deadline = time.time() + 900
        while time.time() < deadline:
            peak_vram = max(peak_vram, _gpu_vram_used_mb())
            with urllib.request.urlopen(f"http://127.0.0.1:8193/history/{pid}", timeout=10) as r:
                hist = json.loads(r.read().decode("utf-8"))
            if pid in hist:
                entry = hist[pid]
                if (entry.get("status") or {}).get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI Wan S2V error: {entry.get('status')}")
                break
            time.sleep(2.0)
    finally:
        comfy.terminate()
        try:
            comfy.wait(timeout=10)
        except Exception:
            comfy.kill()

    wall_s = round(time.time() - t0, 2)
    imgs = sorted(out_comfy.glob(f"{prefix}_*.png"))
    if not imgs:
        raise RuntimeError(f"No Wan S2V frames found for {prefix}")

    tmp_seq = OUT_DIR / f"_seq_{ts_tag}"
    tmp_seq.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(imgs):
        shutil.copy2(p, tmp_seq / f"f_{i:04d}.png")
        p.unlink(missing_ok=True)
    (in_dir / img_name).unlink(missing_ok=True)
    (in_dir / aud_name).unlink(missing_ok=True)

    s2v_silent = OUT_DIR / "barnaby_wan_s2v_silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", "16", "-i", str(tmp_seq / "f_%04d.png"),
            "-vf", "scale=832:480:flags=lanczos", "-r", "24",
            "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
            str(s2v_silent),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    shutil.rmtree(tmp_seq, ignore_errors=True)

    s2v_mp4 = OUT_DIR / "barnaby_wan_s2v_4s.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(s2v_silent), "-i", str(voice_wav),
            "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(s2v_mp4),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

    # Measure real mouth-to-audio correlation!
    s2v_corr = _measure_lipsync_correlation(s2v_mp4, voice_wav)
    i2v_corr = _measure_lipsync_correlation(i2v_ref_mp4, voice_wav)
    print(f"[WAN S2V] Done in {wall_s}s | peak VRAM={peak_vram:.1f} MB | S2V r={s2v_corr['pearson_r']} vs I2V r={i2v_corr['pearson_r']}", flush=True)

    # Side-by-side comparison (Text-Conditioned Wan I2V vs Audio-Conditioned Wan 2.2 S2V, with audio!)
    sbs_silent = OUT_DIR / "i2v_vs_s2v_silent.mp4"
    _make_side_by_side_mp4(
        [
            (f"Wan I2V Text-Only (r={i2v_corr['pearson_r']})", i2v_ref_mp4),
            (f"Wan 2.2 S2V Audio-Driven (r={s2v_corr['pearson_r']})", s2v_mp4),
        ],
        sbs_silent,
    )
    sbs_mp4 = OUT_DIR / "comparison_i2v_vs_s2v_lipsync.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(sbs_silent), "-i", str(voice_wav),
            "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(sbs_mp4),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

    # 10-frame visual audit sheet comparing I2V vs S2V
    rows = [
        ("Wan I2V (Text-Only)", i2v_ref_mp4, [0.3, 1.0, 1.8, 2.7, 3.5]),
        ("Wan 2.2 S2V (Audio-Driven)", s2v_mp4, [0.3, 1.0, 1.8, 2.7, 3.5]),
    ]
    tw, th, pad, hh = 360, 208, 8, 24
    canvas = Image.new("RGB", (5 * tw + 6 * pad, 2 * (th + hh + pad) + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    tmp = OUT_DIR / "_audit"
    tmp.mkdir(exist_ok=True)
    for r, (lbl, mp4, stamps) in enumerate(rows):
        for c, ts in enumerate(stamps):
            fp = tmp / f"r{r}_c{c}.jpg"
            subprocess.run(["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4), "-frames:v", "1", "-q:v", "2", str(fp)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            x, y = pad + c * (tw + pad), pad + r * (th + hh + pad)
            draw.rectangle([x, y, x + tw, y + hh], fill=(30, 34, 44))
            draw.text((x + 8, y + 5), f"{lbl} | t={ts:.1f}s", fill=(242, 242, 242))
            canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    audit_jpg = ART_DIR / "wan_s2v_vs_i2v_audit.jpg"
    canvas.save(audit_jpg, quality=92)

    from yt_autopilot.clients.gdrive import upload_to_drive
    from yt_autopilot.config import GDRIVE_FOLDERS

    uploads = {}
    for key, fp in [
        ("comparison_i2v_vs_s2v", sbs_mp4),
        ("barnaby_wan_s2v_4s", s2v_mp4),
        ("wan_s2v_vs_i2v_audit", audit_jpg),
    ]:
        did = upload_to_drive(fp, GDRIVE_FOLDERS["queue"])
        uploads[key] = f"https://drive.google.com/file/d/{did}/view"
        time.sleep(0.8)

    summary = {
        "wall_s": wall_s,
        "peak_vram_mb": round(peak_vram, 1),
        "frames_raw": len(imgs),
        "s2v_lipsync_telemetry": s2v_corr,
        "i2v_lipsync_telemetry": i2v_corr,
        "audit_sheet": str(audit_jpg),
        "drive_links": uploads,
    }
    (OUT_DIR / "wan_s2v_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRACK 2 (WAN 2.2 S2V AUDIO-CONDITIONED BENCHMARK) COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
