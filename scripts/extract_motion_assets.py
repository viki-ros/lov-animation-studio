"""Temporally Stable Transparent Motion Asset Extractor (BiRefNet + Temporal Alpha Filter + Foot Anchor).

Runs inside `.studio_ai_venv` (GPU) to convert any studio-background Wan 2.2 MP4 clip into a
reusable, transparent, halo-free RGBA motion asset with per-frame foot-anchor tracking.

Usage:
  .studio_ai_venv/bin/python scripts/extract_motion_assets.py <jobs.json>
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _decontaminate_rgba(rgb: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
    """Eliminates cream studio fringe via 2px alpha erosion + interior RGB Telea bleed."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.erode(alpha_u8, kernel, iterations=1)
    solid = (eroded > 215).astype(np.uint8)
    rim = ((alpha_u8 > 14) & (solid == 0)).astype(np.uint8) * 255
    clean_rgb = rgb.copy()
    if np.any(rim):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, rim, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        clean_rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
    soft_a = cv2.GaussianBlur(eroded, (3, 3), 0)
    return np.dstack([clean_rgb, soft_a])


def _segment_one(model, tfm, inp_dtype, mp4_path: Path, max_frames: int | None = None) -> dict:
    cap = cv2.VideoCapture(str(mp4_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames_rgb = []
    while max_frames is None or len(frames_rgb) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb or fps <= 0:
        raise RuntimeError(f"No valid frames read from {mp4_path}")
    h, w = frames_rgb[0].shape[:2]
    import torch

    raw_alphas: list[np.ndarray] = []
    for rgb in frames_rgb:
        im = Image.fromarray(rgb)
        inp = tfm(im).unsqueeze(0).to("cuda", dtype=inp_dtype)
        with torch.no_grad():
            pred = model(inp)[-1].sigmoid().float().cpu()[0, 0].numpy()
        a_u8 = np.clip(cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0, 0, 255).astype(
            np.uint8
        )
        # Keep only largest connected foreground component (eliminates stray studio shadow specks!)
        num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(
            (a_u8 > 90).astype(np.uint8), connectivity=8
        )
        if num_lbl > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_lbl = 1 + int(np.argmax(areas))
            keep = (lbls == best_lbl).astype(np.uint8) * 255
            keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
            a_u8 = cv2.bitwise_and(a_u8, keep)
        raw_alphas.append(a_u8)

    return {"rgb": frames_rgb, "alphas": raw_alphas, "fps": fps}


def _save_registered(segmented: dict, job: dict, canonical_height: float) -> dict:
    from lov_anim.motion_assets import registration_plan

    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    alphas, rgbs, fps = segmented["alphas"], segmented["rgb"], segmented["fps"]
    registration, frames = registration_plan(
        alphas, fps, canonical_height, job.get("root_mode", "stationary")
    )
    x0, y0, x1, y1 = registration["union_box"]
    for i, (rgb, alpha) in enumerate(zip(rgbs, alphas, strict=True)):
        rgba = _decontaminate_rgba(rgb, alpha)
        name = f"f_{i:04d}.png"
        # Direct RGBA save: pasting with its own alpha would square transparency.
        Image.fromarray(rgba[y0:y1, x0:x1]).save(out_dir / name)
        frames[i].update(file=name, source_time_s=i / fps * float(job.get("playback_speed", 1)))
    meta = {
        "asset_id": out_dir.name,
        "source_mp4": job.get("source_mp4", job["mp4_path"]),
        "prepared_mp4": job["mp4_path"],
        "source_fps": float(job.get("native_fps", 16)),
        "fps": fps,
        "num_frames": len(frames),
        "duration_s": float(job.get("duration_s", len(frames) / fps)),
        "playback_speed": float(job.get("playback_speed", 1)),
        "registration": registration,
        "frames": frames,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"[EXTRACT] {out_dir.name}: {len(frames)} fixed-union RGBA frames; canonical_h={canonical_height:.2f}",
        flush=True,
    )
    return meta


def main() -> None:
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    from lov_anim.director import unload_gemma
    from lov_anim.motion_assets import measure_silhouette, prepare_cadence

    jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for job in jobs:
        if not job.get("prepared_cadence"):
            source = Path(job["mp4_path"])
            prepared = Path(job["out_dir"]).parent / "prepared" / (Path(job["out_dir"]).name + ".mkv")
            span = prepare_cadence(
                source,
                prepared,
                native_fps=float(job.get("native_fps", 16)),
                speed=float(job.get("playback_speed", 1)),
                duration_s=job.get("duration_s"),
            )
            job.update(source_mp4=str(source), mp4_path=str(prepared), prepared_cadence=True, duration_s=span)
    unload_gemma()  # Mandatory before model loading; never share the 16GB budget.
    print(f"[EXTRACT_WORKER] Loading BiRefNet for {len(jobs)} motion assets...", flush=True)
    model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)
    model.to("cuda").eval()
    inp_dtype = next(model.parameters()).dtype
    tfm = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    segmented = []
    t0 = time.time()
    try:
        for job in jobs:
            segmented.append(
                _segment_one(model, tfm, inp_dtype, Path(job["mp4_path"]), job.get("max_frames"))
            )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    # One character scale, measured from initial reference poses across its clips.
    heights = {}
    for job, clip in zip(jobs, segmented, strict=True):
        actor = job.get("actor", Path(job["out_dir"]).name)
        m = measure_silhouette(clip["alphas"][0])
        heights.setdefault(actor, []).append(m[5] - m[3] + 1)
    results = []
    for job, clip in zip(jobs, segmented, strict=True):
        actor = job.get("actor", Path(job["out_dir"]).name)
        height = float(job.get("canonical_height_px") or np.median(heights[actor]))
        results.append(_save_registered(clip, job, height))
    Path(sys.argv[2]).write_text(json.dumps(results, indent=2))
    print(f"[EXTRACT_WORKER] Completed in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    main()
