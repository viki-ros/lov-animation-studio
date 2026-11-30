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
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation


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


def _extract_one(model, tfm, inp_dtype, mp4_path: Path, out_dir: Path, max_frames: int = 84) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(mp4_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames_rgb: list[np.ndarray] = []
    while len(frames_rgb) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb:
        raise RuntimeError(f"No frames read from {mp4_path}")

    h, w = frames_rgb[0].shape[:2]
    raw_alphas: list[np.ndarray] = []
    for rgb in frames_rgb:
        im = Image.fromarray(rgb)
        inp = tfm(im).unsqueeze(0).to("cuda", dtype=inp_dtype)
        with torch.no_grad():
            pred = model(inp)[-1].sigmoid().float().cpu()[0, 0].numpy()
        a_u8 = np.clip(cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0, 0, 255).astype(np.uint8)
        # Keep only largest connected foreground component (eliminates stray studio shadow specks!)
        num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats((a_u8 > 90).astype(np.uint8), connectivity=8)
        if num_lbl > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            best_lbl = 1 + int(np.argmax(areas))
            keep = (lbls == best_lbl).astype(np.uint8) * 255
            keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
            a_u8 = cv2.bitwise_and(a_u8, keep)
        raw_alphas.append(a_u8)

    # Temporal alpha stabilization: 3-frame weighted average (0.20, 0.60, 0.20) suppresses edge chatter!
    n = len(raw_alphas)
    stab_alphas: list[np.ndarray] = []
    alpha_deltas: list[float] = []
    for i in range(n):
        a_prev = raw_alphas[max(0, i - 1)].astype(np.float32)
        a_curr = raw_alphas[i].astype(np.float32)
        a_next = raw_alphas[min(n - 1, i + 1)].astype(np.float32)
        blended = np.clip(0.20 * a_prev + 0.60 * a_curr + 0.20 * a_next, 0, 255).astype(np.uint8)
        stab_alphas.append(blended)
        if i > 0:
            alpha_deltas.append(float(np.mean(np.abs(blended.astype(np.float32) - stab_alphas[i - 1].astype(np.float32)))))

    # Compute per-frame foot anchor & save tightly cropped, foot-normalized 440x440 RGBA frames!
    canvas_sz = 440
    meta_frames = []
    # Smooth foot_y across clip so grounded contact doesn't micro-jitter (preserve real jump lifts!)
    raw_feet = []
    for a_u8 in stab_alphas:
        ys, xs = np.where(a_u8 > 80)
        if len(xs) > 50:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            # Foot center X = median X of bottom 15% of character silhouette
            bot_mask = ys >= (y1 - max(8, int((y1 - y0) * 0.15)))
            fx = float(np.median(xs[bot_mask])) if np.any(bot_mask) else (x0 + x1) * 0.5
            raw_feet.append((fx, float(y1), x0, y0, x1, y1))
        else:
            raw_feet.append((w * 0.5, h * 0.85, 0, 0, w - 1, h - 1))

    # Ground baseline = 85th percentile of foot Y (lowest on screen = standing on ground)
    ground_ref_y = float(np.percentile([f[1] for f in raw_feet], 85))
    char_ref_h = float(np.median([max(40, f[5] - f[3]) for f in raw_feet]))
    scale = (canvas_sz * 0.72) / max(1.0, char_ref_h)

    for i, (rgb, a_u8, (fx, fy, x0, y0, x1, y1)) in enumerate(zip(frames_rgb, stab_alphas, raw_feet)):
        rgba = _decontaminate_rgba(rgb, a_u8)
        crop = Image.fromarray(rgba[y0 : y1 + 1, x0 : x1 + 1], mode="RGBA")
        nw = max(1, int(round(crop.width * scale)))
        nh = max(1, int(round(crop.height * scale)))
        resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

        # Place character on 440x440 canvas with foot center horizontally at x=220
        # and vertically lifted above ground_ref_y (so jumps naturally rise & landings sit at y=405!)
        tile = Image.new("RGBA", (canvas_sz, canvas_sz), (0, 0, 0, 0))
        foot_in_crop_x = (fx - x0) * scale
        lift_px = max(0.0, (ground_ref_y - fy) * scale)
        px = int(round(canvas_sz * 0.5 - foot_in_crop_x))
        py = int(round(canvas_sz * 0.92 - nh - lift_px))
        tile.paste(resized, (px, py), resized)
        fname = f"f_{i:04d}.png"
        tile.save(out_dir / fname)
        meta_frames.append({
            "file": fname,
            "src_foot_x_norm": round(fx / w, 4),
            "src_foot_y_norm": round(fy / h, 4),
            "lift_px": round(lift_px, 1),
        })

    meta = {
        "asset_id": out_dir.name,
        "source_mp4": str(mp4_path),
        "fps": round(fps, 2),
        "num_frames": n,
        "duration_s": round(n / fps, 3),
        "canvas_size": canvas_sz,
        "foot_anchor_norm": [0.5, 0.92],
        "mean_temporal_alpha_delta": round(float(np.mean(alpha_deltas)) if alpha_deltas else 0.0, 2),
        "extract_wall_s": round(time.time() - t0, 2),
        "frames": meta_frames,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[EXTRACT] {out_dir.name}: {n} RGBA frames in {meta['extract_wall_s']}s (alpha_delta={meta['mean_temporal_alpha_delta']})", flush=True)
    return meta


def main() -> None:
    jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(f"[EXTRACT_WORKER] Loading BiRefNet for {len(jobs)} motion assets...", flush=True)
    model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)
    model.to("cuda").eval()
    inp_dtype = next(model.parameters()).dtype
    tfm = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    results = []
    try:
        for j in jobs:
            meta = _extract_one(model, tfm, inp_dtype, Path(j["mp4_path"]), Path(j["out_dir"]), int(j.get("max_frames", 84)))
            results.append(meta)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    Path(sys.argv[2]).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
