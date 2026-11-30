"""Isolated GPU Worker for Depth-Anything-V2 monocular depth estimation.

Runs inside .studio_ai_venv to split any painted environment into true 2.5D parallax planes.
Usage: .studio_ai_venv/bin/python depth_layer_worker.py <input.png> <out_depth.png>
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: depth_layer_worker.py <input.png> <out_depth.png>")
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_id = "depth-anything/Depth-Anything-V2-Small-hf"
    print(f"[DEPTH_WORKER] Loading {model_id} for {in_path.name}...", flush=True)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to("cuda").eval()
    try:
        im = Image.open(in_path).convert("RGB")
        inputs = processor(images=im, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
            pred = outputs.predicted_depth
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(im.height, im.width), mode="bicubic", align_corners=False
        ).squeeze().float().cpu().numpy()
        p_min, p_max = float(pred.min()), float(pred.max())
        norm = (pred - p_min) / max(1e-6, p_max - p_min)
        depth_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(depth_u8, mode="L").save(out_path)
        print(f"[DEPTH_WORKER] Saved depth map {out_path.name} ({im.width}x{im.height})", flush=True)
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
