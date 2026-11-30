"""Isolated reference-sheet crop and offline BiRefNet extraction; no generation."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--crop", type=int, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    from lov_anim.director import unload_gemma
    from scripts.experiments.resource_monitor import ResourceMonitor

    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.input, args.output / "original_sheet.png")
    started = time.perf_counter()
    with ResourceMonitor(args.output / "extraction_resource_samples.json") as monitor:
        monitor.stage = "unload_and_check"
        unload_gemma()
        free = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
            ).splitlines()[0]
        )
        if free < 8000:
            raise RuntimeError(f"GPU busy: {free} MiB free; no other jobs will be terminated")
        monitor.stage = "cached_birefnet"
        model = (
            AutoModelForImageSegmentation.from_pretrained(
                "ZhengPeng7/BiRefNet", trust_remote_code=True, local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        source = Image.open(args.input).convert("RGB").crop(args.crop)
        source.save(args.output / "reference_crop.png")
        tfm = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        tensor = tfm(source).unsqueeze(0).to("cuda", dtype=next(model.parameters()).dtype)
        with torch.inference_mode():
            alpha = model(tensor)[-1].sigmoid().float().cpu()[0, 0].numpy()
        mask = Image.fromarray((alpha * 255).clip(0, 255).astype(np.uint8)).resize(
            source.size, Image.Resampling.LANCZOS
        )
        rgba = source.convert("RGBA")
        rgba.putalpha(mask)
        rgba.save(args.output / "source.png")
        del model, tensor
        torch.cuda.empty_cache()
    metrics = {
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "crop_xyxy": args.crop,
        "size": list(source.size),
        "wall_s": time.perf_counter() - started,
        "cuda_max_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "new_model_downloads": 0,
        "diffusion_jobs": 0,
        "method": "offline cached BiRefNet; crop coordinates are experimental asset annotations",
    }
    (args.output / "extraction_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
