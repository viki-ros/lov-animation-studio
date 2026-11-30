"""Controlled CLIP global baseline with full image letterboxing, no edge crop."""

import json
import os
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

from scripts.experiments.p051.monitor import StageMonitor
from scripts.run_p051_isolated import OUT


def main():
    from lov_anim.director import unload_gemma

    unload_gemma()
    import numpy as np
    import open_clip
    import torch
    from PIL import Image, ImageOps

    weights = "/home/viki/.cache/huggingface/hub/models--apple--DFN5B-CLIP-ViT-H-14-384/snapshots/01b771ed0d1395ca5ffdd279897d665ebe00dfd2/open_clip_pytorch_model.bin"
    started = time.perf_counter()
    inputs = [r for r in json.loads((OUT / "embedding_inputs.json").read_text()) if r["id"].endswith("_full")]
    with StageMonitor(OUT / "fullcanvas_clip_resources.json") as monitor:
        monitor.stage = "load_existing_CLIP"
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14-quickgelu", pretrained=weights, force_image_size=378, device="cuda", precision="fp16"
        )
        model.eval()
        values = []
        ids = []
        (OUT / "CLIP_PREPROCESS.txt").write_text(
            str(preprocess) + "\nFull-canvas baseline pads to378x378 before this transform.\n"
        )
        monitor.stage = "full_canvas_letterboxed_scene_embeddings"
        for start in range(0, len(inputs), 6):
            batch = inputs[start : start + 6]
            images = []
            for r in batch:
                image = Image.open(r["path"]).convert("RGB")
                padded = ImageOps.pad(image, (378, 378), color="#a0a0a0")
                images.append(preprocess(padded))
            tensor = torch.stack(images).cuda().half()
            with torch.inference_mode():
                e = model.encode_image(tensor)
                e /= e.norm(dim=-1, keepdim=True)
            values.append(e.cpu().float().numpy())
            ids.extend(r["id"] for r in batch)
        np.savez_compressed(
            OUT / "fullcanvas_embeddings.npz", ids=np.array(ids), image=np.concatenate(values)
        )
    (OUT / "fullcanvas_clip_timing.json").write_text(
        json.dumps(
            {
                "wall_s": time.perf_counter() - started,
                "frames": len(inputs),
                "padding": "entire832x480 frame contained in378x378 square before model preprocessing",
                "model": weights,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
