"""Installed CLIP component/reference and scene evidence; local weights only."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

from scripts.experiments.resource_monitor import ResourceMonitor
from scripts.run_p051_isolated import OUT


def main():
    from lov_anim.director import unload_gemma

    unload_gemma()
    import open_clip
    import torch
    from PIL import Image

    weight = Path(
        "/home/viki/.cache/huggingface/hub/models--apple--DFN5B-CLIP-ViT-H-14-384/snapshots/01b771ed0d1395ca5ffdd279897d665ebe00dfd2/open_clip_pytorch_model.bin"
    )
    started = time.perf_counter()
    with ResourceMonitor(OUT / "clip_resources.json") as monitor:
        monitor.stage = "load_installed_CLIP"
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14-quickgelu",
            pretrained=str(weight),
            force_image_size=378,
            device="cuda",
            precision="fp16",
        )
        model.eval()
        tokenizer = open_clip.get_tokenizer("ViT-H-14-quickgelu")
        texts = [
            "a painted cartoon fairy with wings wearing a blue coat",
            "a painted cartoon badger wearing an apron",
            "a human person with arms and hands",
            "a wrapped gift or present",
            "a small terracotta flowerpot",
            "a distorted cartoon character with extra limbs",
        ]
        with torch.inference_mode():
            te = model.encode_text(tokenizer(texts).cuda())
            te = te / te.norm(dim=-1, keepdim=True)
        inputs = json.loads((OUT / "embedding_inputs.json").read_text())
        embeddings = []
        ids = []
        monitor.stage = "all_frame_component_and_scene_embeddings"
        for start in range(0, len(inputs), 6):
            batch = inputs[start : start + 6]
            images = (
                torch.stack([preprocess(Image.open(r["path"]).convert("RGB")) for r in batch]).cuda().half()
            )
            with torch.inference_mode():
                e = model.encode_image(images)
                e = e / e.norm(dim=-1, keepdim=True)
            embeddings.append(e.cpu().float().numpy())
            ids.extend(r["id"] for r in batch)
            if start % 120 == 0:
                print(f"[P051] CLIP {start}/{len(inputs)}", flush=True)
        import numpy as np

        np.savez_compressed(
            OUT / "clip_embeddings.npz",
            ids=np.array(ids),
            image=np.concatenate(embeddings),
            text=te.cpu().float().numpy(),
        )
        (OUT / "clip_timing.json").write_text(
            json.dumps(
                {
                    "wall_s": time.perf_counter() - started,
                    "images": len(inputs),
                    "model": str(weight),
                    "texts": texts,
                    "new_downloads": 0,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
