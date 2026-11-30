"""Isolated GPU Worker for Phase B Painted Assets (Z-Image-Turbo + BiRefNet).

Runs inside .studio_ai_venv so main app dependencies stay clean.
Usage: .studio_ai_venv/bin/python painted_factory_worker.py <jobs.json>
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _run_zimage(jobs: list[dict]) -> None:
    from diffusers import ZImageImg2ImgPipeline, ZImagePipeline

    t2i_jobs = [j for j in jobs if not (j.get("init_image") and Path(j["init_image"]).is_file())]
    i2i_jobs = [j for j in jobs if j.get("init_image") and Path(j["init_image"]).is_file()]

    if t2i_jobs:
        print(f"[PAINTED_WORKER] Loading Z-Image-Turbo (T2I) for {len(t2i_jobs)} plates...", flush=True)
        pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16)
        pipe.enable_model_cpu_offload()
        try:
            for j in t2i_jobs:
                out_p = Path(j["out_path"])
                if out_p.is_file() and out_p.stat().st_size > 20_000 and not j.get("force"):
                    print(f"[PAINTED_WORKER] Reuse {out_p.name}", flush=True)
                    continue
                out_p.parent.mkdir(parents=True, exist_ok=True)
                gen = torch.Generator("cuda").manual_seed(int(j.get("seed", 42)))
                w, h = int(j.get("width", 1024)), int(j.get("height", 1024))
                steps = int(j.get("steps", 9))
                img = pipe(
                    prompt=str(j["prompt"]),
                    height=h,
                    width=w,
                    num_inference_steps=steps,
                    guidance_scale=0.0,
                    generator=gen,
                ).images[0]
                img.save(out_p)
                print(f"[PAINTED_WORKER] Generated {out_p.name} ({w}x{h})", flush=True)
        finally:
            del pipe
            gc.collect()
            torch.cuda.empty_cache()

    if i2i_jobs:
        print(f"[PAINTED_WORKER] Loading Z-Image-Turbo (Img2Img) for {len(i2i_jobs)} ref-conditioned plates...", flush=True)
        i2i_pipe = ZImageImg2ImgPipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16)
        i2i_pipe.enable_model_cpu_offload()
        try:
            for j in i2i_jobs:
                out_p = Path(j["out_path"])
                if out_p.is_file() and out_p.stat().st_size > 20_000 and not j.get("force"):
                    print(f"[PAINTED_WORKER] Reuse {out_p.name}", flush=True)
                    continue
                out_p.parent.mkdir(parents=True, exist_ok=True)
                gen = torch.Generator("cuda").manual_seed(int(j.get("seed", 42)))
                w, h = int(j.get("width", 1024)), int(j.get("height", 1024))
                steps = int(j.get("steps", 9))
                ref_im = Image.open(j["init_image"]).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
                strength = float(j.get("strength", 0.45))
                i2i_steps = max(steps, int(j.get("i2i_steps", 12)))
                img = i2i_pipe(
                    prompt=str(j["prompt"]),
                    image=ref_im,
                    strength=strength,
                    height=h,
                    width=w,
                    num_inference_steps=i2i_steps,
                    guidance_scale=0.0,
                    generator=gen,
                ).images[0]
                img.save(out_p)
                print(
                    f"[PAINTED_WORKER] Ref-conditioned {out_p.name} ({w}x{h}, strength={strength:.2f}, ref={Path(j['init_image']).name})",
                    flush=True,
                )
        finally:
            del i2i_pipe
            gc.collect()
            torch.cuda.empty_cache()


def _run_birefnet(cutout_jobs: list[dict]) -> None:
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    if not cutout_jobs:
        return
    print(f"[PAINTED_WORKER] Loading BiRefNet for {len(cutout_jobs)} alpha extractions...", flush=True)
    model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)
    model.to("cuda").eval()
    tfm = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    try:
        for j in cutout_jobs:
            src_p = Path(j["out_path"])
            cut_p = Path(j["cutout_path"])
            if cut_p.is_file() and cut_p.stat().st_size > 20_000 and not j.get("force"):
                print(f"[PAINTED_WORKER] Reuse cutout {cut_p.name}", flush=True)
                continue
            im = Image.open(src_p).convert("RGB")
            ow, oh = im.size
            inp_dtype = next(model.parameters()).dtype
            inp = tfm(im).unsqueeze(0).to("cuda", dtype=inp_dtype)
            with torch.no_grad():
                preds = model(inp)[-1].sigmoid().float().cpu()[0, 0].numpy()
            mask_im = Image.fromarray((np.clip(preds, 0, 1) * 255).astype(np.uint8)).resize((ow, oh), Image.Resampling.LANCZOS)
            rgba = im.convert("RGBA")
            rgba.putalpha(mask_im)
            cut_p.parent.mkdir(parents=True, exist_ok=True)
            rgba.save(cut_p)
            print(f"[PAINTED_WORKER] Extracted alpha {cut_p.name}", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    jobs_path = Path(sys.argv[1])
    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    _run_zimage(jobs)
    cutout_jobs = [j for j in jobs if j.get("cutout_path")]
    _run_birefnet(cutout_jobs)
    print("[PAINTED_WORKER] ALL DONE.", flush=True)


if __name__ == "__main__":
    main()
