"""P051 offline feasibility orchestration, no full-scene rendering or production admission."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from scripts.experiments.p051.admission import components, reference_features, reference_match

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks/2026-11-28_P051_v001"
P05 = ROOT / "benchmarks/2026-11-28_P05_v001"
P03 = ROOT / "benchmarks/2026-11-28_P03_v001"
PREFIX = "2026-11-28_LOV_P051_v001"
DATASET = [
    ("partner_idle", P05, "char_a", "content_clear_provisional"),
    ("pip_offer", P03, "char_a", "content_clear_provisional"),
    ("pip_hop", P03, "char_a", "content_clear_provisional"),
    ("approach", P05, "char_b", "content_clear_provisional"),
    ("emotion", P03, "char_b", "content_clear_provisional"),
    ("pickup", P03, "char_b", "content_clear_provisional"),
    ("partner_react", P05, "char_a", "human_rejected_unauthorized_content"),
]


def neutral_crop(rgb, mask, size=378):
    y, x = np.where(mask)
    if not len(x):
        raise ValueError("empty crop")
    tile = rgb[y.min() : y.max() + 1, x.min() : x.max() + 1].copy()
    a = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
    tile = np.where(a[:, :, None], tile, 160).astype(np.uint8)
    image = Image.fromarray(tile)
    fit = ImageOps.contain(image, (size, size))
    canvas = Image.new("RGB", (size, size), "#a0a0a0")
    canvas.paste(fit, ((size - fit.width) // 2, (size - fit.height) // 2))
    return canvas


def prepare():
    started = time.perf_counter()
    (OUT / "embedding_inputs").mkdir(parents=True, exist_ok=True)
    registry = json.loads((ROOT / "docs/ASSET_REGISTRY.json").read_text())
    refs = {r["char_id"]: r for r in registry["characters"]}
    features = {}
    inputs = []
    for cid, r in refs.items():
        rgba = np.array(Image.open(r["canonical_rgba"]).convert("RGBA"))
        mask = rgba[:, :, 3] > 128
        features[cid] = reference_features(rgba[:, :, :3], mask)
        path = OUT / f"embedding_inputs/ref_{cid}.jpg"
        neutral_crop(rgba[:, :, :3], mask).save(path, quality=95)
        inputs.append({"id": f"ref_{cid}", "path": str(path)})
    records = []
    for key, base, cid, label in DATASET:
        z = np.load(base / f"segments/{key}.npz")
        rgb = z["rgb"]
        alpha = z["alpha"]
        for i, (im, a) in enumerate(zip(rgb, alpha, strict=True)):
            candidates = []
            for ident, mask, area in components(a):
                match, matrix = reference_match(features[cid], im, mask)
                eid = f"{key}_{i:03}_{ident}"
                path = OUT / f"embedding_inputs/{eid}.jpg"
                neutral_crop(im, mask).save(path, quality=94)
                inputs.append({"id": eid, "path": str(path)})
                candidates.append(
                    {
                        "id": ident,
                        "area": area,
                        "embedding_id": eid,
                        "matches": match,
                        "matrix": matrix.tolist() if matrix is not None else None,
                    }
                )
            eid = f"{key}_{i:03}_full"
            path = OUT / f"embedding_inputs/{eid}.jpg"
            Image.fromarray(im).save(path, quality=95)
            inputs.append({"id": eid, "path": str(path)})
            records.append(
                {
                    "clip": key,
                    "frame": i,
                    "canonical_id": cid,
                    "label": label,
                    "source": str(base / f"segments/{key}.npz"),
                    "full_embedding_id": eid,
                    "components": candidates,
                    "allowed_objects": ["terracotta pot"] if key == "pickup" else [],
                }
            )
        print(f"[P051] prepared entire {key}: {len(rgb)} frames", flush=True)
    (OUT / "embedding_inputs.json").write_text(json.dumps(inputs, indent=2))
    (OUT / "frame_components.json").write_text(json.dumps(records, indent=2))
    (OUT / "prepare_timing.json").write_text(
        json.dumps({"wall_s": time.perf_counter() - started, "frames": len(records)}, indent=2)
    )


if __name__ == "__main__":
    prepare()
