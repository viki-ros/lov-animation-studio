"""Compile provisional reference metadata into reusable painted layers/meshes.

Deterministic assembly from agent annotations, not autonomous segmentation/rigging.
"""

import json
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.experiments.p052.rig import compile_layer, polygon_mask
from scripts.p052_asset_annotations import ASSETS, OUT


def compile_asset(name):
    started = time.perf_counter()
    spec = ASSETS[name]
    source = np.array(Image.open(spec["path"]).convert("RGBA"))
    rgba = cv2.resize(source, (512, 512), interpolation=cv2.INTER_AREA)
    h, w = rgba.shape[:2]
    parts = {}
    removed = np.zeros((h, w), np.uint8)
    for key, part in spec["parts"].items():
        mask = polygon_mask((h, w), np.array(part["polygon"]) / 2)
        parts[key] = compile_layer(rgba, mask, np.array(part["controls"]) / 2, part.get("chain", False))
        parts[key]["metadata"] = part
        removed = cv2.bitwise_or(removed, mask)
    body = polygon_mask((h, w), np.array(spec["body_polygon"]) / 2)
    # Unknown hidden surface is an explicit reconstruction proposal, not observed artwork.
    unknown = (removed > 0) & (body > 0) & (rgba[:, :, 3] > 128)
    clean = cv2.inpaint(rgba[:, :, :3], unknown.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
    base = rgba.copy()
    base[:, :, :3] = clean
    base[:, :, 3][removed > 0] = 0
    base[:, :, 3][unknown] = rgba[:, :, 3][unknown]
    parts["body"] = compile_layer(base, np.full((h, w), 255, np.uint8), np.array(spec["pins"]) / 2)
    # Persist actual layers, mesh UVs/weights, socket/occlusion metadata and unknown pixels.
    folder = OUT / "compiled_assets" / name
    folder.mkdir(parents=True, exist_ok=True)
    for key, part in parts.items():
        Image.fromarray(part["rgba"]).save(folder / f"{key}.png")
        np.savez_compressed(
            folder / f"{key}_mesh.npz",
            vertices=part["vertices"],
            triangles=part["triangles"],
            controls=part["controls"],
            weights=part["weights"] if part["weights"] is not None else np.empty((0, 0)),
        )
    Image.fromarray(unknown.astype(np.uint8) * 255).save(folder / "UNOBSERVED_RECONSTRUCTION_MASK.png")
    (folder / "spec.json").write_text(
        json.dumps(
            {
                "annotation_status": "agent-authored provisional; NOT human reviewed; NOT autonomous compiler",
                "canonical_resolution": 1024,
                "working_resolution": 512,
                "reference_metadata": spec,
                "hidden_reconstruction_pixels": int(unknown.sum()),
                "limitations": [
                    "unseen artwork inferred by Telea, no reliable costume reconstruction",
                    "single view; no valid large perspective turn",
                    "grasp socket does not provide an open-hand pose",
                    "independent facial regions limited to annotated eyes",
                ],
            },
            indent=2,
        )
    )
    card = Image.fromarray(rgba).convert("RGB")
    d = ImageDraw.Draw(card)
    for key, part in spec["parts"].items():
        d.line(
            [tuple(np.array(p) / 2) for p in part["polygon"]] + [tuple(np.array(part["polygon"][0]) / 2)],
            fill="#ffaa44",
            width=1,
        )
        for x, y in np.array(part["controls"]) / 2:
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#55ffff")
    card.save(folder / "REFERENCE_ANNOTATION_UNAPPROVED.jpg", quality=95)
    (folder / "compile_timing.json").write_text(
        json.dumps(
            {
                "wall_s": time.perf_counter() - started,
                "manual_frame_annotations": 0,
                "reference_annotation_author": "agent",
                "human_reviewed": False,
            },
            indent=2,
        )
    )
    return rgba, parts, spec


if __name__ == "__main__":
    for name in ASSETS:
        compile_asset(name)
