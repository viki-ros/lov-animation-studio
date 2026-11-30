"""Explicit coordinate-contract alternative and reflected face-localization consistency."""

from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageOps

from scripts.experiments.p051.admission import reference_features, reference_match
from scripts.experiments.p051.monitor import StageMonitor
from scripts.p051_semantic_observer import call
from scripts.run_p051_isolated import OUT, P03, P05, ROOT


def main():
    answers = []

    def execute(ident, path, prompt, metadata):
        result = call(path, prompt)
        answers.append({"id": ident, **metadata, **result})
        (OUT / "observer_alternatives.json").write_text(json.dumps(answers, indent=2))
        print(f"[P051] alternate {ident}: {result['wall_s']:.1f}s", flush=True)

    with StageMonitor(OUT / "observer_alternative_resources.json") as monitor:
        monitor.stage = "explicit_1000_coordinate_protocol"
        for key in ["carry_to", "place"]:
            z = np.load(P05 / f"segments/{key}.npz")
            rgb = z["rgb"]
            alpha = z["alpha"]
            yy, xx = np.where(np.any(alpha > 128, axis=0))
            box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
            variants = [("driver_color_full", 0)] + [
                ("observer_gray_crop", i)
                for i in [0, len(rgb) // 4, len(rgb) // 2, 3 * len(rgb) // 4, len(rgb) - 1]
            ]
            for view, i in variants:
                im = Image.fromarray(rgb[i])
                crop = box if "crop" in view else [0, 0, 832, 480]
                im = im.crop(crop)
                if "gray" in view:
                    im = ImageOps.grayscale(im).convert("RGB")
                path = OUT / f"semantic_inputs/alternate_{key}_{view}_{i:03}.jpg"
                im.save(path, quality=96)
                prompt = "Return semantic feature centres using integer coordinates on an explicit 0..1000 by 0..1000 grid: x=0 left,x=1000 right,y=0 top,y=1000 bottom. Locate the two visible HAND/PAW centres, and the small held or placed VESSEL/POT centre. Clothing fasteners/straps are not hands or pots. Use null when not observable; do not invent occluded points. Return JSON keys left_hand,right_hand,pot_center (each [integer x,integer y] or null),both_hands_contact (true,false,or null),uncertainty_reason. Exact touching cannot be inferred from mere proximity. Do not rescale to pixels."
                execute(
                    f"{key}_{view}_{i}",
                    path,
                    prompt,
                    {
                        "kind": "hand",
                        "clip": key,
                        "frame": i,
                        "view": view,
                        "crop": crop,
                        "coordinate_extent": 1000,
                    },
                )
        monitor.stage = "face_reference_localization_alternatives"
        registry = json.loads((ROOT / "docs/ASSET_REGISTRY.json").read_text())
        entry = next(c for c in registry["characters"] if c["char_id"] == "char_a")
        ref = np.array(Image.open(entry["canonical_rgba"]).convert("RGBA"))
        head = np.array(
            Image.open(ROOT.parent / "output/perf_upgrade_v4/semantic_rigs/char_a/head.png").convert("RGBA")
        )
        yy, xx = np.where(head[:, :, 3] > 128)
        z = np.load(P03 / "segments/pip_offer.npz")
        rgb = z["rgb"]
        alpha = z["alpha"]
        matches, matrix = reference_match(
            reference_features(ref[:, :, :3], ref[:, :, 3] > 128), rgb[0], alpha[0] > 128
        )
        pts = np.array([[xx.min(), yy.min()], [xx.max(), yy.max()]], float) @ matrix[:, :2].T + matrix[:, 2]
        lo, hi = pts.min(0), pts.max(0)
        pad = (hi - lo) * 0.15
        box = [
            int(max(0, lo[0] - pad[0])),
            int(max(0, lo[1] - pad[1])),
            int(min(832, hi[0] + pad[0])),
            int(min(480, hi[1] + pad[1])),
        ]
        for view in ["driver_face_color", "observer_face_gray_reflected"]:
            im = Image.fromarray(rgb[0]).crop(box)
            if "gray" in view:
                im = ImageOps.mirror(ImageOps.grayscale(im).convert("RGB"))
            im = im.resize((im.width * 4, im.height * 4))
            path = OUT / f"semantic_inputs/{view}.jpg"
            im.save(path, quality=96)
            prompt = "Locate the centres of BOTH PUPILS/eyeballs and the head centre in this painted face crop. Use integer coordinates on a0..1000 image grid (x0left to1000right,y0top to1000bottom), null if unobservable. Return JSON left_eye:[x,y] or null,right_eye:[x,y] or null,head_center:[x,y] or null,eye_radius (integer radius in1000canvaswidth units or null),uncertainty_reason. Left/right refer to image viewer, including a reflected view. No mouth or lip control."
            execute(
                view,
                path,
                prompt,
                {
                    "kind": "face",
                    "view": view,
                    "crop": box,
                    "reflected": "reflected" in view,
                    "coordinate_extent": 1000,
                    "reference_matches": matches,
                },
            )


if __name__ == "__main__":
    main()
