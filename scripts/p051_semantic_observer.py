"""Local semantic full-page review plus independent view-condition hand observations.

VLM coordinates are hypotheses. No observation is silently converted to ground truth.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts.experiments.p051.monitor import StageMonitor
from scripts.run_p051_isolated import OUT, P03, P05, ROOT


def call(path, prompt):
    payload = {
        "model": "gemma4:26b",
        "messages": [
            {"role": "user", "content": prompt, "images": [base64.b64encode(path.read_bytes()).decode()]}
        ],
        "format": "json",
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "options": {"temperature": 0, "num_predict": 1100, "num_ctx": 4096},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as r:
        raw = json.loads(r.read())
    content = raw.get("message", {}).get("content", "")
    try:
        answer = json.loads(content[content.index("{") : content.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        answer = {"parse_error": True, "raw": content}
    return {
        "answer": answer,
        "wall_s": time.perf_counter() - started,
        "eval_count": raw.get("eval_count"),
        "eval_duration_ns": raw.get("eval_duration"),
        "prompt_eval_count": raw.get("prompt_eval_count"),
    }


def main():
    (OUT / "semantic_inputs").mkdir(exist_ok=True)
    records = (
        json.loads((OUT / "semantic_observations.json").read_text())
        if (OUT / "semantic_observations.json").exists()
        else []
    )
    done = {r["id"] for r in records}
    started = time.perf_counter()

    def execute(ident, path, prompt, metadata):
        if ident in done:
            return
        r = call(path, prompt)
        records.append({"id": ident, **metadata, **r})
        (OUT / "semantic_observations.json").write_text(json.dumps(records, indent=2))
        done.add(ident)
        print(f"[P051] semantic {ident}: {r['wall_s']:.1f}s", flush=True)

    with StageMonitor(OUT / "semantic_resources.json") as monitor:
        monitor.stage = "independent_hand_observations"
        # First source view seeds the driver; grayscale fixed-crop calls are independent observers.
        for key, base in [("carry_to", P05), ("pickup", P03), ("place", P05)]:
            z = np.load(base / f"segments/{key}.npz")
            rgb = z["rgb"]
            alpha = z["alpha"]
            yy, xx = np.where(np.any(alpha > 128, axis=0))
            box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
            indices = [0, len(rgb) // 4, len(rgb) // 2, 3 * len(rgb) // 4, len(rgb) - 1]
            variants = [("seed_color_full", 0)] + [("observer_gray_crop", i) for i in indices]
            for view, i in variants:
                im = Image.fromarray(rgb[i])
                crop = box if view == "observer_gray_crop" else [0, 0, 832, 480]
                im = im.crop(crop)
                if "gray" in view:
                    im = ImageOps.grayscale(im).convert("RGB")
                path = OUT / f"semantic_inputs/{key}_{view}_{i:03}.jpg"
                im.save(path, quality=96)
                prompt = "Locate semantic anatomy in this painted character image. Identify the centres of the visible left-side and right-side HANDS/PAWS (viewer coordinates), and the centre of the actual flowerpot if visible. Do not confuse clothing fasteners or straps with a hand or object. Use normalized coordinates 0..1 relative to THIS image. No guessed hidden points: use null for occluded/absent/uncertain features. Also state whether the pot is visibly touching both hands. Return JSON with left_hand, right_hand, pot_center (each [x,y] or null), both_hands_contact (true,false,or null), and uncertainty_reason. No artistic score."
                execute(
                    f"{key}_{view}_{i}",
                    path,
                    prompt,
                    {
                        "kind": "landmark",
                        "clip": key,
                        "frame": i,
                        "view": view,
                        "crop": crop,
                        "input_size": list(im.size),
                    },
                )
        monitor.stage = "exhaustive_semantic_pages_two_clips"
        registry = json.loads((ROOT / "docs/ASSET_REGISTRY.json").read_text())
        ref = Image.open(
            next(c["canonical_rgba"] for c in registry["characters"] if c["char_id"] == "char_a")
        ).convert("RGBA")
        ref.thumbnail((180, 480))
        # Full coverage of both failed reaction and a positive control; no endpoint-only review.
        for key in ["partner_react", "partner_idle", "pip_offer"]:
            z = np.load((P03 if key == "pip_offer" else P05) / f"segments/{key}.npz")
            rgb = z["rgb"]
            for first in range(0, len(rgb), 6):
                ids = list(range(first, min(first + 6, len(rgb))))
                sheet = Image.new("RGB", (1448, 568), "#a0a0a0")
                sheet.paste(ref, (10, 50), ref)
                d = ImageDraw.Draw(sheet)
                d.text((5, 5), "Canonical reference", fill="black")
                for j, i in enumerate(ids):
                    r, c = divmod(j, 3)
                    x, y = 200 + c * 416, 20 + r * 274
                    sheet.paste(Image.fromarray(rgb[i]).resize((416, 240)), (x, y + 20))
                    d.text((x, y), f"FRAME {i}", fill="black")
                path = OUT / f"semantic_inputs/{key}_page_{first:03}.jpg"
                sheet.save(path, quality=96)
                prompt = f"Inspect EVERY numbered frame {ids} against canonical character at left. Expected: one painted winged fairy in a blue coat, no held prop and no other person or object. Wings, crouches, expressions and pose perspective are legitimate deformation; do not reject merely because pose differs. Flag unrequested people/human limbs/gifts/objects, extra character limbs, or substantial anatomical corruption. If resolution/occlusion prevents assessment mark uncertain rather than inventing certainty. Return JSON with frames: a list of objects each containing frame (exact numbered ID), unauthorized_characters:boolean, unauthorized_objects:boolean, extra_limbs:boolean, severe_anatomy:boolean, uncertain:boolean, reason:string. Include every specified ID exactly once. No quality score."
                execute(
                    f"{key}_page_{first}",
                    path,
                    prompt,
                    {"kind": "semantic_page", "clip": key, "frames": ids, "image": str(path)},
                )
    (OUT / "semantic_timing.json").write_text(
        json.dumps(
            {"wall_s": time.perf_counter() - started, "calls": len(records), "new_models": 0}, indent=2
        )
    )


if __name__ == "__main__":
    main()
