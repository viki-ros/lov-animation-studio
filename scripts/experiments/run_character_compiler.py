"""Run bounded Gemma vision proposals and archive a review-only character pack."""

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from lov_anim.character_compiler import compile_pack, propose_feedback
from lov_anim.director import unload_gemma
from lov_anim.engines.semantic_rig import _vision_json

PROMPT = """You are designing a painted 2D animation asset. Inspect this isolated character.
Return ONLY JSON with 'regions' and 'joints'. Each region is {"id":"short_lowercase_name",
"polygon":[[x,y],...]} with 4 to 10 outline points around a visible part. Each joint is
{"id":"short_lowercase_name","parent":null or another joint id,"point":[x,y]}.
Coordinates are integers from 0 to 1000 across THIS whole image, origin top left. Include all visible
body regions and only joints whose approximate location you can see. Use whatever anatomy the
character actually has; wings and tails are possible. Do not invent hidden artwork or props.
Avoid duplicate IDs. All parents must be named joints; no graph cycles. Aim for 4-8 regions.
This is a provisional estimate, not an approved rig.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--capabilities", nargs="+", default=["gaze", "grasp", "locomotion"])
    parser.add_argument("--attempts", type=int, default=2, choices=[1, 2, 3])
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists; use a new path")
    log_dir = args.output.parent / (args.output.name + "_director_log")
    log_dir.mkdir(parents=True, exist_ok=False)
    image = Image.open(args.source).convert("RGBA")
    card = Image.new("RGBA", image.size, (238, 232, 216, 255))
    card.alpha_composite(image)
    card.convert("RGB").save(log_dir / "vision_input.jpg", quality=94)
    history = []
    feedback = ""
    start = time.perf_counter()
    best = None
    try:
        for n in range(args.attempts):
            try:
                result = _vision_json(log_dir / "vision_input.jpg", PROMPT + "\nPrior feedback: " + feedback)
                (log_dir / f"proposal_{n + 1}.json").write_text(json.dumps(result, indent=2))
                # Explicit 0..1000 contract; mixed scales are rejected, never guessed.
                values = [p for r in result["regions"] for p in r["polygon"]] + [
                    j["point"] for j in result["joints"]
                ]
                if not values or not all(
                    isinstance(p, list)
                    and len(p) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 1000 for v in p)
                    for p in values
                ):
                    raise ValueError("All coordinates must be integer pairs in the declared 0..1000 space")
                converted = json.loads(json.dumps(result))
                for region in converted["regions"]:
                    region["polygon"] = [[v / 1000 for v in p] for p in region["polygon"]]
                for joint in converted["joints"]:
                    joint["point"] = [v / 1000 for v in joint["point"]]
                audit = propose_feedback(converted, image)
                history.append({"attempt": n + 1, "audit": audit})
                quality = (len(audit["warnings"]), audit["uncovered_pixels"])
                if best is None or quality < (len(best[1]["warnings"]), best[1]["uncovered_pixels"]):
                    best = (converted, audit)
                feedback = json.dumps(audit["warnings"])
                if not audit["warnings"]:
                    break
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                feedback = str(exc)
                history.append({"attempt": n + 1, "error": feedback})
        if best is None:
            raise RuntimeError("No valid proposal; see director_log/history.json")
        result = compile_pack(args.source, args.output, args.asset_id, best[0], args.capabilities)
        print(json.dumps(result, indent=2))
    finally:
        unload_gemma()
        (log_dir / "history.json").write_text(
            json.dumps({"attempts": history, "wall_s": time.perf_counter() - start}, indent=2)
        )


if __name__ == "__main__":
    main()
