"""Milestone 1 — Independent Validation of Engine 1 (Character Art) & Engine 2 (Environment Art).

Zero hardcoding: Gemma 4 26B invents 2 original contrasting cartoon characters and 1 lush
cinematic environment from a generic brief; Engine 1 and Engine 2 independently generate,
critique, iteratively refine, and produce validation sheets for human + automated review.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

from lov_anim.director import call_gemma_json, unload_gemma
from lov_anim.engines.character_art import generate_character_art
from lov_anim.engines.environment_art import generate_environment_art

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT.parent / "output" / "engines_v3"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")


def _render_char_validation_sheet(results: list, out_jpg: Path) -> Path:
    tile = 640
    pad = 16
    hh = 54
    canvas = Image.new("RGB", (len(results) * tile + (len(results) + 1) * pad, tile + hh + pad * 2), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(results):
        x = pad + i * (tile + pad)
        y = pad
        draw.rectangle([x, y, x + tile, y + hh], fill=(34, 38, 48))
        draw.text((x + 12, y + 8), f"ENGINE 1: {r.name} | QA {r.qa_score:.1f}/10 ({r.qa_verdict}, tries={r.attempts})", fill=(245, 245, 245))
        draw.text((x + 12, y + 30), f"Face RGB={r.face_fill_rgb} | Ink RGB={r.ink_outline_rgb}", fill=(200, 215, 235))
        # Soft neutral studio backdrop + character
        bg = Image.new("RGBA", (tile, tile), (242, 237, 226, 255))
        fg = Image.open(r.rgba_path).convert("RGBA").resize((tile, tile), Image.Resampling.LANCZOS)
        bg.alpha_composite(fg)
        # Overlay subtle facial landmark crosshairs to verify Engine 4 alignment
        ov = ImageDraw.Draw(bg)
        lm = r.landmarks
        for key, col in [("left_eye", (40, 160, 255)), ("right_eye", (40, 160, 255)), ("mouth_center", (235, 75, 90))]:
            px, py = int(lm[key][0] * tile), int(lm[key][1] * tile)
            ov.ellipse([px - 7, py - 7, px + 7, py + 7], outline=col, width=2)
        # Swatches in bottom-left corner
        ov.rectangle([14, tile - 42, 54, tile - 14], fill=tuple(r.face_fill_rgb), outline=(30, 30, 30), width=2)
        ov.rectangle([62, tile - 42, 102, tile - 14], fill=tuple(r.ink_outline_rgb), outline=(240, 240, 240), width=2)
        canvas.paste(bg.convert("RGB"), (x, y + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=92)
    return out_jpg


def _render_env_validation_sheet(env_res, out_jpg: Path) -> Path:
    tw, th, pad, hh = 640, 360, 14, 34
    canvas = Image.new("RGB", (tw * 2 + pad * 3, (th + hh) * 2 + pad * 3), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)
    panels = [
        (env_res.full_path, f"ENGINE 2: {env_res.title} | QA {env_res.qa_score:.1f}/10 ({env_res.qa_verdict})"),
        (env_res.depth_path, f"Depth-Anything-V2 Map | ground_y={env_res.ground_y_norm:.2f} | twilight={env_res.lighting['is_twilight']}"),
        (env_res.layer_far_path, "Parallax Layer 1: Far Backdrop (Telea Inpainted)"),
        (env_res.layer_fore_path, "Parallax Layer 3: Foreground Framing Alpha"),
    ]
    for idx, (p, label) in enumerate(panels):
        r, c = divmod(idx, 2)
        x = pad + c * (tw + pad)
        y = pad + r * (th + hh + pad)
        draw.rectangle([x, y, x + tw, y + hh], fill=(34, 38, 48))
        draw.text((x + 10, y + 9), label, fill=(242, 242, 242))
        im = Image.open(p)
        if im.mode == "RGBA":
            chk = Image.new("RGBA", im.size, (36, 40, 50, 255))
            chk.alpha_composite(im)
            im = chk.convert("RGB")
        else:
            im = im.convert("RGB")
        canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=92)
    return out_jpg


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Zero hardcoding: Gemma 4 invents 2 original contrasting characters + 1 stunning environment
    concept = call_gemma_json(
        "You are the Creative Director of a prestige 2D animated short film (Oswald / Cartoon Saloon / Hilda aesthetic). "
        "Invent 2 completely original, charming, contrasting cartoon characters (distinct silhouettes, expressive faces, "
        "warm storybook outfits) and 1 breathtaking atmospheric painted environment where they meet for a heartwarming "
        "12-second dialogue and physical interaction. Output ONLY valid JSON.",
        """Return JSON:
{
  "project_title": "Original short film title",
  "style_anchor": "Cohesive 2D hand-painted gouache & warm ink animation art direction",
  "characters": [
    {"char_id": "char_a", "name": "Original name", "concept": "Detailed visual description of charming character A (species, outfit, colors, proportions)"},
    {"char_id": "char_b", "name": "Original name", "concept": "Detailed visual description of contrasting charming character B (species, outfit, colors, proportions)"}
  ],
  "environment": {
    "env_id": "env_main",
    "title": "Original location name",
    "concept": "Lush cinematic painterly environment with clear open foreground path, glowing warm light, and magical atmosphere"
  }
}""",
        temperature=0.6,
        num_predict=1100,
    )
    unload_gemma()
    print(f"[CONCEPT] '{concept['project_title']}' — {[c['name'] for c in concept['characters']]} in {concept['environment']['title']}", flush=True)

    style_anchor = concept.get("style_anchor", "Warm Oswald and Cartoon Saloon 2D hand-painted gouache animation")

    # Engine 1: Character Art Engine (Independent Validation)
    char_results = []
    for idx, c in enumerate(concept["characters"]):
        res = generate_character_art(
            char_id=c["char_id"],
            name=c["name"],
            concept=c["concept"],
            out_dir=OUT_DIR / "engine1_characters",
            style_anchor=style_anchor,
            target_score=8.0,
            max_attempts=3,
            base_seed=301 + idx * 97,
        )
        char_results.append(res)

    char_sheet = _render_char_validation_sheet(char_results, ART_DIR / "engine1_character_art_validation.jpg")

    # Engine 2: Environment Art Engine (Independent Validation)
    env_c = concept["environment"]
    env_res = generate_environment_art(
        env_id=env_c["env_id"],
        title=env_c["title"],
        concept=env_c["concept"],
        out_dir=OUT_DIR / "engine2_environment",
        style_anchor=style_anchor,
        target_score=8.5,
        max_attempts=3,
        base_seed=503,
    )
    env_sheet = _render_env_validation_sheet(env_res, ART_DIR / "engine2_environment_art_validation.jpg")

    manifest = {
        "project_title": concept["project_title"],
        "style_anchor": style_anchor,
        "wall_s": round(time.time() - t0, 2),
        "characters": [r.to_dict() for r in char_results],
        "environment": env_res.to_dict(),
        "validation_sheets": {
            "engine1_characters": str(char_sheet),
            "engine2_environment": str(env_sheet),
        },
    }
    (OUT_DIR / "visual_engines_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== MILESTONE 1 (ENGINES 1 & 2) COMPLETE ===", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
