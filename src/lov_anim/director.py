"""Gemma 4 26B Creative Director — Two Operating Modes (Asset Creation + Asset Direction).

Calls local Ollama (gemma4:26b) to generate strictly Pydantic-validated WorldSpec, AssetSpec,
MotionSpec, and ShotSpec JSON for ANY genre/character with zero hardcoding.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

from lov_anim.rig_compiler import compile_asset_to_rig
from lov_anim.schemas import AssetSpec, RigSpec, WorldSpec

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DIRECTOR_MODEL = os.environ.get("LOV_ANIM_DIRECTOR_MODEL", "gemma4:26b")


def call_gemma_json(system: str, prompt: str, temperature: float = 0.45, num_predict: int = 4096) -> dict[str, Any]:
    """Calls local Ollama Gemma 4 26B and parses strict JSON output (with bounded retry on JSON glitch)."""
    last_err: Exception | None = None
    for attempt in range(3):
        temp = max(0.1, temperature - 0.12 * attempt)
        payload = {
            "model": DIRECTOR_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "format": "json",
            "stream": False,
            "think": False,
            "options": {"temperature": temp, "num_predict": num_predict},
        }
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data.get("message") or {}
        raw = str(msg.get("content") or msg.get("thinking") or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S).strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            last_err = exc
    raise last_err if last_err else RuntimeError("call_gemma_json failed")


def unload_gemma() -> None:
    """Explicitly releases Gemma 4 26B from GPU VRAM before rendering."""
    try:
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=json.dumps({"model": DIRECTOR_MODEL, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def create_world_and_character_with_gemma(
    prompt_concept: str,
    world_id: str,
    asset_id: str,
) -> tuple[WorldSpec, AssetSpec, RigSpec]:
    """Mode 1 (Asset Creation): Gemma designs a brand-new world + separated-part character for ANY genre."""
    system = (
        "You are a Lead Character Designer & Technical Rigger for a 2D PixiJS/SVG animation studio. "
        "Design original, visually distinctive, storybook-grade 2D characters using clean cubic Bezier SVG paths "
        "in local coordinates around each part's pivot (0,0). Never use generic circles; craft expressive silhouettes "
        "with local color palettes and darker local outlines. Output ONLY valid JSON."
    )
    prompt = f"""CONCEPT: {prompt_concept}
WORLD_ID: {world_id}
ASSET_ID: {asset_id}

Design BOTH a cohesive `world` (color palette, genre, art_direction, 2 light_moods) AND a rigged `character`
with 7 to 10 separated hierarchical parts appropriate to THIS exact creature/character anatomy
(for example: torso/body as main parent, head, eye_l, eye_r, mouth, plus limbs/fins/antennae/cape/prop).

CRITICAL GEOMETRY RULES:
- Character stands centered at x=0, with feet/base near y=+140 and top of head near y=-160.
- Each part has `pivot: [x, y]` in character coordinates (e.g. torso at [0, 0], head at [0, -95], limbs attached at shoulders/hips).
- Each part's `svg_path` is drawn in LOCAL coordinates centered around its own pivot (0, 0), using clean cubic Bezier curves (`M ... C ... Z`).
- `parent_part_id`: null for the root body/torso; child parts reference their parent's `part_id`.
- Set `deformable: true` and `secondary_sway: 0.3..0.8` on flowing parts (capes, fins, tentacles, robes, antennae).
- All colors MUST be 6-digit hex strings like `#28625E`.

Return JSON with this exact shape:
{{
  "world": {{
    "world_id": "{world_id}",
    "title": "<short evocative title>",
    "genre": "<genre>",
    "art_direction": "<concise art style description>",
    "palette": {{
      "primary": "#162C50",
      "secondary": "#28625E",
      "accent": "#FFD58B",
      "highlight": "#FFF5BC",
      "shadow_tint": "#101E36",
      "outline_dark": "#1C1F2B"
    }},
    "light_moods": [
      {{"name": "default", "key_angle_deg": 35, "key_color": "#FFD58B", "key_intensity": 0.9, "ambient_color": "#28625E", "ambient_intensity": 0.4, "rim_color": "#FFF5BC", "rim_intensity": 0.45, "bloom_strength": 0.3, "shadow_opacity": 0.35}},
      {{"name": "dramatic", "key_angle_deg": -55, "key_color": "#FF9F68", "key_intensity": 1.15, "ambient_color": "#162C50", "ambient_intensity": 0.25, "rim_color": "#FFF5BC", "rim_intensity": 0.7, "bloom_strength": 0.5, "shadow_opacity": 0.55}}
    ]
  }},
  "character": {{
    "asset_id": "{asset_id}",
    "asset_type": "character",
    "world_id": "{world_id}",
    "description": "<1-sentence visual description>",
    "parts": [
      {{
        "part_id": "torso",
        "parent_part_id": null,
        "z_order": 5,
        "pivot": [0, 0],
        "svg_path": "M -48 -55 C -58 10 -45 65 0 70 C 45 65 58 10 48 -55 C 25 -72 -25 -72 -48 -55 Z",
        "fill": "#28625E",
        "stroke": "#1C1F2B",
        "stroke_width": 5.0,
        "deformable": false,
        "secondary_sway": 0.0,
        "bounds": [-55, -70, 110, 140]
      }}
    ]
  }}
}}"""
    raw = call_gemma_json(system, prompt, temperature=0.45, num_predict=3200)
    world = WorldSpec.model_validate(raw["world"])
    char_dict = dict(raw["character"])
    char_dict["asset_id"] = asset_id
    char_dict["world_id"] = world.world_id
    char_dict["asset_type"] = "character"
    asset = AssetSpec.model_validate(char_dict)
    rig = compile_asset_to_rig(asset)
    return world, asset, rig
