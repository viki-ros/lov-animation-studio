"""Cost-Aware Multi-Backend Shot Router (Phase B.6 — 4 Backends, Zero Fixed Ratio).

Supports all four rendering backends:
  - `pixi_procedural` : Lightweight vector/procedural 2D animation (~25s/shot)
  - `pixi_multipose`  : Painted 2D multi-expression/pose acting + lip-sync (~55s/shot)
  - `volumetric_3d`   : Blender 5.2 Cycles OptiX stylized 3D volumetric characters + camera orbits + lip-sync (~90s/5s shot)
  - `wan22_i2v`       : 16:9 Wan 2.2 I2V-A14B generative organic fluid/magic/landscape video (~145s/5s shot)

Selects the optimal backend per shot based on artistic requirements, volumetric/camera needs,
motion complexity, continuity risk, quality, and computational cost.
"""

from __future__ import annotations

import re
from typing import Any

from lov_anim.director import call_gemma_json

VALID_BACKENDS = ("organic_vector", "pixi_procedural", "pixi_multipose", "wan22_i2v", "volumetric_3d")

_VOLUMETRIC_RE = re.compile(
    r"\b(orbit|360|volumetric|3d|turnaround)\b",
    re.I,
)
_ORGANIC_COMPLEX_RE = re.compile(
    r"\b(ocean|storm|swirling|river of light|ribbon of|waterfall|fire|smoke|explosion|panorama|"
    r"flocking|constellation|magic burst|billow|clouds)\b",
    re.I,
)

EST_RENDER_SECONDS = {
    "organic_vector": 18.0,
    "pixi_procedural": 25.0,
    "pixi_multipose": 55.0,
    "volumetric_3d": 95.0,  # Archived optional capability
    "wan22_i2v": 145.0,
}


def route_episode_shots(
    story_title: str,
    shots_brief: list[dict[str, Any]],
    prefer_volumetric: bool = False,
) -> list[dict[str, Any]]:
    """Uses Gemma 4 26B for cost-aware routing across all 4 rendering backends with zero fixed ratio."""
    rows = "\n".join(
        f"Shot {i+1} ({s.get('duration_s', 5.0)}s): dialogue={bool(s.get('dialogue'))} | "
        f"camera={s.get('camera_angle', 'auto')} | desc={s.get('description', '')!r}"
        for i, s in enumerate(shots_brief)
    )
    system = (
        "You are a Technical Animation Producer performing COST-AWARE 4-BACKEND ROUTING with ZERO fixed ratio.\n"
        "Available backends:\n"
        "- `volumetric_3d` (~95s/5s): Stylized 3D volumetric characters in Blender Cycles OptiX. Best for solid 3D character "
        "acting, walking, prop interaction, lip-sync dialogue, dynamic shadows, and true 3D camera orbits.\n"
        "- `wan22_i2v` (~145s/5s): Generative organic video. Best for massive fluid/magic/landscape panoramas (oceans, "
        "swirling magic ribbons, storms, soaring wide vistas).\n"
        "- `pixi_multipose` (~55s/5s): Painted 2D sprite acting for flat storybook/illustration shots.\n"
        "- `pixi_procedural` (~25s/5s): Fast procedural 2D graphics/stylized motion inserts.\n"
        "Choose strictly by artistic requirements, volumetric depth, motion complexity, continuity, and cost. Output ONLY JSON."
    )
    hint = "\nNOTE: This production targets volumetric 3D stylized animated cinema for character performance shots." if prefer_volumetric else ""
    prompt = f"""STORY: {story_title}{hint}
SHOTS:
{rows}

Return JSON:
{{
  "routes": [
    {{
      "shot": 1,
      "backend": "volumetric_3d|wan22_i2v|pixi_multipose|pixi_procedural",
      "motion_complexity": 7,
      "continuity_risk": 5,
      "reason": "short technical and cost rationale"
    }}
  ]
}}"""

    try:
        resp = call_gemma_json(system, prompt, temperature=0.2, num_predict=1200)
        routes = resp.get("routes") or []
        by_idx = {int(r["shot"]): r for r in routes if isinstance(r, dict) and "shot" in r}
        out = []
        for i, s in enumerate(shots_brief, start=1):
            r = by_idx.get(i) or {}
            backend = str(r.get("backend") or "").strip().lower()
            if backend not in VALID_BACKENDS:
                backend = _heuristic_route(s, prefer_volumetric=prefer_volumetric)
            out.append(
                {
                    "shot": i,
                    "backend": backend,
                    "motion_complexity": int(r.get("motion_complexity", 7)),
                    "continuity_risk": int(r.get("continuity_risk", 4)),
                    "est_render_s": EST_RENDER_SECONDS[backend],
                    "reason": str(r.get("reason") or "cost_quality_balance"),
                }
            )
        return out
    except Exception:
        out = []
        for i, s in enumerate(shots_brief, start=1):
            b = _heuristic_route(s, prefer_volumetric=prefer_volumetric)
            out.append(
                {
                    "shot": i,
                    "backend": b,
                    "motion_complexity": 7,
                    "continuity_risk": 4,
                    "est_render_s": EST_RENDER_SECONDS[b],
                    "reason": "heuristic_fallback",
                }
            )
        return out


def _heuristic_route(shot_brief: dict[str, Any], prefer_volumetric: bool = False) -> str:
    desc = str(shot_brief.get("description") or "")
    if prefer_volumetric and (_VOLUMETRIC_RE.search(desc) or shot_brief.get("dialogue")):
        return "volumetric_3d"
    if _ORGANIC_COMPLEX_RE.search(desc):
        return "wan22_i2v"
    if prefer_volumetric:
        return "volumetric_3d"
    if shot_brief.get("dialogue"):
        return "pixi_multipose"
    return "pixi_procedural"
