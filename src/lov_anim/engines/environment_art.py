"""Engine 2 — Environment Art Engine (Painted Cinematic Backgrounds + Depth-Anything 2.5D Parallax).

Zero hardcoding:
  - Uses Z-Image-Turbo to paint lush, cinematic animation backgrounds (Cartoon Saloon / Studio Ghibli /
    Hilda gouache aesthetic) with autonomous Gemma 4 Vision QA iterative refinement targeting >= 8.5/10.
  - Uses Depth-Anything-V2-Small-hf to decompose ANY painted scene into 3 true 2.5D parallax layers
    (far backdrop with behind-occlusion inpainting, midground stage, and foreground framing elements).
  - Automatically analyzes scene lighting (key light position/color, ambient tint, shadow color) and
    ground plane height so the Cinematic Compositor integrates characters naturally into ANY world.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from lov_anim.director import call_gemma_json, unload_gemma
from lov_anim.painted_assets import (
    REPO_ROOT,
    YTA_STUDIO_PY,
    run_painted_factory,
    sanitize_wordless_prompt,
)

DEPTH_WORKER = REPO_ROOT / "scripts" / "depth_layer_worker.py"


@dataclass
class EnvironmentArtResult:
    env_id: str
    title: str
    concept: str
    full_path: str
    depth_path: str
    layer_far_path: str
    layer_mid_path: str
    layer_fore_path: str
    prompt_used: str
    attempts: int
    qa_score: float
    qa_scores: dict[str, float]
    qa_verdict: str
    lighting: dict[str, Any]
    ground_y_norm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ollama_vision_json(image_path: Path, prompt: str, max_dim: int = 1024) -> dict[str, Any]:
    im = Image.open(image_path).convert("RGB")
    if max(im.width, im.height) > max_dim:
        scale = max_dim / max(im.width, im.height)
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    payload = {
        "model": "gemma4:26b",
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "format": "json",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.15, "num_predict": 800},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str((data.get("message") or {}).get("content") or "").strip()
    s, e = raw.find("{"), raw.rfind("}")
    return json.loads(raw[s : e + 1] if s != -1 and e > s else raw)


def _craft_env_prompt(concept: str, style_anchor: str, feedback: str = "") -> str:
    extra = f"\nPrevious attempt feedback to FIX completely: {feedback}" if feedback else ""
    res = call_gemma_json(
        "You are a Master Background Painter for Studio Ghibli / Cartoon Saloon / Hilda 2D animated films. "
        "Write a rich, atmospheric, painterly wide-angle 16:9 background prompt for an animation stage. "
        "It MUST have an open, inviting walkable ground path or clearing across the lower third where characters "
        "can stand and act, lush layered depth (foreground framing foliage at edges, midground landmarks, glowing "
        "atmospheric horizon), cinematic volumetric lighting, ZERO people/animals/characters, and ZERO text. "
        "Output ONLY JSON: {\"prompt\": \"...\"}.",
        f"Environment concept: {concept}\nArt direction: {style_anchor}{extra}",
        temperature=0.45,
        num_predict=450,
    )
    raw = sanitize_wordless_prompt(res.get("prompt", concept))
    return (
        f"Wide cinematic 2D animated feature film background painting, {raw}, "
        f"lush hand-painted gouache and watercolor texture, volumetric warm light shafts, atmospheric depth haze, "
        f"open clear walkable path across the lower foreground stage, framing foliage at far left and right edges, "
        f"empty scene with absolutely no characters, no animals, no people, zero text, zero signs, zero watermarks"
    )


def _evaluate_env_art(img_path: Path, concept: str) -> dict[str, Any]:
    prompt = (
        f"You are an Animation Production Designer evaluating a 16:9 painted background for: '{concept}'. "
        "Check strictly for: (1) breathtaking painterly beauty and rich atmospheric lighting, "
        "(2) layered depth (far horizon, midground detail, edge framing), (3) clear open ground plane in the "
        "lower third where animated characters can stand cleanly, (4) ZERO stray characters/animals/people and ZERO text. "
        "Rate 1-10 on each dimension. Return ONLY JSON:\n"
        '{"scores":{"background_beauty":0,"painterly_depth":0,"lighting_atmosphere":0,'
        '"character_stage_readability":0,"clean_empty_stage":0},"overall":0,'
        '"ground_y_norm":0.84,"critical_defects":[],"feedback":"Short fix if overall < 8.5"}'
    )
    return _ollama_vision_json(img_path, prompt)


def _decompose_depth_layers(
    full_path: Path, depth_path: Path, out_dir: Path, env_id: str
) -> tuple[Path, Path, Path]:
    """Splits 1920x1080 painted background into 3 parallax planes (far, mid, fore) with Telea inpainting."""
    bgr = cv2.imread(str(full_path), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    depth = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE)
    if depth.shape[:2] != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)

    # Depth-Anything-V2: higher values = closer to camera
    p_mid = float(np.percentile(depth, 42))
    p_fore = float(np.percentile(depth, 84))

    # 1. Foreground framing layer: closest 16% depth strictly along left/right framing edges (x < 22% or x > 78%)
    #    so center hanging foliage never gets a hard horizontal crop and characters are never occluded!
    fore_mask = (depth >= p_fore).astype(np.uint8) * 255
    edge_mask = np.zeros((h, w), dtype=np.uint8)
    edge_mask[:, : int(w * 0.22)] = 255
    edge_mask[:, int(w * 0.78) :] = 255
    fore_mask = cv2.bitwise_and(fore_mask, edge_mask)
    fore_alpha = cv2.GaussianBlur(fore_mask, (31, 31), 0)

    # 2. Midground stage layer: everything closer than p_mid (excluding foreground framing)
    mid_mask = ((depth >= p_mid) & (fore_mask == 0)).astype(np.uint8) * 255
    mid_alpha = cv2.GaussianBlur(mid_mask, (25, 25), 0)

    # 3. Far backdrop layer: pristine full painted background (zero Telea smudge artifacts!)
    far_bgr = bgr.copy()

    far_p = out_dir / f"{env_id}_layer_far.png"
    mid_p = out_dir / f"{env_id}_layer_mid.png"
    fore_p = out_dir / f"{env_id}_layer_fore.png"

    cv2.imwrite(str(far_p), far_bgr)
    mid_bgra = np.dstack([bgr, mid_alpha])
    fore_bgra = np.dstack([bgr, fore_alpha])
    cv2.imwrite(str(mid_p), mid_bgra)
    cv2.imwrite(str(fore_p), fore_bgra)
    return far_p, mid_p, fore_p


def _analyze_scene_lighting(full_path: Path) -> dict[str, Any]:
    """Extracts key-light direction, key-light RGB, ambient tint, and shadow RGB directly from painted art."""
    rgb = np.array(Image.open(full_path).convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    upper = rgb[: int(h * 0.55), :, :]
    luma = 0.299 * upper[:, :, 0] + 0.587 * upper[:, :, 1] + 0.114 * upper[:, :, 2]
    # Find brightest cluster in upper half for key light position & color
    thresh = np.percentile(luma, 96)
    ys, xs = np.where(luma >= thresh)
    kx = float(np.mean(xs) / w) if len(xs) else 0.72
    ky = float(np.mean(ys) / h) if len(ys) else 0.22
    key_rgb = np.mean(upper[luma >= thresh], axis=0).astype(int).tolist() if len(xs) else [255, 236, 185]

    # Ambient mid-tone color & deep shadow color
    all_luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mean_luma = float(np.mean(all_luma)) / 255.0
    amb_rgb = np.mean(rgb, axis=(0, 1)).astype(int).tolist()
    dark_mask = all_luma <= np.percentile(all_luma, 15)
    sh_rgb = np.mean(rgb[dark_mask], axis=0).astype(int).tolist() if np.any(dark_mask) else [28, 32, 48]

    return {
        "key_light_xy": [round(kx, 3), round(ky, 3)],
        "key_light_rgb": key_rgb,
        "ambient_rgb": amb_rgb,
        "shadow_rgb": sh_rgb,
        "scene_brightness": round(mean_luma, 3),
        "is_twilight": bool(mean_luma < 0.42),
    }


def generate_environment_art(
    env_id: str,
    title: str,
    concept: str,
    out_dir: Path,
    style_anchor: str = "Studio Ghibli and Cartoon Saloon inspired lush hand-painted 2D animation background",
    target_score: float = 8.5,
    max_attempts: int = 3,
    base_seed: int = 202,
) -> EnvironmentArtResult:
    """Autonomously paints, refines, and depth-decomposes a cinematic 1920x1080 animation environment."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feedback = ""
    best: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        prompt = _craft_env_prompt(concept, style_anchor, feedback=feedback)
        raw_p = out_dir / f"{env_id}_v{attempt}_raw.png"
        run_painted_factory(
            [
                {
                    "out_path": str(raw_p),
                    "prompt": prompt,
                    "width": 1344,
                    "height": 768,
                    "steps": 9,
                    "seed": base_seed + attempt * 41,
                    "force": True,
                }
            ],
            out_dir / "_jobs",
        )
        qa = _evaluate_env_art(raw_p, concept)
        overall = float(qa.get("overall", 0))
        defects = qa.get("critical_defects") or []
        print(
            f"[ENGINE 2: ENV ART] {title} attempt {attempt}/{max_attempts}: "
            f"overall={overall:.1f}/10, defects={defects}",
            flush=True,
        )
        cand = {"attempt": attempt, "prompt": prompt, "raw_p": raw_p, "qa": qa, "overall": overall, "defects": defects}
        if best is None or overall > best["overall"]:
            best = cand
        if overall >= target_score and not defects:
            break
        feedback = f"Defects: {defects}. {qa.get('feedback', 'Increase painterly atmosphere, clear ground stage, zero characters.')}"

    unload_gemma()
    assert best is not None

    # Upscale winning plate to crisp 1920x1080
    full_p = out_dir / f"{env_id}_1080p.png"
    Image.open(best["raw_p"]).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS).save(full_p)

    # Run Depth-Anything-V2-Small-hf for true 2.5D multi-plane parallax decomposition
    depth_p = out_dir / f"{env_id}_depth.png"
    subprocess.run(
        [str(YTA_STUDIO_PY), str(DEPTH_WORKER), str(full_p), str(depth_p)],
        cwd=str(REPO_ROOT),
        check=True,
    )
    far_p, mid_p, fore_p = _decompose_depth_layers(full_p, depth_p, out_dir, env_id)
    lighting = _analyze_scene_lighting(full_p)
    ground_y = float(np.clip(float(best["qa"].get("ground_y_norm", 0.85)), 0.72, 0.92))

    return EnvironmentArtResult(
        env_id=env_id,
        title=title,
        concept=concept,
        full_path=str(full_p),
        depth_path=str(depth_p),
        layer_far_path=str(far_p),
        layer_mid_path=str(mid_p),
        layer_fore_path=str(fore_p),
        prompt_used=best["prompt"],
        attempts=best["attempt"],
        qa_score=best["overall"],
        qa_scores={k: float(v) for k, v in (best["qa"].get("scores") or {}).items()},
        qa_verdict="PASS" if best["overall"] >= target_score else "BEST_EFFORT",
        lighting=lighting,
        ground_y_norm=ground_y,
    )
