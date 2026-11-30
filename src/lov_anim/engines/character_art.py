"""Engine 1 — Character Art Engine (Autonomous Painterly Character Synthesis & Iterative Refinement).

Zero hardcoding:
  - Accepts any open-ended character concept (or Gemma-generated character brief).
  - Synthesizes lush Oswald / Cartoon Saloon / Hilda-inspired hand-painted 2D character art via
    Z-Image-Turbo + BiRefNet alpha matting + edge decontamination.
  - Runs an autonomous bounded Vision QA refinement loop (up to 3 rounds) targeting >= 8.0/10
    artistic appeal, clean full-body silhouette, expressive face, and zero defects.
  - Automatically extracts normalized facial anchors (eyes, mouth, head bounds) and local painted
    face/ink colors so Engine 3 (Animation) and Engine 4 (Facial Performance) operate seamlessly
    on ANY character species or art style.
"""

from __future__ import annotations

import base64
import io
import json
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from lov_anim.director import call_gemma_json, unload_gemma
from lov_anim.painted_assets import (
    decontaminate_alpha_edges,
    run_painted_factory,
    sanitize_wordless_prompt,
)


@dataclass
class CharacterArtResult:
    char_id: str
    name: str
    concept: str
    rgba_path: str
    raw_path: str
    prompt_used: str
    attempts: int
    qa_score: float
    qa_scores: dict[str, float]
    qa_verdict: str
    landmarks: dict[str, Any]
    face_fill_rgb: list[int]
    ink_outline_rgb: list[int]
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ollama_vision_json(image_path: Path, prompt: str, max_dim: int = 896) -> dict[str, Any]:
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


def _crop_and_normalize_rgba(rgba_path: Path, target_size: int = 1024) -> tuple[int, int]:
    """Decontaminates BiRefNet alpha edges and centers character cleanly in a square RGBA canvas."""
    im = Image.open(rgba_path).convert("RGBA")
    arr = decontaminate_alpha_edges(np.array(im), erode_px=2)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 20)
    if len(xs) < 100:
        Image.fromarray(arr, mode="RGBA").save(rgba_path)
        return im.width, im.height
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop = Image.fromarray(arr[y0 : y1 + 1, x0 : x1 + 1], mode="RGBA")
    cw, ch = crop.size
    # Fit inside 88% of target_size with feet near bottom (y=0.94)
    scale = min((target_size * 0.86) / max(1, cw), (target_size * 0.88) / max(1, ch))
    nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    px = (target_size - nw) // 2
    py = int(target_size * 0.94) - nh
    canvas.paste(resized, (px, max(16, py)), resized)
    canvas.save(rgba_path)
    return target_size, target_size


def _make_studio_review_card(rgba_path: Path, out_jpg: Path) -> Path:
    """Composites RGBA character onto a soft neutral cream studio card for accurate Vision QA."""
    fg = Image.open(rgba_path).convert("RGBA")
    bg = Image.new("RGBA", fg.size, (242, 238, 228, 255))
    bg.alpha_composite(fg)
    bg.convert("RGB").save(out_jpg, quality=92)
    return out_jpg


def _sample_face_colors(rgba_path: Path, landmarks: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Samples exact local painted skin/fur RGB near the mouth/cheeks and ink outline RGB."""
    arr = np.array(Image.open(rgba_path).convert("RGBA"))
    h, w = arr.shape[:2]
    mc = landmarks.get("mouth_center") or [0.5, 0.36]
    cx, cy = int(np.clip(mc[0], 0.1, 0.9) * w), int(np.clip(mc[1], 0.1, 0.9) * h)
    # Sample ring around mouth (slightly left/right on cheeks) for clean skin/fur color
    r = max(12, int(w * 0.035))
    y0, y1 = max(0, cy - r), min(h, cy + r)
    x0, x1 = max(0, cx - r * 2), min(w, cx + r * 2)
    patch = arr[y0:y1, x0:x1]
    opaque = patch[patch[:, :, 3] > 200][:, :3]
    if len(opaque) < 20:
        return [230, 195, 165], [46, 36, 48]
    luma = 0.299 * opaque[:, 0] + 0.587 * opaque[:, 1] + 0.114 * opaque[:, 2]
    # Mid-to-bright pixels = painted face fill; darkest 10% = painted ink outline
    mid_mask = (luma >= np.percentile(luma, 35)) & (luma <= np.percentile(luma, 85))
    dark_mask = luma <= np.percentile(luma, 12)
    face_rgb = np.median(opaque[mid_mask], axis=0).astype(int).tolist() if np.any(mid_mask) else [230, 195, 165]
    ink_rgb = np.median(opaque[dark_mask], axis=0).astype(int).tolist() if np.any(dark_mask) else [46, 36, 48]
    return face_rgb, ink_rgb


def _craft_character_prompt(concept: str, style_anchor: str, feedback: str = "") -> str:
    extra = f"\nPrevious attempt feedback to FIX completely: {feedback}" if feedback else ""
    res = call_gemma_json(
        "You are a Master Character Designer for Oswald / Cartoon Saloon / Hilda / Studio Ghibli 2D animated films. "
        "Write a single vivid, painterly image-generation prompt for ONE charming original full-body cartoon character "
        "standing cleanly in a slight three-quarter front pose, centered with generous margin around head and feet, "
        "on a completely flat uniform pale cream background. NO text, NO labels, NO split turnaround sheets, "
        "NO extra background scenery, NO props held in front of the face. Output ONLY JSON: {\"prompt\": \"...\"}.",
        f"Character concept: {concept}\nArt direction: {style_anchor}{extra}",
        temperature=0.45,
        num_predict=450,
    )
    raw = sanitize_wordless_prompt(res.get("prompt", concept))
    return (
        f"Single full-body 2D animated film character illustration, {raw}, "
        f"hand-painted gouache and soft warm ink linework, charming expressive face with clear eyes and gentle closed smile, "
        f"appealing rounded organic proportions, rich storybook shading and soft rim light, "
        f"standing fully visible from head to feet in slight three-quarter front view, "
        f"isolated on a solid plain uniform light cream studio background, zero text, zero watermarks, zero border"
    )


def _evaluate_character_art(card_jpg: Path, concept: str) -> dict[str, Any]:
    prompt = (
        f"You are an Animation Art Director evaluating a 2D character illustration for the concept: '{concept}'. "
        "Check strictly for: (1) single full-body character completely inside frame (head AND feet visible), "
        "(2) high artistic appeal, organic curves, appealing proportions, lush painterly shading, "
        "(3) expressive charming face with clean eyes and mouth, (4) zero text/labels/turnaround splits/extra limbs. "
        "Rate 1-10 on each dimension. Return ONLY JSON:\n"
        '{"scores":{"character_appeal":0,"organic_proportions":0,"facial_charm":0,'
        '"artistic_craft":0,"clean_fullbody_silhouette":0},"overall":0,'
        '"critical_defects":[],"feedback":"Short actionable prompt improvement if overall < 8"}'
    )
    return _ollama_vision_json(card_jpg, prompt)


def _detect_facial_landmarks(card_jpg: Path) -> dict[str, Any]:
    """Detects normalized (0..1) facial anchor coordinates on the 1024x1024 studio card."""
    prompt = (
        "Locate the character's facial landmarks in normalized image coordinates (x from 0.0 left to 1.0 right, "
        "y from 0.0 top to 1.0 bottom). Be precise to 3 decimal places. Return ONLY JSON:\n"
        '{"left_eye":[0.45,0.28],"right_eye":[0.55,0.28],"mouth_center":[0.50,0.34],'
        '"head_center":[0.50,0.28],"head_radius":0.14,"eye_radius":0.022,"facing":"front|left|right"}'
    )
    lm = _ollama_vision_json(card_jpg, prompt, max_dim=768)
    # Clamp sanity bounds
    def _pt(key: str, default: list[float]) -> list[float]:
        v = lm.get(key)
        if isinstance(v, list) and len(v) == 2:
            return [round(float(np.clip(float(v[0]), 0.15, 0.85)), 4), round(float(np.clip(float(v[1]), 0.08, 0.85)), 4)]
        return default

    return {
        "left_eye": _pt("left_eye", [0.46, 0.28]),
        "right_eye": _pt("right_eye", [0.54, 0.28]),
        "mouth_center": _pt("mouth_center", [0.50, 0.34]),
        "head_center": _pt("head_center", [0.50, 0.28]),
        "head_radius": round(float(np.clip(float(lm.get("head_radius", 0.14)), 0.06, 0.30)), 4),
        "eye_radius": round(float(np.clip(float(lm.get("eye_radius", 0.022)), 0.012, 0.045)), 4),
        "facing": str(lm.get("facing", "front")),
    }


def generate_character_art(
    char_id: str,
    name: str,
    concept: str,
    out_dir: Path,
    style_anchor: str = "Warm Oswald and Cartoon Saloon inspired 2D hand-painted gouache animation",
    target_score: float = 8.0,
    max_attempts: int = 3,
    base_seed: int = 101,
) -> CharacterArtResult:
    """Autonomously generates, critiques, and refines a high-appeal painted character sprite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feedback = ""
    best: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        prompt = _craft_character_prompt(concept, style_anchor, feedback=feedback)
        raw_p = out_dir / f"{char_id}_v{attempt}_raw.png"
        rgba_p = out_dir / f"{char_id}_v{attempt}_rgba.png"
        card_p = out_dir / f"{char_id}_v{attempt}_card.jpg"

        run_painted_factory(
            [
                {
                    "out_path": str(raw_p),
                    "cutout_path": str(rgba_p),
                    "prompt": prompt,
                    "width": 1024,
                    "height": 1024,
                    "steps": 9,
                    "seed": base_seed + attempt * 37,
                    "force": True,
                }
            ],
            out_dir / "_jobs",
        )
        w, h = _crop_and_normalize_rgba(rgba_p, target_size=1024)
        _make_studio_review_card(rgba_p, card_p)
        qa = _evaluate_character_art(card_p, concept)
        overall = float(qa.get("overall", 0))
        defects = qa.get("critical_defects") or []
        print(
            f"[ENGINE 1: CHAR ART] {name} attempt {attempt}/{max_attempts}: "
            f"overall={overall:.1f}/10, defects={defects}",
            flush=True,
        )
        cand = {
            "attempt": attempt,
            "prompt": prompt,
            "raw_p": raw_p,
            "rgba_p": rgba_p,
            "card_p": card_p,
            "qa": qa,
            "overall": overall,
            "defects": defects,
            "w": w,
            "h": h,
        }
        if best is None or overall > best["overall"]:
            best = cand
        if overall >= target_score and not defects:
            break
        feedback = f"Defects: {defects}. {qa.get('feedback', 'Improve charm, silhouette clarity, and full-body framing.')}"

    assert best is not None
    # Copy winning RGBA to canonical path
    final_rgba = out_dir / f"{char_id}_canonical.png"
    final_raw = out_dir / f"{char_id}_canonical_raw.png"
    final_rgba.write_bytes(best["rgba_p"].read_bytes())
    final_raw.write_bytes(best["raw_p"].read_bytes())

    landmarks = _detect_facial_landmarks(best["card_p"])
    unload_gemma()
    face_rgb, ink_rgb = _sample_face_colors(final_rgba, landmarks)

    return CharacterArtResult(
        char_id=char_id,
        name=name,
        concept=concept,
        rgba_path=str(final_rgba),
        raw_path=str(final_raw),
        prompt_used=best["prompt"],
        attempts=best["attempt"],
        qa_score=best["overall"],
        qa_scores={k: float(v) for k, v in (best["qa"].get("scores") or {}).items()},
        qa_verdict="PASS" if best["overall"] >= target_score else "BEST_EFFORT",
        landmarks=landmarks,
        face_fill_rgb=face_rgb,
        ink_outline_rgb=ink_rgb,
        width=best["w"],
        height=best["h"],
    )
