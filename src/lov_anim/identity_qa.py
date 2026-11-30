"""Phase B.5 Persistent Character Identity & Mandatory Continuity QA Gates.

Implements:
1. Canonical character model sheet builder & foreground Lab palette signatures (head/hair + costume).
2. Deterministic Lab identity distance between canonical reference cutout and pose/expression variants.
3. Mandatory Gemma 4 Vision rejection gates for:
   - identity_drift
   - costume_change
   - broken_anatomy
   - unintended_text
   - major_continuity_error
   ANY triggered hard gate forces `passed=False` regardless of aggregate aesthetic score.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from lov_anim.color_grade import rgb01_to_lab

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
VISION_MODEL = os.environ.get("LOV_ANIM_VISION_MODEL", "gemma4:26b")

MANDATORY_GATES = (
    "identity_drift",
    "costume_change",
    "broken_anatomy",
    "unintended_text",
    "major_continuity_error",
)


def _crop_to_alpha_bbox(rgba: Image.Image) -> Image.Image:
    arr = np.asarray(rgba)
    mask = arr[..., 3] > 32
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return rgba
    return rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def extract_cutout_palette_signature(cutout_png: Path) -> dict[str, Any]:
    """Extracts separate CIE-Lab colour signatures for head/hair (top 32%) and costume (32%–82%)."""
    im = _crop_to_alpha_bbox(Image.open(cutout_png).convert("RGBA"))
    w, h = im.size
    arr = np.asarray(im, dtype=np.float32)
    rgb = arr[..., :3] / 255.0
    alpha = arr[..., 3] > 128

    def _band_mean(y0_f: float, y1_f: float) -> list[float]:
        y0, y1 = int(h * y0_f), max(int(h * y0_f) + 1, int(h * y1_f))
        band_mask = alpha[y0:y1, :]
        if not np.any(band_mask):
            return [50.0, 0.0, 0.0]
        pix = rgb[y0:y1, :][band_mask]
        lab = rgb01_to_lab(pix)
        return [round(float(v), 2) for v in lab.mean(axis=0)]

    return {
        "cutout": str(cutout_png),
        "bbox_aspect": round(w / max(1, h), 3),
        "head_hair_lab": _band_mean(0.0, 0.30),
        "costume_lab": _band_mean(0.30, 0.82),
    }


def compute_cutout_identity_distance(ref_cutout: Path, variant_cutout: Path) -> dict[str, Any]:
    """Computes deterministic Lab colour & proportion drift between canonical ref and pose variant."""
    s_ref = extract_cutout_palette_signature(ref_cutout)
    s_var = extract_cutout_palette_signature(variant_cutout)
    head_delta = float(np.linalg.norm(np.array(s_ref["head_hair_lab"]) - np.array(s_var["head_hair_lab"])))
    costume_delta = float(np.linalg.norm(np.array(s_ref["costume_lab"]) - np.array(s_var["costume_lab"])))
    aspect_delta = abs(s_ref["bbox_aspect"] - s_var["bbox_aspect"])
    return {
        "head_hair_lab_delta": round(head_delta, 2),
        "costume_lab_delta": round(costume_delta, 2),
        "aspect_delta": round(aspect_delta, 3),
        "deterministic_pass": head_delta <= 20.0 and costume_delta <= 22.0 and aspect_delta <= 0.35,
    }


def build_pose_comparison_sheet(
    ref_cutout: Path,
    variant_cutout: Path,
    char_name: str,
    pose_name: str,
    out_jpg: Path,
) -> Path:
    """Renders a clean side-by-side comparison sheet on neutral mid-gray for identity QA."""
    tw, th, pad, hh = 420, 540, 12, 28
    canvas = Image.new("RGB", (2 * tw + 3 * pad, th + hh + 2 * pad), (128, 132, 140))
    draw = ImageDraw.Draw(canvas)
    for idx, (p, label) in enumerate([(ref_cutout, f"CANONICAL MODEL: {char_name}"), (variant_cutout, f"POSE VARIANT: {pose_name}")]):
        x = pad + idx * (tw + pad)
        draw.rectangle([x, pad, x + tw, pad + hh], fill=(28, 32, 40))
        draw.text((x + 8, pad + 7), label, fill=(245, 245, 245))
        fg = _crop_to_alpha_bbox(Image.open(p).convert("RGBA"))
        fg.thumbnail((tw - 20, th - 20), Image.Resampling.LANCZOS)
        tile = Image.new("RGBA", (tw, th), (175, 178, 184, 255))
        tile.alpha_composite(fg, ((tw - fg.width) // 2, th - fg.height - 8))
        canvas.paste(tile.convert("RGB"), (x, pad + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=90)
    return out_jpg


def _call_gemma_vision_json(image_paths: list[Path], prompt: str) -> dict[str, Any]:
    imgs = [base64.b64encode(Path(p).read_bytes()).decode("ascii") for p in image_paths]
    payload = {
        "model": VISION_MODEL,
        "messages": [{"role": "user", "content": prompt, "images": imgs}],
        "format": "json",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.15, "num_predict": 1400},
    }
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str((data.get("message") or {}).get("content") or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S).strip()
    s, e = raw.find("{"), raw.rfind("}")
    if s != -1 and e > s:
        raw = raw[s : e + 1]
    return json.loads(raw)


def verify_pose_identity_gate(
    ref_cutout: Path,
    variant_cutout: Path,
    char_name: str,
    pose_name: str,
    canonical_spec: str,
    out_sheet: Path,
) -> dict[str, Any]:
    """Mandatory identity gate comparing a generated pose variant against the canonical character model."""
    dist = compute_cutout_identity_distance(ref_cutout, variant_cutout)
    sheet = build_pose_comparison_sheet(ref_cutout, variant_cutout, char_name, pose_name, out_sheet)

    prompt = (
        f"You are a Lead Character Continuity Supervisor auditing a pose variant for character '{char_name}'.\n"
        f"CANONICAL SPEC: {canonical_spec}\n"
        "Compare LEFT (CANONICAL MODEL) vs RIGHT (POSE VARIANT) strictly.\n"
        "Set a boolean gate to true if ANY violation exists:\n"
        "- identity_drift: hair color, hairstyle, face structure, age, or skin tone changed.\n"
        "- costume_change: clothing color, cloak/vest/scarf/props added, removed, or changed.\n"
        "- broken_anatomy: extra/missing limbs, distorted hands/face, or severed body parts.\n"
        "- unintended_text: any letters, words, numbers, or watermark visible.\n"
        "- major_continuity_error: completely different art style or character facing opposite direction.\n"
        "Return ONLY JSON:\n"
        '{"identity_score": 0, "gates": {"identity_drift": false, "costume_change": false, '
        '"broken_anatomy": false, "unintended_text": false, "major_continuity_error": false}, '
        '"defects": ["..."]}'
    )
    vqa = _call_gemma_vision_json([sheet], prompt)
    gates = {k: bool((vqa.get("gates") or {}).get(k, False)) for k in MANDATORY_GATES}
    triggered = [k for k, v in gates.items() if v]
    # Hard mandatory rejection rule: ANY gate triggered OR deterministic palette drift fails unconditionally
    passed = (len(triggered) == 0) and dist["deterministic_pass"] and float(vqa.get("identity_score", 0)) >= 7.0
    return {
        "char_name": char_name,
        "pose_name": pose_name,
        "passed": passed,
        "identity_score": vqa.get("identity_score", 0),
        "gates": gates,
        "triggered_gates": triggered,
        "deterministic_metrics": dist,
        "defects": vqa.get("defects") or [],
        "sheet": str(sheet),
    }


def verify_film_continuity_gates(
    audit_sheet: Path,
    seam_sheet: Path,
    num_shots: int,
    canonical_summary: str,
) -> dict[str, Any]:
    """Mandatory film-level QA gate inspecting BOTH the shot audit sheet AND cross-shot seam sheet.

    Rejects unconditionally if ANY mandatory gate triggers (identity_drift, costume_change,
    broken_anatomy, unintended_text, major_continuity_error), regardless of aesthetic score.
    """
    prompt = (
        "You are a Supervising Animation Director performing a MANDATORY CONTINUITY & QUALITY GATE.\n"
        f"CANONICAL CHARACTERS & WORLD: {canonical_summary}\n"
        f"You are viewing TWO images:\n"
        f"1) Shot Audit Sheet (Shots 1..{num_shots} in order)\n"
        f"2) Cross-Shot Continuity Seam Sheet (CUT N OUT vs CUT N IN)\n\n"
        "Judge strictly against professional 2D animated feature standards.\n"
        "Set any boolean gate to true if you see a clear violation anywhere in the film:\n"
        "- identity_drift: a character's hair color, face, or age changes between frames/shots.\n"
        "- costume_change: a character's outfit, cloak, vest, scarf, or held prop changes unexpectedly.\n"
        "- broken_anatomy: extra/missing limbs, warped faces, or impossible proportions.\n"
        "- unintended_text: any text, letters, numbers, or watermarks rendered INSIDE the 16:9 artwork itself "
        "(IGNORE the dark gray contact-sheet header bars above each tile like 'Phase B.5 Film t=...' or 'CUT N OUT').\n"
        "- major_continuity_error: jarring palette/time-of-day jump or disconnected repeated shot.\n"
        "Also list 1-based `failed_shots` indices (e.g. [2, 6]) that need selective regeneration.\n"
        "Return ONLY JSON:\n"
        '{"scores": {"character_design": 0, "identity_consistency": 0, "environment_continuity": 0, '
        '"lighting_color_cohesion": 0, "composition_framing": 0}, "overall": 0, '
        '"gates": {"identity_drift": false, "costume_change": false, "broken_anatomy": false, '
        '"unintended_text": false, "major_continuity_error": false}, '
        '"failed_shots": [], "defects": ["..."], "fixes": ["..."]}'
    )
    vqa = _call_gemma_vision_json([audit_sheet, seam_sheet], prompt)
    gates = {k: bool((vqa.get("gates") or {}).get(k, False)) for k in MANDATORY_GATES}
    triggered = [k for k, v in gates.items() if v]
    overall = float(vqa.get("overall") or 0.0)
    # Mandatory gate rule: ANY triggered gate rejects even if overall >= 7.0
    passed = (len(triggered) == 0) and (overall >= 7.0)
    failed_shots = [
        int(s) for s in (vqa.get("failed_shots") or [])
        if isinstance(s, (int, float, str)) and str(s).isdigit() and 1 <= int(s) <= num_shots
    ]
    return {
        "passed": passed,
        "verdict": "PASS" if passed else "REJECTED_MANDATORY_GATE" if triggered else "BELOW_QUALITY_THRESHOLD",
        "overall": overall,
        "scores": vqa.get("scores") or {},
        "gates": gates,
        "triggered_gates": triggered,
        "failed_shots": sorted(set(failed_shots)),
        "defects": vqa.get("defects") or [],
        "fixes": vqa.get("fixes") or [],
    }
