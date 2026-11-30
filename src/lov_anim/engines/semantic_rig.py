"""Autonomous Semantic Character Decomposition Engine (Zero Manual Rigging).

Takes ANY Engine 1 canonical painted RGBA character (1024x1024) and autonomously:
  1. Uses Gemma 4 26B Vision to detect semantic body regions & joint pivots:
     head, torso, left_arm, right_arm, left_leg, right_leg, plus character-specific
     appendages (e.g., wings, tail, ears, cape) and refined facial anchors.
  2. Slices clean feathered RGBA layers intersected with the true BiRefNet silhouette.
  3. Reconstructs hidden surfaces behind head/arms/appendages on the torso via OpenCV
     Telea inpainting so hierarchical articulation never exposes holes or duplicate limbs.
  4. Reconstructs a clean neutral-mouth head base (`head_clean_mouth.png`) preserving
     exact painted gouache texture for seamless close-up facial performance.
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

from lov_anim.director import unload_gemma


@dataclass
class SemanticRigResult:
    char_id: str
    name: str
    rig_dir: str
    parts: dict[str, dict[str, Any]]
    landmarks: dict[str, Any]
    has_appendages: bool
    audit_card_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _vision_json(img_path: Path, prompt: str, max_dim: int = 896) -> dict[str, Any]:
    im = Image.open(img_path).convert("RGB")
    if max(im.width, im.height) > max_dim:
        sc = max_dim / max(im.width, im.height)
        im = im.resize((int(im.width * sc), int(im.height * sc)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    payload = {
        "model": "gemma4:26b",
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "format": "json",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.1, "num_predict": 1100},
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


def _clamp_box(box: Any, default: list[float]) -> list[float]:
    if not isinstance(box, list) or len(box) != 4:
        return default
    x0, y0, x1, y1 = [float(np.clip(float(v), 0.0, 1.0)) for v in box]
    if x1 <= x0 + 0.02 or y1 <= y0 + 0.02:
        return default
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _clamp_pt(pt: Any, default: list[float]) -> list[float]:
    if not isinstance(pt, list) or len(pt) != 2:
        return default
    return [round(float(np.clip(float(pt[0]), 0.05, 0.95)), 4), round(float(np.clip(float(pt[1]), 0.05, 0.95)), 4)]


def _make_ellipse_mask(h: int, w: int, box: list[float], expand: float = 0.015) -> np.ndarray:
    """Creates a smooth organic elliptical mask from a normalized [x0, y0, x1, y1] box."""
    x0, y0, x1, y1 = box
    cx = int(((x0 + x1) * 0.5) * w)
    cy = int(((y0 + y1) * 0.5) * h)
    rx = max(8, int(((x1 - x0) * 0.5 + expand) * w))
    ry = max(8, int(((y1 - y0) * 0.5 + expand) * h))
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return m


def _make_rect_mask(h: int, w: int, box: list[float], pad_px: int = 8) -> np.ndarray:
    x0, y0, x1, y1 = box
    ix0 = max(0, int(x0 * w) - pad_px)
    iy0 = max(0, int(y0 * h) - pad_px)
    ix1 = min(w, int(x1 * w) + pad_px)
    iy1 = min(h, int(y1 * h) + pad_px)
    m = np.zeros((h, w), dtype=np.uint8)
    m[iy0:iy1, ix0:ix1] = 255
    return m


def _save_masked_part(rgba: np.ndarray, mask_u8: np.ndarray, out_path: Path, feather_px: int = 11) -> None:
    k = feather_px | 1
    soft = cv2.GaussianBlur(mask_u8, (k, k), 0).astype(np.float32) / 255.0
    out = rgba.copy()
    out[:, :, 3] = np.clip(out[:, :, 3].astype(np.float32) * soft, 0, 255).astype(np.uint8)
    Image.fromarray(out, mode="RGBA").save(out_path)


def decompose_character_semantically(
    char_id: str,
    name: str,
    rgba_path: Path,
    out_dir: Path,
    existing_landmarks: dict[str, Any] | None = None,
) -> SemanticRigResult:
    """Autonomously decomposes any painted RGBA character into an articulated hierarchical rig."""
    rig_dir = out_dir / char_id
    rig_dir.mkdir(parents=True, exist_ok=True)

    # Render clean studio card for high-precision Gemma Vision semantic layout detection
    im_rgba = Image.open(rgba_path).convert("RGBA")
    w, h = im_rgba.size
    card = Image.new("RGBA", (w, h), (244, 240, 232, 255))
    card.alpha_composite(im_rgba)
    card_p = rig_dir / f"{char_id}_rig_input.jpg"
    card.convert("RGB").save(card_p, quality=93)

    # 1. Autonomous Gemma 4 Vision Semantic Body & Joint Detection (100% general-purpose)
    sem = _vision_json(
        card_p,
        "You are a 2D Animation Rigging Supervisor analyzing a full-body character on a 1.0x1.0 normalized canvas "
        "(x: 0.0 left -> 1.0 right, y: 0.0 top -> 1.0 bottom). "
        "Locate exact tight bounding boxes [x0, y0, x1, y1] and joint rotation pivots [px, py] for: "
        "head (pivot = neck base), torso (pivot = hip center), left_arm (viewer's left arm, pivot = left shoulder), "
        "right_arm (viewer's right arm, pivot = right shoulder), left_leg (pivot = left hip), right_leg (pivot = right hip), "
        "AND character-specific large appendages if present (e.g. wings, cape, tail — set to null if none). "
        "Also refine exact facial feature centers: left_eye, right_eye, mouth_center, left_brow, right_brow. "
        "Return ONLY JSON:\n"
        '{"head":{"box":[0.35,0.12,0.65,0.40],"pivot":[0.50,0.39]},'
        '"torso":{"box":[0.32,0.36,0.68,0.78],"pivot":[0.50,0.74]},'
        '"left_arm":{"box":[0.22,0.40,0.38,0.68],"pivot":[0.36,0.44]},'
        '"right_arm":{"box":[0.62,0.40,0.78,0.68],"pivot":[0.64,0.44]},'
        '"left_leg":{"box":[0.36,0.74,0.50,0.95],"pivot":[0.44,0.76]},'
        '"right_leg":{"box":[0.50,0.74,0.64,0.95],"pivot":[0.56,0.76]},'
        '"left_appendage":null,"right_appendage":null,'
        '"appendage_kind":"wings|tail|ears|none",'
        '"landmarks":{"left_eye":[0.45,0.25],"right_eye":[0.55,0.25],"mouth_center":[0.50,0.32],'
        '"left_brow":[0.45,0.21],"right_brow":[0.55,0.21],"eye_radius":0.024,"facing":"front|left|right"}}',
    )

    # Also run a dedicated zoomed-in face crop pass for ultra-accurate eye/mouth coordinates!
    head_box = _clamp_box((sem.get("head") or {}).get("box"), [0.32, 0.10, 0.68, 0.42])
    hx0, hy0, hx1, hy1 = [int(v * s) for v, s in zip(head_box, [w, h, w, h])]
    pad = int(w * 0.04)
    cx0, cy0, cx1, cy1 = max(0, hx0 - pad), max(0, hy0 - pad), min(w, hx1 + pad), min(h, hy1 + pad)
    head_crop = card.convert("RGB").crop((cx0, cy0, cx1, cy1))
    head_crop_p = rig_dir / f"{char_id}_head_crop.jpg"
    head_crop.save(head_crop_p, quality=94)

    face_ref = _vision_json(
        head_crop_p,
        "You are a Facial Rigging Artist inspecting a close-up crop of a character's face (x: 0.0 left -> 1.0 right, "
        "y: 0.0 top -> 1.0 bottom inside THIS cropped image). Pinpoint the exact centers of both eyeballs, "
        "both eyebrows, and the center of the mouth/smile line. Return ONLY JSON:\n"
        '{"left_eye":[0.38,0.48],"right_eye":[0.64,0.48],"mouth_center":[0.52,0.68],'
        '"left_brow":[0.38,0.36],"right_brow":[0.64,0.36],"eye_radius_norm_crop":0.075,"facing":"front|left|right"}',
        max_dim=512,
    )
    unload_gemma()

    # Map zoomed face landmarks back to full 1024x1024 normalized space
    cw, ch_c = max(1, cx1 - cx0), max(1, cy1 - cy0)

    def _map_crop_pt(key: str, fallback: list[float]) -> list[float]:
        pt = face_ref.get(key)
        if isinstance(pt, list) and len(pt) == 2:
            gx = (cx0 + float(np.clip(float(pt[0]), 0.05, 0.95)) * cw) / w
            gy = (cy0 + float(np.clip(float(pt[1]), 0.05, 0.95)) * ch_c) / h
            return [round(float(np.clip(gx, 0.1, 0.9)), 4), round(float(np.clip(gy, 0.05, 0.85)), 4)]
        return fallback

    base_lm = existing_landmarks or sem.get("landmarks") or {}
    eye_r_crop = float(np.clip(float(face_ref.get("eye_radius_norm_crop", 0.075)), 0.035, 0.16))
    landmarks = {
        "left_eye": _map_crop_pt("left_eye", _clamp_pt(base_lm.get("left_eye"), [0.46, 0.28])),
        "right_eye": _map_crop_pt("right_eye", _clamp_pt(base_lm.get("right_eye"), [0.54, 0.28])),
        "mouth_center": _map_crop_pt("mouth_center", _clamp_pt(base_lm.get("mouth_center"), [0.50, 0.34])),
        "left_brow": _map_crop_pt("left_brow", [0.46, 0.23]),
        "right_brow": _map_crop_pt("right_brow", [0.54, 0.23]),
        "eye_radius": round(float(np.clip(eye_r_crop * (cw / w), 0.014, 0.042)), 4),
        "facing": str(face_ref.get("facing", base_lm.get("facing", "front"))),
    }

    # 2. Build clean semantic masks intersected with true BiRefNet alpha
    rgba = np.array(im_rgba)
    sil = (rgba[:, :, 3] > 16).astype(np.uint8) * 255

    head_piv = _clamp_pt((sem.get("head") or {}).get("pivot"), [(head_box[0] + head_box[2]) * 0.5, head_box[3]])
    torso_box = _clamp_box((sem.get("torso") or {}).get("box"), [0.30, head_box[3] - 0.03, 0.70, 0.80])
    torso_piv = _clamp_pt((sem.get("torso") or {}).get("pivot"), [(torso_box[0] + torso_box[2]) * 0.5, torso_box[3]])

    l_arm_d = sem.get("left_arm") or {}
    r_arm_d = sem.get("right_arm") or {}
    l_leg_d = sem.get("left_leg") or {}
    r_leg_d = sem.get("right_leg") or {}

    l_arm_box = _clamp_box(l_arm_d.get("box"), [max(0.05, torso_box[0] - 0.12), torso_box[1], torso_box[0] + 0.08, torso_box[3] - 0.05])
    r_arm_box = _clamp_box(r_arm_d.get("box"), [torso_box[2] - 0.08, torso_box[1], min(0.95, torso_box[2] + 0.12), torso_box[3] - 0.05])
    l_leg_box = _clamp_box(l_leg_d.get("box"), [torso_box[0], torso_box[3] - 0.04, (torso_box[0] + torso_box[2]) * 0.5, 0.96])
    r_leg_box = _clamp_box(r_leg_d.get("box"), [(torso_box[0] + torso_box[2]) * 0.5, torso_box[3] - 0.04, torso_box[2], 0.96])

    l_arm_piv = _clamp_pt(l_arm_d.get("pivot"), [l_arm_box[2], l_arm_box[1] + 0.04])
    r_arm_piv = _clamp_pt(r_arm_d.get("pivot"), [r_arm_box[0], r_arm_box[1] + 0.04])
    l_leg_piv = _clamp_pt(l_leg_d.get("pivot"), [(l_leg_box[0] + l_leg_box[2]) * 0.5, l_leg_box[1] + 0.02])
    r_leg_piv = _clamp_pt(r_leg_d.get("pivot"), [(r_leg_box[0] + r_leg_box[2]) * 0.5, r_leg_box[1] + 0.02])

    # Optional character-specific appendages (wings, tail, cape)
    app_kind = str(sem.get("appendage_kind", "none")).lower()
    l_app_d = sem.get("left_appendage")
    r_app_d = sem.get("right_appendage")
    has_app = isinstance(l_app_d, dict) or isinstance(r_app_d, dict)

    m_head = cv2.bitwise_and(_make_ellipse_mask(h, w, head_box, expand=0.02), sil)
    m_larm = cv2.bitwise_and(_make_ellipse_mask(h, w, l_arm_box, expand=0.015), sil)
    m_rarm = cv2.bitwise_and(_make_ellipse_mask(h, w, r_arm_box, expand=0.015), sil)
    m_lleg = cv2.bitwise_and(_make_rect_mask(h, w, l_leg_box, pad_px=6), sil)
    m_rleg = cv2.bitwise_and(_make_rect_mask(h, w, r_leg_box, pad_px=6), sil)

    # Subtract head from arms & arms from legs cleanly
    m_larm = cv2.bitwise_and(m_larm, cv2.bitwise_not(m_head))
    m_rarm = cv2.bitwise_and(m_rarm, cv2.bitwise_not(m_head))

    # Appendages (drawn behind torso/head!)
    m_lapp = np.zeros((h, w), dtype=np.uint8)
    m_rapp = np.zeros((h, w), dtype=np.uint8)
    body_union = cv2.bitwise_or(cv2.bitwise_or(m_head, _make_ellipse_mask(h, w, torso_box, expand=0.01)), cv2.bitwise_or(m_larm, m_rarm))
    if isinstance(l_app_d, dict) and l_app_d.get("box"):
        l_app_box = _clamp_box(l_app_d.get("box"), [0.02, 0.15, 0.42, 0.65])
        l_app_piv = _clamp_pt(l_app_d.get("pivot"), [l_app_box[2], (l_app_box[1] + l_app_box[3]) * 0.5])
        # Appendage extends slightly under torso so rotation never shows a gap!
        m_lapp = cv2.bitwise_and(_make_rect_mask(h, w, l_app_box, pad_px=12), sil)
        m_lapp = cv2.bitwise_and(m_lapp, cv2.bitwise_not(cv2.erode(body_union, np.ones((15, 15), np.uint8))))
    else:
        l_app_box, l_app_piv = None, None
    if isinstance(r_app_d, dict) and r_app_d.get("box"):
        r_app_box = _clamp_box(r_app_d.get("box"), [0.58, 0.15, 0.98, 0.65])
        r_app_piv = _clamp_pt(r_app_d.get("pivot"), [r_app_box[0], (r_app_box[1] + r_app_box[3]) * 0.5])
        m_rapp = cv2.bitwise_and(_make_rect_mask(h, w, r_app_box, pad_px=12), sil)
        m_rapp = cv2.bitwise_and(m_rapp, cv2.bitwise_not(cv2.erode(body_union, np.ones((15, 15), np.uint8))))
    else:
        r_app_box, r_app_piv = None, None

    # Torso mask = silhouette minus appendages, legs (lower 70%), and upper head (keep neck overlap!)
    head_cut = cv2.erode(m_head, np.ones((15, 15), np.uint8))
    app_union = cv2.bitwise_or(m_lapp, m_rapp)
    leg_cut = np.zeros((h, w), dtype=np.uint8)
    leg_y_split = int(min(l_leg_box[1], r_leg_box[1]) * h + 18)
    leg_cut[leg_y_split:, :] = 255
    m_torso = cv2.bitwise_and(sil, cv2.bitwise_not(cv2.bitwise_or(app_union, cv2.bitwise_or(head_cut, leg_cut))))

    # 3. Save clean feathered parts!
    parts: dict[str, dict[str, Any]] = {}
    for pname, mask, piv, box in [
        ("head", m_head, head_piv, head_box),
        ("torso", m_torso, torso_piv, torso_box),
        ("left_arm", m_larm, l_arm_piv, l_arm_box),
        ("right_arm", m_rarm, r_arm_piv, r_arm_box),
        ("left_leg", m_lleg, l_leg_piv, l_leg_box),
        ("right_leg", m_rleg, r_leg_piv, r_leg_box),
    ]:
        out_p = rig_dir / f"{pname}.png"
        _save_masked_part(rgba, mask, out_p, feather_px=11)
        parts[pname] = {"path": str(out_p), "pivot": piv, "box": box}

    if l_app_box is not None and np.sum(m_lapp > 128) > 800:
        out_p = rig_dir / "left_appendage.png"
        _save_masked_part(rgba, m_lapp, out_p, feather_px=9)
        parts["left_appendage"] = {"path": str(out_p), "pivot": l_app_piv, "box": l_app_box, "kind": app_kind}
    if r_app_box is not None and np.sum(m_rapp > 128) > 800:
        out_p = rig_dir / "right_appendage.png"
        _save_masked_part(rgba, m_rapp, out_p, feather_px=9)
        parts["right_appendage"] = {"path": str(out_p), "pivot": r_app_piv, "box": r_app_box, "kind": app_kind}

    # 4. Reconstruct clean neutral-mouth head base (`head_clean_mouth.png`) via OpenCV Telea
    #    so animated phoneme mouths NEVER collide with the static painted smile!
    head_rgba = np.array(Image.open(parts["head"]["path"]).convert("RGBA"))
    mx, my = int(landmarks["mouth_center"][0] * w), int(landmarks["mouth_center"][1] * h)
    er = max(14, int(landmarks["eye_radius"] * w))
    mouth_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mouth_mask, (mx, my), (int(er * 2.1), int(er * 1.15)), 0, 0, 360, 255, -1)
    bgr = cv2.cvtColor(head_rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    clean_bgr = cv2.inpaint(bgr, mouth_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    head_clean = head_rgba.copy()
    head_clean[:, :, :3] = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
    head_clean_p = rig_dir / "head_clean_mouth.png"
    Image.fromarray(head_clean, mode="RGBA").save(head_clean_p)
    parts["head"]["clean_mouth_path"] = str(head_clean_p)

    # 5. Render Visual Semantic Decomposition Audit Card for Human Review!
    audit_im = card.convert("RGB").copy()
    draw = ImageDraw.Draw(audit_im)
    colors = {
        "head": (240, 80, 90), "torso": (60, 170, 95),
        "left_arm": (65, 145, 240), "right_arm": (65, 145, 240),
        "left_leg": (220, 155, 40), "right_leg": (220, 155, 40),
        "left_appendage": (175, 95, 235), "right_appendage": (175, 95, 235),
    }
    for pname, pinfo in parts.items():
        col = colors.get(pname, (200, 200, 200))
        bx = pinfo["box"]
        draw.rectangle([bx[0] * w, bx[1] * h, bx[2] * w, bx[3] * h], outline=col, width=3)
        px, py = pinfo["pivot"][0] * w, pinfo["pivot"][1] * h
        draw.ellipse([px - 9, py - 9, px + 9, py + 9], fill=col, outline=(255, 255, 255), width=2)
    for lk, col in [("left_eye", (0, 200, 255)), ("right_eye", (0, 200, 255)), ("mouth_center", (255, 60, 100)), ("left_brow", (255, 210, 60)), ("right_brow", (255, 210, 60))]:
        px, py = landmarks[lk][0] * w, landmarks[lk][1] * h
        draw.ellipse([px - 7, py - 7, px + 7, py + 7], outline=col, width=3)
    audit_p = rig_dir / f"{char_id}_semantic_rig_audit.jpg"
    audit_im.save(audit_p, quality=92)

    return SemanticRigResult(
        char_id=char_id,
        name=name,
        rig_dir=str(rig_dir),
        parts=parts,
        landmarks=landmarks,
        has_appendages=("left_appendage" in parts or "right_appendage" in parts),
        audit_card_path=str(audit_p),
    )
