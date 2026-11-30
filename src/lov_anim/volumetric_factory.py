"""Phase B.6 — Volumetric 3D Character Factory & 9-Gate Quality Verification.

Orchestrates:
  1. Gemma 4 26B authoring of `VolumetricCharacterDNA` (stored in `AssetSpec.identity_bible`)
  2. Headless Blender 5.2.3 LTS Cycles OptiX GPU execution (`blender_volumetric_engine.py`)
     with real-time peak GPU VRAM sampling via `nvidia-smi`
  3. 9-Gate Volumetric Quality Acceptance Evaluation (target >= 8/10 volumetric appearance,
     >= 7/10 overall; rejects flat paper-puppetry unconditionally)
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from lov_anim.director import call_gemma_json

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
VISION_MODEL = os.environ.get("LOV_ANIM_VISION_MODEL", "gemma4:26b")
BLENDER_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "blender_volumetric_engine.py"


def author_volumetric_character_dna(
    role_brief: str,
    char_id: str,
    species_hint: str = "humanoid_child",
) -> dict[str, Any]:
    """Uses Gemma 4 26B to autonomously design a rich VolumetricCharacterDNA JSON (zero hardcoded geometry)."""
    system = (
        "You are a Pixar Character Art Director designing a stylized 3D volumetric cartoon character. "
        "Choose harmonious, appealing film-grade colors (NO neon/plastic colors), balanced cute stylized proportions, "
        "and coherent outfit/hair/ear choices. Output ONLY valid JSON."
    )
    prompt = f"""CHARACTER BRIEF: {role_brief}
CHAR_ID: {char_id}
SPECIES HINT: {species_hint}

Allowed enums:
- hair_style: "wavy_bob" | "messy_tufts" | "shoulder_waves" | "none"
- ear_style: "human" | "bear_round" | "fox_tall"
- outfit_style: "cloak_and_tunic" | "vest_and_scarf"
- hat_style: "none" | "chef_hat"

Return JSON:
{{
  "char_id": "{char_id}",
  "name": "Short appealing name",
  "species": "{species_hint}",
  "height_m": 1.26,
  "head_to_body_ratio": 0.32,
  "cheek_fullness": 0.90,
  "eye_scale": 1.05,
  "hair_style": "wavy_bob",
  "ear_style": "human",
  "outfit_style": "cloak_and_tunic",
  "hat_style": "none",
  "palette": {{
    "skin": "#F2C4A2",
    "blush": "#E68074",
    "hair": "#542E1B",
    "hair_highlight": "#8C5230",
    "iris": "#3B7A75",
    "lip": "#C86F66",
    "outer_garment": "#1E5664",
    "inner_garment": "#ECE3CC",
    "accent": "#C9523E",
    "pants": "#2B3A4D",
    "boots": "#4A3122",
    "metal": "#D8A74E"
  }}
}}"""
    dna = call_gemma_json(system, prompt, temperature=0.35, num_predict=900)
    dna["char_id"] = char_id
    return dna


def _sample_peak_vram(stop_evt: threading.Event, out_box: list[float]) -> None:
    peak = 0.0
    while not stop_evt.is_set():
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8").strip().splitlines()[0]
            val = float(raw)
            if val > peak:
                peak = val
        except Exception:
            pass
        stop_evt.wait(0.5)
    out_box[0] = peak


def run_blender_volumetric(
    mode: str,
    spec: dict[str, Any],
    spec_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Executes headless Blender 5.2.3 Cycles OptiX GPU job and measures wall time + peak GPU VRAM."""
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    stop_evt = threading.Event()
    peak_box = [0.0]
    mon = threading.Thread(target=_sample_peak_vram, args=(stop_evt, peak_box), daemon=True)
    mon.start()
    t0 = time.time()
    try:
        subprocess.run(
            [
                "blender", "--background",
                "--python", str(BLENDER_SCRIPT),
                "--", "--mode", mode, "--spec", str(spec_path), "--out", str(out_path),
            ],
            check=True,
        )
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    wall_s = round(time.time() - t0, 2)
    res: dict[str, Any] = {
        "mode": mode,
        "ok": out_path.is_file(),
        "out_path": str(out_path),
        "wall_s": wall_s,
        "peak_vram_mb": round(peak_box[0], 1),
    }
    m_file = out_path.parent / f"{out_path.stem}_metrics.json"
    if m_file.is_file():
        res.update(json.loads(m_file.read_text(encoding="utf-8")))
    return res


def evaluate_volumetric_9_gates(
    film_audit_jpg: Path,
    turnaround_jpgs: list[Path],
    has_dialogue_lipsync: bool = True,
) -> dict[str, Any]:
    """Runs Gemma 4 Vision across all 9 Phase B.6 Quality Acceptance Gates.

    Targets >= 8/10 for volumetric_appearance and >= 7/10 overall; rejects flat paper puppetry.
    """
    from PIL import Image
    import io

    def _encode_resized_jpg(p: Path, max_w: int = 1280) -> str:
        im = Image.open(p).convert("RGB")
        if im.width > max_w:
            im = im.resize((max_w, int(im.height * max_w / im.width)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    imgs = [_encode_resized_jpg(Path(film_audit_jpg), 1280)]
    for p in turnaround_jpgs[:2]:
        if Path(p).is_file():
            imgs.append(_encode_resized_jpg(Path(p), 1024))

    prompt = (
        "You are a Pixar Supervising Technical & Art Director auditing a volumetric 3D animated short film "
        "and its 4-angle character turnarounds.\n"
        "Rate 1-10 strictly on all 9 Phase B.6 Quality Acceptance Gates:\n"
        "1. volumetric_appearance (true 3D volume, soft rounded form, depth — reject if flat paper puppetry!)\n"
        "2. character_design (appeal, silhouette, proportions, materials)\n"
        "3. mesh_joint_deformation (smooth elbows/knees/shoulders without tearing or doll-joint gaps)\n"
        "4. facial_expressiveness (expressive 3D eyes, eyebrows, smiling/talking mouth)\n"
        "5. physical_weight_movement (grounded feet, natural walk/pose balance)\n"
        "6. lighting_env_integration (soft shadows, AO, warm lantern light on faces, 3D environment depth)\n"
        "7. identity_across_angles (consistent character from front, 3/4, side, back, and camera orbit)\n"
        "8. dialogue_lipsync (visible mouth shape variation during spoken dialogue)\n"
        "9. autonomous_reliability (clean error-free frames, zero unintended text/watermarks inside artwork)\n"
        "Set `resembles_flat_paper_puppetry` to true if characters look like flat 2D cutouts.\n"
        "Return ONLY JSON:\n"
        '{"scores": {"volumetric_appearance": 0, "character_design": 0, "mesh_joint_deformation": 0, '
        '"facial_expressiveness": 0, "physical_weight_movement": 0, "lighting_env_integration": 0, '
        '"identity_across_angles": 0, "dialogue_lipsync": 0, "autonomous_reliability": 0}, '
        '"overall": 0, "resembles_flat_paper_puppetry": false, "defects": ["..."], "fixes": ["..."]}'
    )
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
    res = json.loads(raw)
    scores = res.get("scores") or {}
    vol_score = float(scores.get("volumetric_appearance", 0))
    overall = float(res.get("overall", 0))
    flat_paper = bool(res.get("resembles_flat_paper_puppetry", False))
    res["passed"] = (not flat_paper) and (vol_score >= 8.0) and (overall >= 7.0) and has_dialogue_lipsync
    res["verdict"] = "PASS" if res["passed"] else "NEEDS_IMPROVEMENT"
    return res
