"""LOV Organic Vector Animation Engine — Autonomous 15-Second Oswald-Inspired Cartoon Benchmark.

Pipeline:
  1. Gemma 4 26B authors original whimsical world palette, 2 charming contrasting organic Bézier characters,
     and warm spoken dialogue (zero hardcoded characters or story).
  2. Persists WorldSpec & AssetSpecs in StudioStore (preserving all 5 data contracts).
  3. Synthesizes Orpheus 3B dialogue (`jess` + `leo`) + Preston Blair A-H+X visemes.
  4. Renders 15.0s @ 30fps (450 frames, 1920x1080) via deterministic Canvas2D Bézier engine (`organic_vector_engine.html`).
  5. Muxes dialogue + gentle ambience, runs Temporal QA + Gemma 4 Vision QA, and uploads to Google Drive.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from lov_anim.audio_lipsync import (
    extract_visemes_from_wav,
    mux_dialogue_and_ambience,
    synthesize_orpheus_dialogue,
)
from lov_anim.director import call_gemma_json, unload_gemma
from lov_anim.schemas import AssetSpec, PartGeometry, WorldSpec
from lov_anim.store import StudioStore
from lov_anim.vision_qa import run_temporal_qa

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "runtime"
OUT_BASE = ROOT.parent / "output" / "organic_vector"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

YTA_SRC = "/home/viki/.gemini/antigravity/scratch/yt_autopilot/src"
if YTA_SRC not in sys.path:
    sys.path.append(YTA_SRC)


def _make_grid_sheet(mp4_path: Path, out_jpg: Path, prefix: str, timestamps: list[float]) -> Path:
    cols, rows = 3, (len(timestamps) + 2) // 3
    tw, th, pad, hh = 560, 315, 8, 24
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hh) + (rows + 1) * pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    tmp = mp4_path.parent / f"_grid_{mp4_path.stem}"
    tmp.mkdir(exist_ok=True)
    for i, ts in enumerate(timestamps):
        fp = tmp / f"g_{i}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4_path), "-frames:v", "1", "-q:v", "3", str(fp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        r, c = divmod(i, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + hh + pad)
        draw.rectangle([x, y, x + tw, y + hh], fill=(32, 36, 44))
        draw.text((x + 8, y + 5), f"{prefix} t={ts:.1f}s", fill=(240, 240, 240))
        canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=92)
    return out_jpg


def _gemma_cartoon_qa(sheet_jpg: Path) -> dict[str, Any]:
    im = Image.open(sheet_jpg).convert("RGB")
    if im.width > 1280:
        im = im.resize((1280, int(im.height * 1280 / im.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    prompt = (
        "You are an Animation Showrunner for Oswald / Bluey / Hilda reviewing a 6-frame contact sheet from a "
        "15-second 2D Organic Vector Cartoon. Rate 1-10 on: artistic_appeal, organic_curves_silhouettes, "
        "color_palette_lighting, facial_expressions_lipsync, environment_charm, overall. "
        "Ignore the dark header labels above each tile. Return ONLY JSON:\n"
        '{"scores":{"artistic_appeal":0,"organic_curves_silhouettes":0,"color_palette_lighting":0,'
        '"facial_expressions_lipsync":0,"environment_charm":0},"overall":0,"verdict":"PASS|NEEDS_POLISH","defects":["..."],"fixes":["..."]}'
    )
    payload = {
        "model": "gemma4:26b",
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        "format": "json",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_predict": 800},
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


def run_organic_vector_15s() -> dict[str, Any]:
    print("\n=== ORGANIC VECTOR ANIMATION ENGINE: 15-Second Oswald-Inspired Cartoon ===", flush=True)
    t0 = time.time()
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    audio_dir = OUT_BASE / "audio"
    audio_dir.mkdir(exist_ok=True)
    store = StudioStore(OUT_BASE / "organic_vector_bible.sqlite")

    # 1. Gemma 4 26B autonomously authors 2 charming contrasting characters, whimsical town palette & warm dialogue
    t_g0 = time.time()
    creative = call_gemma_json(
        "You are the Creator & Art Director of a charming, warm, Oswald / Bluey / Hilda-inspired 2D cartoon series. "
        "Design 2 adorable, distinct, original storybook characters (harmonious pastel + jewel-tone colors, soft warm outlines), "
        "a cheerful whimsical garden-town palette, and 2 short warm lines of spoken dialogue for a 15-second scene where "
        "Character A walks down a sunny garden lane carrying a glowing golden honey-lantern and shares it with Character B. "
        "Output ONLY valid JSON.",
        """Allowed enums:
- ear_style: "round_bear" | "long_bunny" | "pointed_fox" | "none"
- hat_style: "bowler" | "beret" | "none"
- tail_style: "fluffy_puff" | "fox_brush" | "none"

Return JSON:
{
  "title": "Charming episode title",
  "environment": {
    "palette": {
      "sky_top": "#74C0E3", "sky_mid": "#BBE5F5", "sky_horizon": "#FFF0C6",
      "hill_far": "#9BD3A0", "hill_near": "#76BF7E",
      "tree_a": "#4DA86F", "tree_b": "#6AC27E",
      "cottage_a": "#FFE6B8", "roof_a": "#E06D58",
      "cottage_b": "#D8ECFA", "roof_b": "#F2A556",
      "grass_top": "#89D07B", "grass_bot": "#5BA65E",
      "outline": "#2B2438"
    }
  },
  "characters": [
    {
      "char_id": "char_a", "name": "...", "ear_style": "round_bear", "hat_style": "bowler", "tail_style": "fluffy_puff",
      "width": 114, "height": 188, "scale": 1.0,
      "palette": {"body":"#58A5CE","belly":"#DFF3FC","accent":"#F4A261","hat":"#3E6E8C","cheek":"#FF9AA2","outline":"#2B2438"}
    },
    {
      "char_id": "char_b", "name": "...", "ear_style": "long_bunny", "hat_style": "beret", "tail_style": "fluffy_puff",
      "width": 106, "height": 178, "scale": 0.96,
      "palette": {"body":"#F4B860","belly":"#FFF3D6","accent":"#E06D58","hat":"#529972","cheek":"#FF8FA3","outline":"#2B2438"}
    }
  ],
  "line_a": "Warm friendly greeting from A about sharing the glowing honey-lantern (8-12 words)",
  "line_b": "Delighted joyful reply from B (8-12 words)"
}""",
        temperature=0.45,
        num_predict=1400,
    )
    unload_gemma()
    gemma_s = round(time.time() - t_g0, 2)
    print(f"[GEMMA] Authored '{creative['title']}' in {gemma_s}s", flush=True)

    # Persist WorldSpec & AssetSpecs in StudioStore (5 data contracts preserved!)
    world = WorldSpec(
        world_id="organic_vector_town_01",
        title=str(creative["title"]),
        genre="oswald_inspired_2d_cartoon",
        art_direction="Warm continuous Bézier 2D cartoon with seamless limbs, soft gradients, and layered parallax",
    )
    store.save_world(world)
    for c in creative["characters"]:
        store.save_asset(
            AssetSpec(
                asset_id=c["char_id"],
                asset_type="character",
                world_id=world.world_id,
                description=f"Organic vector character {c.get('name', c['char_id'])}",
                parts=[PartGeometry(part_id="organic_bezier_body", z_order=0)],
                identity_bible={"organic_dna": c},
            )
        )

    # 2. Synthesize real Orpheus 3B dialogue + Preston Blair visemes
    t_aud0 = time.time()
    wav_a, _ = synthesize_orpheus_dialogue(creative["line_a"], "orpheus:leo", audio_dir / "line_a.wav")
    wav_b, _ = synthesize_orpheus_dialogue(creative["line_b"], "orpheus:jess", audio_dir / "line_b.wav")
    vis_a = [{"start_s": v.start_s, "end_s": v.end_s, "viseme": v.viseme} for v in extract_visemes_from_wav(wav_a, offset_s=3.6)]
    vis_b = [{"start_s": v.start_s, "end_s": v.end_s, "viseme": v.viseme} for v in extract_visemes_from_wav(wav_b, offset_s=8.4)]
    audio_s = round(time.time() - t_aud0, 2)
    print(f"[ORPHEUS] Dialogue + visemes ({len(vis_a)} + {len(vis_b)} cues) in {audio_s}s", flush=True)

    # 3. Build deterministic 15-second Organic Vector Scene choreography (walk -> dialogue -> handoff -> joyful hop!)
    ca, cb = creative["characters"][0], creative["characters"][1]
    ca["phase"] = 0.0
    cb["phase"] = 1.4
    ca["visemes"] = vis_a
    cb["visemes"] = vis_b

    ca["keyframes"] = [
        {"t": 0.0, "x": 260, "y": 930, "facing": 1, "walk_speed": 1.0, "emotion": "happy", "arm_reach": 0.25, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": 0.0, "lean": 0.04},
        {"t": 3.4, "x": 790, "y": 930, "facing": 1, "walk_speed": 1.0, "emotion": "happy", "arm_reach": 0.30, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": 0.0, "lean": 0.04},
        {"t": 3.6, "x": 800, "y": 930, "facing": 1, "walk_speed": 0.0, "emotion": "happy", "arm_reach": 0.32, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": -0.05, "lean": 0.0},
        {"t": 6.6, "x": 800, "y": 930, "facing": 1, "walk_speed": 0.0, "emotion": "excited", "arm_reach": 0.92, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": 0.02, "lean": 0.06},
        {"t": 8.4, "x": 800, "y": 930, "facing": 1, "walk_speed": 0.0, "emotion": "happy", "arm_reach": 0.10, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": 0.0, "lean": 0.0},
        {"t": 12.2, "x": 800, "y": 930, "facing": 1, "walk_speed": 0.0, "emotion": "delighted", "arm_reach": 0.0, "arm_wave": 0.9, "jump_y": 0, "hop_stretch": -0.08, "lean": 0.0},
        {"t": 12.6, "x": 800, "y": 930, "facing": 1, "walk_speed": 0.0, "emotion": "delighted", "arm_reach": 0.0, "arm_wave": 1.0, "jump_y": 46, "hop_stretch": 0.12, "lean": 0.0},
        {"t": 13.0, "x": 800, "y": 930, "facing": 1, "walk_speed": 0.0, "emotion": "happy", "arm_reach": 0.0, "arm_wave": 0.85, "jump_y": 0, "hop_stretch": -0.07, "lean": 0.0},
        {"t": 15.0, "x": 800, "y": 930, "facing": 1, "walk_speed": 0.0, "emotion": "happy", "arm_reach": 0.0, "arm_wave": 0.6, "jump_y": 0, "hop_stretch": 0.0, "lean": 0.0},
    ]
    cb["keyframes"] = [
        {"t": 0.0, "x": 1140, "y": 930, "facing": -1, "walk_speed": 0.0, "emotion": "curious", "arm_reach": 0.0, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": 0.0, "lean": 0.0},
        {"t": 3.5, "x": 1140, "y": 930, "facing": -1, "walk_speed": 0.0, "emotion": "surprised", "arm_reach": 0.0, "arm_wave": 0.65, "jump_y": 0, "hop_stretch": 0.04, "lean": -0.04},
        {"t": 6.6, "x": 1135, "y": 930, "facing": -1, "walk_speed": 0.0, "emotion": "excited", "arm_reach": 0.92, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": 0.02, "lean": -0.06},
        {"t": 8.4, "x": 1135, "y": 930, "facing": -1, "walk_speed": 0.0, "emotion": "delighted", "arm_reach": 0.45, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": -0.05, "lean": 0.0},
        {"t": 11.8, "x": 1135, "y": 930, "facing": -1, "walk_speed": 0.0, "emotion": "delighted", "arm_reach": 0.55, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": -0.08, "lean": 0.0},
        {"t": 12.2, "x": 1135, "y": 930, "facing": -1, "walk_speed": 0.0, "emotion": "delighted", "arm_reach": 0.65, "arm_wave": 0.0, "jump_y": 42, "hop_stretch": 0.12, "lean": 0.0},
        {"t": 12.6, "x": 1135, "y": 930, "facing": -1, "walk_speed": 0.0, "emotion": "happy", "arm_reach": 0.50, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": -0.07, "lean": 0.0},
        {"t": 15.0, "x": 1135, "y": 930, "facing": -1, "walk_speed": 0.0, "emotion": "happy", "arm_reach": 0.45, "arm_wave": 0.0, "jump_y": 0, "hop_stretch": 0.0, "lean": 0.0},
    ]

    scene_spec = {
        "fps": 30,
        "duration_s": 15.0,
        "environment": creative["environment"],
        "characters": [ca, cb],
        "prop": {"type": "honey_lantern", "holder_a": "char_a", "holder_b": "char_b", "handoff_start_s": 6.6, "handoff_end_s": 8.0},
        "camera": [
            {"t": 0.0, "x": -180, "y": 55, "zoom": 1.15},
            {"t": 3.5, "x": 10, "y": 145, "zoom": 1.56},
            {"t": 8.2, "x": 30, "y": 152, "zoom": 1.60},
            {"t": 11.8, "x": 10, "y": 95, "zoom": 1.30},
            {"t": 15.0, "x": 0, "y": 30, "zoom": 1.06},
        ],
    }
    spec_p = OUT_BASE / "organic_scene_15s.json"
    spec_p.write_text(json.dumps(scene_spec, indent=2), encoding="utf-8")

    # 4. Render 450 frames @ 1920x1080 30fps via Playwright + FFmpeg
    silent_mp4 = OUT_BASE / "organic_15s_silent.mp4"
    proc = subprocess.run(
        ["node", str(RUNTIME_DIR / "render_organic_vector.mjs"), str(spec_p), str(silent_mp4)],
        cwd=str(RUNTIME_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    render_metrics = json.loads(proc.stdout.strip().splitlines()[-1])
    print("[ORGANIC RENDER]", json.dumps(render_metrics), flush=True)

    # 5. Mux Orpheus 3B dialogue + whimsical ambience
    final_mp4 = OUT_BASE / "ORGANIC_VECTOR_CARTOON_15S.mp4"
    mux_dialogue_and_ambience(silent_mp4, [(wav_a, 3.6), (wav_b, 8.4)], final_mp4, 15.0)

    # 6. Build visual audit sheet, run Temporal QA + Gemma 4 Vision QA, upload to Google Drive
    audit_jpg = _make_grid_sheet(final_mp4, ART_DIR / "organic_vector_15s_audit.jpg", "Organic Vector 2D", [1.0, 3.8, 5.4, 7.3, 9.6, 12.6])
    tqa = run_temporal_qa(final_mp4, expect_audio=True)
    vqa = _gemma_cartoon_qa(audit_jpg)
    unload_gemma()

    from yt_autopilot.clients.gdrive import upload_to_drive
    from yt_autopilot.config import GDRIVE_FOLDERS
    drive_id = upload_to_drive(final_mp4, GDRIVE_FOLDERS["queue"])

    proj_20m_min = round((20 * 60 * 30) / max(0.1, render_metrics["render_fps"]) / 60.0, 1)
    report = {
        "engine": "Organic Vector Animation Engine (Oswald-Inspired 2D)",
        "title": creative["title"],
        "total_wall_s": round(time.time() - t0, 2),
        "gemma_s": gemma_s,
        "orpheus_s": audio_s,
        "dialogue": {"line_a": creative["line_a"], "line_b": creative["line_b"]},
        "render_metrics": render_metrics,
        "projected_20min_render_minutes": proj_20m_min,
        "temporal_qa": tqa,
        "gemma_vqa": vqa,
        "drive_url": f"https://drive.google.com/file/d/{drive_id}/view",
        "audit_sheet": str(audit_jpg),
    }
    (OUT_BASE / "organic_vector_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== ORGANIC VECTOR 15S COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    run_organic_vector_15s()
