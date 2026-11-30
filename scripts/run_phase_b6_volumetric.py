"""Phase B.6 — Autonomous Volumetric 3D Character Animation Benchmark Runner.

Executes end-to-end with zero human intervention and zero hardcoded characters:
  1. Gemma 4 26B authors two original volumetric characters + warm dialogue + 1 unrelated generalisation character
  2. Persists all 3 characters into StudioStore (preserving all 5 Pydantic data contracts)
  3. Validates 4-backend intelligent shot router (`volumetric_3d`, `wan22_i2v`, `pixi_multipose`, `pixi_procedural`)
  4. Synthesizes Orpheus 3B dialogue + Preston Blair A-H+X visemes
  5. Renders 4-angle Look-Dev turnarounds + 15-second volumetric benchmark (360f @ 24fps, Cycles OptiX GPU)
     + 4-second 360° generalisation turntable for the unrelated character
  6. Runs Temporal QA + 9-Gate Volumetric Quality Acceptance Audit + Google Drive uploads
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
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
from lov_anim.shot_router import route_episode_shots
from lov_anim.store import StudioStore
from lov_anim.vision_qa import run_temporal_qa
from lov_anim.volumetric_factory import (
    author_volumetric_character_dna,
    evaluate_volumetric_9_gates,
    run_blender_volumetric,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = ROOT / "output" / "phase_b6"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

# Allow Drive upload helper from yt_autopilot cleanly
YTA_SRC = "/home/viki/.gemini/antigravity/scratch/yt_autopilot/src"
if YTA_SRC not in sys.path:
    sys.path.append(YTA_SRC)


def _make_grid_sheet(mp4_path: Path, out_jpg: Path, prefix: str, timestamps: list[float]) -> Path:
    cols = 3
    rows = (len(timestamps) + cols - 1) // cols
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
    canvas.save(out_jpg, quality=90)
    return out_jpg


def run_phase_b6() -> dict[str, Any]:
    print("\n=== PHASE B.6: Volumetric 3D Character Animation Engine Benchmark ===", flush=True)
    t0 = time.time()
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    audio_dir = OUT_BASE / "audio"
    specs_dir = OUT_BASE / "specs"
    audio_dir.mkdir(exist_ok=True)
    specs_dir.mkdir(exist_ok=True)
    store = StudioStore(OUT_BASE / "volumetric_asset_library.sqlite")

    # 1. Gemma 4 26B autonomously authors 2 scene characters + dialogue + 1 unrelated generalisation character
    t_gemma0 = time.time()
    char_a_dna = author_volumetric_character_dna(
        "A warm, curious young lantern-keeper girl in a deep teal wool cloak over a cream tunic with a coral-red knitted scarf and chestnut wavy bob hair.",
        char_id="b6_char_a",
        species_hint="humanoid_child",
    )
    char_b_dna = author_volumetric_character_dna(
        "A gentle young stargazer boy in a warm burnt-ochre vest over a cream shirt with tousled espresso-brown hair and a forest-green scarf.",
        char_id="b6_char_b",
        species_hint="humanoid_child",
    )
    char_gen_dna = author_volumetric_character_dna(
        "A cheerful, plump little woodland bear-cub pastry chef with caramel fur, round bear ears, a tall puffy white chef hat, emerald-green vest, and golden-amber scarf.",
        char_id="b6_gen_bear_chef",
        species_hint="woodland_bear_cub",
    )
    # Enforce archetype diversity cleanly while keeping Gemma's palette & proportions
    char_gen_dna["ear_style"] = "bear_round"
    char_gen_dna["hat_style"] = "chef_hat"
    char_gen_dna["hair_style"] = "none"

    script = call_gemma_json(
        "You are an Animated Film Dialogue Writer. Write 2 short, warm, vivid lines of spoken dialogue (each 8-12 words) "
        "for a 15-second twilight lantern-handoff scene between two young friends. Output ONLY JSON.",
        f"""Character A ({char_a_dna.get('name', 'Pip')}) walks up carrying a glowing brass star-lantern and hands it to Character B ({char_b_dna.get('name', 'Rowan')}).
Return JSON:
{{"title": "Short poetic title", "line_a": "warm spoken line by A (around 3s)", "line_b": "joyful spoken reply by B (around 3s)"}}""",
        temperature=0.45,
        num_predict=400,
    )

    # Validate 4-backend shot router on the 15-second volumetric benchmark beats
    router_brief = [
        {"duration_s": 4.0, "camera_angle": "intro_push_in", "dialogue": False, "description": "Cinematic volumetric 3D character introduction as Character A walks onto the mossy stone twilight terrace carrying a glowing brass lantern."},
        {"duration_s": 4.0, "camera_angle": "two_shot_handoff", "dialogue": True, "description": "Character A speaks with expressive facial lip-sync and physically hands the glowing 3D lantern to Character B with live shadow transfer."},
        {"duration_s": 3.5, "camera_angle": "reaction_dialogue", "dialogue": True, "description": "Character B reacts with surprised-to-joyful 3D facial expression, speaks back with lip-sync, and lifts the glowing lantern."},
        {"duration_s": 3.5, "camera_angle": "orbit_115_deg", "dialogue": False, "description": "Sweeping 115-degree 3D camera orbit around both volumetric characters demonstrating genuine 3D volume, depth, and soft shadows."},
    ]
    routes = route_episode_shots(script.get("title", "The Lantern Handoff"), router_brief, prefer_volumetric=True)
    unload_gemma()
    gemma_s = round(time.time() - t_gemma0, 2)
    print(f"[B6 GEMMA] Authored 3 volumetric DNAs + script + 4-backend routing in {gemma_s}s", flush=True)
    print("[B6 4-BACKEND ROUTER]", json.dumps(routes, indent=2), flush=True)

    # Persist WorldSpec & all 3 AssetSpecs into StudioStore (5 data contracts preserved!)
    world = WorldSpec(
        world_id="phase_b6_volumetric_world",
        title=str(script.get("title") or "Lantern on the Cliff"),
        genre="stylized_3d_animation",
        art_direction="Stylized Pixar-grade volumetric 3D cinema, Cycles OptiX GPU + AgX tone mapping",
    )
    store.save_world(world)
    for dna in (char_a_dna, char_b_dna, char_gen_dna):
        asset = AssetSpec(
            asset_id=dna["char_id"],
            asset_type="character",
            world_id=world.world_id,
            description=f"Volumetric 3D character {dna.get('name', dna['char_id'])} ({dna.get('species')})",
            parts=[PartGeometry(part_id="volumetric_root", z_order=0)],
            identity_bible={"volumetric_dna": dna},
        )
        store.save_asset(asset)

    # 2. Synthesize real Orpheus 3B dialogue + Preston Blair visemes
    t_aud0 = time.time()
    wav_a, _ = synthesize_orpheus_dialogue(script["line_a"], "orpheus:jess", audio_dir / "line_a.wav")
    wav_b, _ = synthesize_orpheus_dialogue(script["line_b"], "orpheus:leo", audio_dir / "line_b.wav")
    vis_a_raw = extract_visemes_from_wav(wav_a, offset_s=3.4)
    vis_b_raw = extract_visemes_from_wav(wav_b, offset_s=7.8)
    vis_a = [{"start_s": v.start_s, "end_s": v.end_s, "viseme": v.viseme} for v in vis_a_raw]
    vis_b = [{"start_s": v.start_s, "end_s": v.end_s, "viseme": v.viseme} for v in vis_b_raw]
    audio_s = round(time.time() - t_aud0, 2)
    print(f"[B6 AUDIO] Orpheus 3B dialogue + visemes ({len(vis_a)} + {len(vis_b)} cues) in {audio_s}s", flush=True)

    # 3. Render 4-angle Look-Dev Turnarounds for ALL 3 characters
    turn_metrics = []
    turn_paths = []
    for dna in (char_a_dna, char_b_dna, char_gen_dna):
        out_png = ART_DIR / f"phase_b6_turnaround_{dna['char_id']}.png"
        m = run_blender_volumetric("turnaround", {"character": dna}, specs_dir / f"turn_{dna['char_id']}.json", out_png)
        turn_metrics.append(m)
        turn_paths.append(out_png)
        print(f"[B6 TURNAROUND] {dna['char_id']}: {m['wall_s']}s | peak_vram={m['peak_vram_mb']} MB", flush=True)

    # 4. Render Deliverable 1: 15-Second Volumetric 3D Benchmark (360 frames @ 24fps, Cycles OptiX GPU!)
    silent_mp4 = OUT_BASE / "volumetric_15s_silent.mp4"
    scene_spec = {
        "width": 1280,
        "height": 720,
        "fps": 24,
        "duration_s": 15.0,
        "samples": 24,
        "characters": [char_a_dna, char_b_dna],
        "visemes_a": vis_a,
        "visemes_b": vis_b,
    }
    scene_m = run_blender_volumetric("scene", scene_spec, specs_dir / "scene_15s.json", silent_mp4)
    print(f"[B6 SCENE 15S] {json.dumps(scene_m)}", flush=True)

    final_15s_mp4 = OUT_BASE / "PHASE_B6_VOLUMETRIC_15S.mp4"
    mux_dialogue_and_ambience(silent_mp4, [(wav_a, 3.4), (wav_b, 7.8)], final_15s_mp4, 15.0)

    # 5. Render Deliverable 2: Unrelated Second-Character Generalisation 360° Turntable (96f @ 24fps = 4.0s)
    gen_mp4 = OUT_BASE / "PHASE_B6_GENERALISATION_TURNTABLE.mp4"
    gen_m = run_blender_volumetric(
        "turntable",
        {"character": char_gen_dna, "width": 1280, "height": 720, "fps": 24, "frames": 96},
        specs_dir / "turntable_gen.json",
        gen_mp4,
    )
    print(f"[B6 GENERALISATION TURNTABLE] {json.dumps(gen_m)}", flush=True)

    # 6. Build Visual Audit Sheet + Run Temporal QA + Run 9-Gate Volumetric Quality Audit
    audit_jpg = _make_grid_sheet(
        final_15s_mp4,
        ART_DIR / "phase_b6_volumetric_15s_audit.jpg",
        "Phase B.6 Volumetric 3D",
        [1.2, 3.8, 6.4, 8.8, 12.2, 14.4],
    )
    tqa_15s = run_temporal_qa(final_15s_mp4, expect_audio=True)
    tqa_gen = run_temporal_qa(gen_mp4, expect_audio=False)
    qa_9gates = evaluate_volumetric_9_gates(audit_jpg, turn_paths, has_dialogue_lipsync=True)
    unload_gemma()
    print("[B6 9-GATE QA]", json.dumps(qa_9gates, indent=2), flush=True)

    # 7. Upload BOTH rendered MP4s to Google Drive
    from yt_autopilot.clients.gdrive import upload_to_drive
    from yt_autopilot.config import GDRIVE_FOLDERS

    folder = GDRIVE_FOLDERS["queue"]
    id_15s = upload_to_drive(final_15s_mp4, folder)
    id_gen = upload_to_drive(gen_mp4, folder)

    report = {
        "phase": "B.6",
        "title": world.title,
        "total_wall_s": round(time.time() - t0, 2),
        "gemma_inference_s": gemma_s,
        "orpheus_audio_s": audio_s,
        "dialogue": script,
        "characters": [char_a_dna, char_b_dna],
        "generalisation_character": char_gen_dna,
        "router_4_backends": routes,
        "turnaround_metrics": turn_metrics,
        "scene_15s_metrics": scene_m,
        "generalisation_turntable_metrics": gen_m,
        "temporal_qa_15s": tqa_15s,
        "temporal_qa_gen": tqa_gen,
        "qa_9_gates": qa_9gates,
        "drive_15s_url": f"https://drive.google.com/file/d/{id_15s}/view",
        "drive_gen_url": f"https://drive.google.com/file/d/{id_gen}/view",
        "audit_sheet": str(audit_jpg),
        "turnaround_sheets": [str(p) for p in turn_paths],
    }
    (OUT_BASE / "phase_b6_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== PHASE B.6 COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    run_phase_b6()
