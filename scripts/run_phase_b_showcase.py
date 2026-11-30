"""Phase B — Visual Fidelity Upgrade: 15-Second Two-Character Painted Animated Film Benchmark.

100% autonomous, zero hardcoded characters, zero Wan dependency:
1. Gemma 4 26B art-directs world, 2 contrasting characters, prop, 3-layer environment, & dialogue
2. Z-Image-Turbo + BiRefNet generate painted multi-layer environment, 2 A-pose characters, & prop
3. painted_assets.py runs semantic limb segmentation + OpenCV Telea hidden-surface reconstruction -> RigSpec
4. Orpheus 3B synthesizes 2 distinct voices (jess + leo) -> Preston Blair A-H+X viseme cues
5. PixiJS v8 renders 3 shots (15s @ 1080p 30fps) with surface-aware cast/contact shadows & parallax
6. FFmpeg muxes real dialogue + ambient bed -> PHASE_B_15S_ANIMATED_FILM.mp4
7. Gemma 4 Vision QA critiques the contact sheet against professional 2D animated film standards
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw

from lov_anim.audio_lipsync import (
    extract_visemes_from_wav,
    mux_dialogue_and_ambience,
    synthesize_orpheus_dialogue,
)
from lov_anim.director import call_gemma_json, unload_gemma
from lov_anim.painted_assets import run_painted_factory, segment_and_rig_painted_character
from lov_anim.renderer import assemble_episode, render_shot
from lov_anim.schemas import (
    ActorPlacement,
    CameraKeyframe,
    DialogueCue,
    EnvironmentLayer,
    PointLightDef,
    ShaderFXCue,
    ShotSpec,
    WorldSpec,
)
from lov_anim.store import StudioStore
from lov_anim.vision_qa import review_contact_sheet_with_gemma_vision

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "phase_b"


def _design_phase_b_production_with_gemma(theme: str) -> dict:
    system = (
        "You are an Art Director for a feature-quality 2D storybook animated film (like Song of the Sea, "
        "Klaus, or Mavka). Design a cohesive world, 2 visually contrasting expressive characters, 1 glowing "
        "interactive prop, 3 separate painted environment layers, and 2 short warm dialogue lines. "
        "CRITICAL: Every image prompt MUST specify strictly wordless artwork with zero text or labels. "
        "Character prompts MUST specify: full-body front-facing A-pose, arms slightly away from body, "
        "legs slightly apart, standing on a plain uniform solid light cream studio background, zero scenery, "
        "hand-painted 2D animated film character sheet style. Output ONLY valid JSON."
    )
    prompt = f"""THEME: {theme}

Return JSON with this exact shape:
{{
  "world": {{
    "world_id": "world_phase_b",
    "title": "<short film title>",
    "genre": "storybook_animation",
    "art_direction": "<cohesive 2D painted animated film style>",
    "palette": {{
      "primary": "#162C50",
      "secondary": "#28625E",
      "accent": "#FFD58B",
      "highlight": "#FFF5BC",
      "shadow_tint": "#101E36",
      "outline_dark": "#1C1F2B"
    }},
    "light_moods": [
      {{"name": "golden_dusk", "key_angle_deg": 32, "key_color": "#FFD58B", "key_intensity": 0.95, "ambient_color": "#28625E", "ambient_intensity": 0.35, "rim_color": "#FFF5BC", "rim_intensity": 0.55, "bloom_strength": 0.25, "shadow_opacity": 0.42}},
      {{"name": "twilight_glow", "key_angle_deg": -28, "key_color": "#FFAA67", "key_intensity": 1.1, "ambient_color": "#162C50", "ambient_intensity": 0.3, "rim_color": "#FFF5BC", "rim_intensity": 0.65, "bloom_strength": 0.35, "shadow_opacity": 0.48}}
    ]
  }},
  "style_prefix": "<shared 2D painted feature animation style string applied to ALL images for visual unity>",
  "bg_sky_prompt": "<wide 16:9 lush painted storybook background landscape with glowing golden sky and distant village/forest, soft atmospheric depth, NO characters, strictly wordless>",
  "mid_env_prompt": "<painted midground stylized trees, mossy stone arch, and warm glowing flowers isolated cleanly on a plain uniform solid white background, strictly wordless>",
  "fg_frame_prompt": "<painted dark-tinted foreground overhanging branches and leaves framing ONLY the left and right edges, center completely empty plain white, strictly wordless>",
  "char_a": {{
    "id": "char_a",
    "name": "<name>",
    "voice": "orpheus:jess",
    "prompt": "<full-body front-facing A-pose character design, arms slightly out from sides, legs slightly apart, wearing distinctive cloak/outfit, expressive eyes, standing isolated on a plain uniform solid light cream background, zero scenery, zero text>",
    "line": "<warm 8-11 word spoken dialogue line for Shot 2>"
  }},
  "char_b": {{
    "id": "char_b",
    "name": "<name>",
    "voice": "orpheus:leo",
    "prompt": "<full-body front-facing A-pose contrasting companion character design, arms slightly out from sides, legs slightly apart, distinct silhouette and outfit color, expressive face, standing isolated on a plain uniform solid light cream background, zero scenery, zero text>",
    "line": "<warm 8-11 word spoken response line for Shot 3>"
  }},
  "prop": {{
    "id": "prop_main",
    "prompt": "<hand-painted glowing magical lantern or relic prop isolated cleanly on a plain uniform solid white background, strictly wordless>"
  }}
}}"""
    return call_gemma_json(system, prompt, temperature=0.45, num_predict=2400)


def main() -> None:
    t_total = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assets_dir = OUT_DIR / "assets"
    parts_dir = OUT_DIR / "parts"
    audio_dir = OUT_DIR / "audio"
    store = StudioStore(OUT_DIR / "studio_phase_b.db")

    # 1. Gemma 4 26B Art Direction
    plan_file = OUT_DIR / "production_plan.json"
    if plan_file.is_file():
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
    else:
        print("[PHASE_B] 1/6 Gemma 4 26B art-directing 2-character painted world...", flush=True)
        plan = _design_phase_b_production_with_gemma(
            "Two whimsical young forest travelers meeting at golden twilight in an enchanted botanical clearing to share a glowing starlight lantern"
        )
        plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    unload_gemma()

    world = WorldSpec.model_validate(plan["world"])
    store.save_world(world)
    style = str(plan.get("style_prefix") or "Hand-painted 2D animated feature film illustration, warm storybook gouache and crisp dark-tinted ink contours,")
    wordless = "strictly wordless artwork, zero text, zero letters, zero labels, zero watermark."

    # 2. Z-Image-Turbo + BiRefNet Painted Asset Factory
    print("[PHASE_B] 2/6 Generating multi-layer painted environment, 2 A-pose characters & prop...", flush=True)
    bg_png = assets_dir / "env_bg.png"
    mid_png = assets_dir / "env_mid_raw.png"
    mid_cut = assets_dir / "env_mid_cutout.png"
    fg_png = assets_dir / "env_fg_raw.png"
    fg_cut = assets_dir / "env_fg_cutout.png"
    ca_png = assets_dir / "char_a_raw.png"
    ca_cut = assets_dir / "char_a_cutout.png"
    cb_png = assets_dir / "char_b_raw.png"
    cb_cut = assets_dir / "char_b_cutout.png"
    pr_png = assets_dir / "prop_raw.png"
    pr_cut = assets_dir / "prop_cutout.png"

    jobs = [
        {"out_path": str(bg_png), "prompt": f"{style} {plan['bg_sky_prompt']} {wordless}", "width": 1280, "height": 720, "seed": 101},
        {"out_path": str(mid_png), "cutout_path": str(mid_cut), "prompt": f"{style} {plan['mid_env_prompt']} {wordless}", "width": 1280, "height": 720, "seed": 202},
        {"out_path": str(fg_png), "cutout_path": str(fg_cut), "prompt": f"{style} {plan['fg_frame_prompt']} {wordless}", "width": 1280, "height": 720, "seed": 303},
        {"out_path": str(ca_png), "cutout_path": str(ca_cut), "prompt": f"{style} {plan['char_a']['prompt']} {wordless}", "width": 768, "height": 1024, "seed": 404},
        {"out_path": str(cb_png), "cutout_path": str(cb_cut), "prompt": f"{style} {plan['char_b']['prompt']} {wordless}", "width": 768, "height": 1024, "seed": 505},
        {"out_path": str(pr_png), "cutout_path": str(pr_cut), "prompt": f"{style} {plan['prop']['prompt']} {wordless}", "width": 512, "height": 512, "seed": 606},
    ]
    run_painted_factory(jobs, OUT_DIR / "factory")

    # 3. Semantic Body-Part Segmentation + OpenCV Hidden-Surface Reconstruction -> RigSpec
    print("[PHASE_B] 3/6 Segmenting painted characters & compiling articulated RigSpecs...", flush=True)
    asset_a, rig_a = segment_and_rig_painted_character(
        ca_cut, "char_a", world.world_id, plan["char_a"]["prompt"], parts_dir / "char_a"
    )
    asset_b, rig_b = segment_and_rig_painted_character(
        cb_cut, "char_b", world.world_id, plan["char_b"]["prompt"], parts_dir / "char_b"
    )
    store.save_asset(asset_a)
    store.save_rig(rig_a)
    store.save_asset(asset_b)
    store.save_rig(rig_b)

    # 4. Real Orpheus 3B Dialogue Synthesis + Preston Blair Viseme Extraction
    print("[PHASE_B] 4/6 Synthesizing real Orpheus 3B voices (jess + leo) & extracting visemes...", flush=True)
    wav_a, dur_a = synthesize_orpheus_dialogue(plan["char_a"]["line"], plan["char_a"]["voice"], audio_dir / "line_a.wav")
    wav_b, dur_b = synthesize_orpheus_dialogue(plan["char_b"]["line"], plan["char_b"]["voice"], audio_dir / "line_b.wav")
    vis_a = extract_visemes_from_wav(wav_a, offset_s=0.45)
    vis_b = extract_visemes_from_wav(wav_b, offset_s=0.45)
    print(f"  -> Line A ({dur_a:.2f}s, {len(vis_a)} visemes): {plan['char_a']['line']!r}", flush=True)
    print(f"  -> Line B ({dur_b:.2f}s, {len(vis_b)} visemes): {plan['char_b']['line']!r}", flush=True)

    # Multi-layer painted parallax environment shared across all 3 shots
    env_layers = [
        EnvironmentLayer(layer_id="bg_vista", image_path=str(bg_png.resolve()), parallax=0.18, z_order=0, scale=1.06),
        EnvironmentLayer(layer_id="mid_env", image_path=str(mid_cut.resolve()), parallax=0.58, z_order=2, y_offset=20, scale=1.02, alpha=0.95),
        EnvironmentLayer(layer_id="fg_frame", image_path=str(fg_cut.resolve()), parallax=1.35, z_order=9, y_offset=15, scale=1.08, blur=2.5, alpha=0.88),
    ]

    # 5. Render 3-Shot 15-Second Sequence via PixiJS v8 (1080p @ 30fps)
    print("[PHASE_B] 5/6 Rendering 3-shot 15s animated sequence via PixiJS v8...", flush=True)
    rigs = {rig_a.rig_id: rig_a, rig_b.rig_id: rig_b}
    shots = [
        # Shot 1 (5s): Establishing reveal -> Character A enters toward glowing prop
        ShotSpec(
            episode_id="phase_b_film",
            shot_id="01_arrival",
            world_id=world.world_id,
            environment_id="env_clearing",
            environment_layers=env_layers,
            duration_s=5.0,
            light_mood="golden_dusk",
            cast_shadow_angle_end_deg=14.0,
            point_lights=[
                PointLightDef(light_id="prop_glow", x=1060, y=790, color=world.palette.accent, radius=340, intensity=0.85, flicker=0.18),
            ],
            props=[{"prop_id": "lantern", "image_path": str(pr_cut.resolve()), "x": 1060, "y": 845, "height": 130}],
            actors=[
                ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=480, start_y=705, end_x=880, end_y=705, scale=1.08, facing=1, motion_id="walk"),
                ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1360, start_y=705, scale=1.08, facing=-1, motion_id="idle"),
            ],
            camera_track=[
                CameraKeyframe(t=0.0, x=-130, y=-15, zoom=1.08),
                CameraKeyframe(t=5.0, x=40, y=0, zoom=1.02),
            ],
            fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=34, speed=0.85)],
        ),
        # Shot 2 (5s): Dialogue + Object Interaction (Character A speaks & lifts glowing prop toward B)
        ShotSpec(
            episode_id="phase_b_film",
            shot_id="02_handoff_dialogue",
            world_id=world.world_id,
            environment_id="env_clearing",
            environment_layers=env_layers,
            duration_s=5.0,
            light_mood="golden_dusk",
            cast_shadow_angle_end_deg=-10.0,
            point_lights=[
                PointLightDef(light_id="lantern_carry", x=940, y=720, color=world.palette.accent, radius=380, intensity=1.0, flicker=0.22, attach_to_actor="a"),
            ],
            props=[{"prop_id": "lantern", "image_path": str(pr_cut.resolve()), "x": 1020, "y": 845, "height": 135}],
            actors=[
                ActorPlacement(
                    actor_id="a",
                    rig_id=rig_a.rig_id,
                    start_x=840,
                    start_y=705,
                    scale=1.15,
                    facing=1,
                    motion_id="interact",
                    interact_prop_id="lantern",
                    interact_at_t=1.2,
                ),
                ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1220, start_y=705, scale=1.15, facing=-1, motion_id="idle"),
            ],
            dialogue=[DialogueCue(actor_id="a", text=plan["char_a"]["line"], voice=plan["char_a"]["voice"], start_s=0.45, audio_path=str(wav_a), visemes=vis_a)],
            camera_track=[
                CameraKeyframe(t=0.0, x=20, y=-20, zoom=1.16),
                CameraKeyframe(t=5.0, x=55, y=-25, zoom=1.22),
            ],
            fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=42, speed=0.95)],
        ),
        # Shot 3 (5s): Character B responds in warm twilight glow + cinematic pull-out
        ShotSpec(
            episode_id="phase_b_film",
            shot_id="03_response_finale",
            world_id=world.world_id,
            environment_id="env_clearing",
            environment_layers=env_layers,
            duration_s=5.0,
            light_mood="twilight_glow",
            cast_shadow_angle_end_deg=-48.0,
            point_lights=[
                PointLightDef(light_id="shared_glow", x=1030, y=710, color=world.palette.highlight, radius=460, intensity=1.15, flicker=0.25),
            ],
            props=[{"prop_id": "lantern", "image_path": str(pr_cut.resolve()), "x": 1030, "y": 755, "height": 135}],
            actors=[
                ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=840, start_y=705, scale=1.12, facing=1, motion_id="idle"),
                ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1200, start_y=705, scale=1.12, facing=-1, motion_id="idle"),
            ],
            dialogue=[DialogueCue(actor_id="b", text=plan["char_b"]["line"], voice=plan["char_b"]["voice"], start_s=0.45, audio_path=str(wav_b), visemes=vis_b)],
            camera_track=[
                CameraKeyframe(t=0.0, x=60, y=-25, zoom=1.24),
                CameraKeyframe(t=5.0, x=0, y=0, zoom=1.0),
            ],
            fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=58, speed=1.15)],
        ),
    ]

    shot_mp4s = []
    metrics = []
    for sh in shots:
        mp4 = OUT_DIR / f"shot_{sh.shot_id}.mp4"
        m = render_shot(world, rigs, sh, mp4, store=store)
        shot_mp4s.append(mp4)
        metrics.append({"shot_id": sh.shot_id, **m})
        print(f"  -> {sh.shot_id}: {m['effective_fps']} fps ({m['wall_s']}s)", flush=True)

    silent_mp4 = assemble_episode(shot_mp4s, OUT_DIR / "phase_b_silent.mp4")
    final_mp4 = mux_dialogue_and_ambience(
        silent_mp4,
        dialogue_tracks=[(wav_a, 5.45), (wav_b, 10.45)],
        out_mp4=OUT_DIR / "PHASE_B_15S_ANIMATED_FILM.mp4",
        total_dur_s=15.0,
    )

    # 6. Extract 6-frame contact sheet & run Gemma 4 Vision QA
    print("[PHASE_B] 6/6 Extracting 6-frame audit sheet & running Gemma 4 Vision QA...", flush=True)
    art = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")
    sheet_path = art / "phase_b_visual_audit.jpg"
    cols, rows = 3, 2
    tw, th, pad, hh = 560, 315, 8, 24
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hh) + (rows + 1) * pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    tmp_f = OUT_DIR / "_qa_frames"
    tmp_f.mkdir(exist_ok=True)
    sample_ts = [
        (1.2, "Shot 1: Arrival (1.2s)"),
        (3.8, "Shot 1: Approach (3.8s)"),
        (6.4, "Shot 2: Dialogue A + Pickup (6.4s)"),
        (8.6, "Shot 2: Handoff (8.6s)"),
        (11.4, "Shot 3: Dialogue B Twilight (11.4s)"),
        (14.0, "Shot 3: Finale Pull-Out (14.0s)"),
    ]
    for i, (ts, lbl) in enumerate(sample_ts):
        fp = tmp_f / f"q_{i}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(final_mp4), "-frames:v", "1", "-q:v", "3", str(fp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + hh + pad)
        draw.rectangle([x, y, x + tw, y + hh], fill=(32, 36, 44))
        draw.text((x + 8, y + 5), lbl, fill=(240, 240, 240))
        im = Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + hh))
    canvas.save(sheet_path, quality=90)

    qa_result = review_contact_sheet_with_gemma_vision(sheet_path)
    unload_gemma()

    summary = {
        "wall_total_s": round(time.time() - t_total, 2),
        "final_mp4": str(final_mp4),
        "dialogue": {"char_a": plan["char_a"]["line"], "char_b": plan["char_b"]["line"]},
        "shot_metrics": metrics,
        "gemma_vision_qa": qa_result,
    }
    (OUT_DIR / "phase_b_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== PHASE B COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
