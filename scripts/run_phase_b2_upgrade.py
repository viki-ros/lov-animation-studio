"""Phase B.2 — Spatial Awareness, Multi-View 3/4 Rigs, Hand-Socket Prop Handoff,
Cinematic Shot Grammar (Wide/Medium/Close-Up/Reverse), Temporal QA, and 2-World Generalization Proof.

Renders TWO completely different sequences with the exact same engine (zero hardcoding):
  1. Sequence 1 (15s, 4 shots): Forest Lantern Encounter (direct comparison vs Phase B.1)
  2. Sequence 2 (12s, 3 shots): Ancient Coastal Observatory (brand-new world & characters)
"""

from __future__ import annotations

import json
import subprocess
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
from lov_anim.painted_assets import (
    decontaminate_cutout_file,
    run_painted_factory,
    segment_and_rig_painted_character,
)
from lov_anim.renderer import assemble_episode, render_shot
from lov_anim.schemas import (
    ActorPlacement,
    CameraKeyframe,
    DialogueCue,
    EnvironmentLayer,
    GroundPlaneDef,
    PointLightDef,
    ShaderFXCue,
    ShotSpec,
    WorldSpec,
)
from lov_anim.store import StudioStore
from lov_anim.vision_qa import review_contact_sheet_with_gemma_vision, run_temporal_qa

ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / "output" / "phase_b2"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")


def _design_world_plan(world_id: str, theme: str, voice_a: str, voice_b: str) -> dict[str, Any]:
    system = (
        "You are a Supervising Art Director for a feature-quality 2D storybook animated film (Klaus / Song of the Sea). "
        "Design a cohesive world, 2 contrasting expressive characters in 3/4-VIEW standing pose (turned ~35 degrees to the right "
        "so they naturally face their conversation partner when placed opposite each other!), 1 glowing prop, "
        "3 painted environment layers (with a clear walkable ground path across the lower 18% of the frame), and 2 warm lines. "
        "CRITICAL: Every image prompt MUST specify strictly wordless artwork with zero text, letters, or labels. "
        "Character prompts MUST specify: full-body three-quarter view facing right, feet planted flat on ground, "
        "arms slightly away from body, standing isolated on a plain uniform solid light neutral background, zero scenery. "
        "Output ONLY valid JSON."
    )
    prompt = f"""WORLD_ID: {world_id}
THEME: {theme}

Return JSON:
{{
  "world": {{
    "world_id": "{world_id}",
    "title": "<short title>",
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
      {{"name": "golden_dusk", "key_angle_deg": 32, "key_color": "#FFD58B", "key_intensity": 0.9, "ambient_color": "#28625E", "ambient_intensity": 0.35, "rim_color": "#FFF5BC", "rim_intensity": 0.5, "bloom_strength": 0.2, "shadow_opacity": 0.45}},
      {{"name": "twilight_glow", "key_angle_deg": -28, "key_color": "#FFAA67", "key_intensity": 1.0, "ambient_color": "#162C50", "ambient_intensity": 0.3, "rim_color": "#FFF5BC", "rim_intensity": 0.6, "bloom_strength": 0.25, "shadow_opacity": 0.5}}
    ]
  }},
  "style_prefix": "<shared 2D painted feature animation style string for ALL images>",
  "bg_sky_prompt": "<wide 16:9 hand-painted storybook scenic background with clear dirt/stone walkable path across the bottom 20% of the frame, rich atmospheric perspective, NO characters, strictly wordless>",
  "mid_env_prompt": "<hand-painted midground architecture/trees/rocks isolated on plain solid white background, strictly wordless>",
  "fg_frame_prompt": "<hand-painted dark-tinted foreground framing foliage/arches ONLY on far left and far right borders, center 75% completely empty plain white, strictly wordless>",
  "char_a": {{
    "id": "char_a",
    "voice": "{voice_a}",
    "prompt": "<full-body three-quarter view facing right, expressive face, arms slightly apart, feet planted, hand-painted 2D animated film character sheet isolated on plain solid neutral light background, zero scenery, zero text>",
    "line": "<warm expressive 8-11 word dialogue line>"
  }},
  "char_b": {{
    "id": "char_b",
    "voice": "{voice_b}",
    "prompt": "<full-body three-quarter view facing right, contrasting companion silhouette and outfit color, arms slightly apart, feet planted, hand-painted 2D animated film character sheet isolated on plain solid neutral light background, zero scenery, zero text>",
    "line": "<warm expressive 8-11 word response line>"
  }},
  "prop": {{
    "id": "prop_main",
    "prompt": "<hand-painted glowing relic/lantern/astrolabe prop isolated on plain solid white background, strictly wordless>"
  }}
}}"""
    return call_gemma_json(system, prompt, temperature=0.45, num_predict=2400)


def _produce_sequence(
    seq_name: str,
    world_id: str,
    theme: str,
    voice_a: str,
    voice_b: str,
    four_shots: bool,
    seed_base: int,
) -> dict[str, Any]:
    t0 = time.time()
    seq_dir = OUT_BASE / seq_name
    assets_dir = seq_dir / "assets"
    parts_dir = seq_dir / "parts"
    audio_dir = seq_dir / "audio"
    seq_dir.mkdir(parents=True, exist_ok=True)
    store = StudioStore(seq_dir / "studio.db")

    plan_file = seq_dir / "plan.json"
    if plan_file.is_file():
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
    else:
        print(f"[{seq_name}] 1/6 Gemma 4 art-directing 3/4-view world & characters...", flush=True)
        plan = _design_world_plan(world_id, theme, voice_a, voice_b)
        plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    unload_gemma()

    world = WorldSpec.model_validate(plan["world"])
    store.save_world(world)
    style = str(plan.get("style_prefix") or "Hand-painted 2D feature animation, warm gouache brushwork, dark-tinted ink contours,")
    wordless = "strictly wordless artwork, zero text, zero letters, zero captions."

    bg_png = assets_dir / "env_bg.png"
    mid_png, mid_cut = assets_dir / "env_mid_raw.png", assets_dir / "env_mid_cutout.png"
    fg_png, fg_cut = assets_dir / "env_fg_raw.png", assets_dir / "env_fg_cutout.png"
    ca_png, ca_cut = assets_dir / "char_a_raw.png", assets_dir / "char_a_cutout.png"
    cb_png, cb_cut = assets_dir / "char_b_raw.png", assets_dir / "char_b_cutout.png"
    pr_png, pr_cut = assets_dir / "prop_raw.png", assets_dir / "prop_cutout.png"

    jobs = [
        {"out_path": str(bg_png), "prompt": f"{style} {plan['bg_sky_prompt']} {wordless}", "width": 1280, "height": 720, "seed": seed_base + 1},
        {"out_path": str(mid_png), "cutout_path": str(mid_cut), "prompt": f"{style} {plan['mid_env_prompt']} {wordless}", "width": 1280, "height": 720, "seed": seed_base + 2},
        {"out_path": str(fg_png), "cutout_path": str(fg_cut), "prompt": f"{style} {plan['fg_frame_prompt']} {wordless}", "width": 1280, "height": 720, "seed": seed_base + 3},
        {"out_path": str(ca_png), "cutout_path": str(ca_cut), "prompt": f"{style} {plan['char_a']['prompt']} {wordless}", "width": 768, "height": 1024, "seed": seed_base + 4},
        {"out_path": str(cb_png), "cutout_path": str(cb_cut), "prompt": f"{style} {plan['char_b']['prompt']} {wordless}", "width": 768, "height": 1024, "seed": seed_base + 5},
        {"out_path": str(pr_png), "cutout_path": str(pr_cut), "prompt": f"{style} {plan['prop']['prompt']} {wordless}", "width": 512, "height": 512, "seed": seed_base + 6},
    ]
    print(f"[{seq_name}] 2/6 Generating painted layers, 3/4 characters & prop...", flush=True)
    run_painted_factory(jobs, seq_dir / "factory")

    # Alpha-edge decontamination on prop & environment cutouts (zero white halos!)
    for p_cut in (mid_cut, fg_cut, pr_cut):
        decontaminate_cutout_file(p_cut, erode_px=2)

    print(f"[{seq_name}] 3/6 Segmenting & compiling halo-free 3/4 character RigSpecs...", flush=True)
    asset_a, rig_a = segment_and_rig_painted_character(ca_cut, "char_a", world.world_id, plan["char_a"]["prompt"], parts_dir / "char_a")
    asset_b, rig_b = segment_and_rig_painted_character(cb_cut, "char_b", world.world_id, plan["char_b"]["prompt"], parts_dir / "char_b")
    store.save_asset(asset_a)
    store.save_rig(rig_a)
    store.save_asset(asset_b)
    store.save_rig(rig_b)

    print(f"[{seq_name}] 4/6 Synthesizing Orpheus 3B dialogue ({voice_a} + {voice_b})...", flush=True)
    wav_a, dur_a = synthesize_orpheus_dialogue(plan["char_a"]["line"], voice_a, audio_dir / "line_a.wav")
    wav_b, dur_b = synthesize_orpheus_dialogue(plan["char_b"]["line"], voice_b, audio_dir / "line_b.wav")
    vis_a = extract_visemes_from_wav(wav_a, offset_s=0.35)
    vis_b = extract_visemes_from_wav(wav_b, offset_s=0.35)

    env_layers = [
        EnvironmentLayer(layer_id="bg_vista", image_path=str(bg_png.resolve()), parallax=0.18, z_order=0, scale=1.06),
        EnvironmentLayer(layer_id="mid_env", image_path=str(mid_cut.resolve()), parallax=0.55, z_order=2, y_offset=25, scale=1.02, alpha=0.92),
        EnvironmentLayer(layer_id="fg_frame", image_path=str(fg_cut.resolve()), parallax=1.35, z_order=9, y_offset=10, scale=1.08, blur=3.0, alpha=0.85),
    ]
    gp = GroundPlaneDef(y_far=860.0, y_near=1015.0, scale_far=0.78, scale_near=1.18)
    rigs = {rig_a.rig_id: rig_a, rig_b.rig_id: rig_b}

    if four_shots:
        # 15-second 4-shot cinematic grammar: Wide -> Medium Handoff -> Close-Up A -> Reverse Close-Up B
        shots = [
            ShotSpec(
                episode_id=seq_name,
                shot_id="01_wide_arrival",
                world_id=world.world_id,
                environment_id="env_main",
                environment_layers=env_layers,
                shot_type="wide",
                ground_plane=gp,
                duration_s=3.5,
                light_mood="golden_dusk",
                cast_shadow_angle_end_deg=18.0,
                point_lights=[PointLightDef(light_id="p_hand", x=600, y=800, color=world.palette.accent, radius=240, intensity=0.8, flicker=0.15, attach_to_actor="a")],
                props=[{"prop_id": "relic", "image_path": str(pr_cut.resolve()), "height": 115, "owner_actor_id": "a"}],
                actors=[
                    ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=420, start_y=0, end_x=780, z_depth=0.78, facing=1, motion_id="walk"),
                    ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1340, start_y=0, z_depth=0.78, facing=-1, motion_id="idle"),
                ],
                camera_track=[CameraKeyframe(t=0.0, x=-110, y=0, zoom=1.02), CameraKeyframe(t=3.5, x=20, y=0, zoom=1.06)],
                fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=28, speed=0.8)],
            ),
            ShotSpec(
                episode_id=seq_name,
                shot_id="02_medium_handoff",
                world_id=world.world_id,
                environment_id="env_main",
                environment_layers=env_layers,
                shot_type="medium",
                ground_plane=gp,
                duration_s=4.0,
                light_mood="golden_dusk",
                cast_shadow_angle_end_deg=-8.0,
                point_lights=[PointLightDef(light_id="p_hand", x=960, y=800, color=world.palette.accent, radius=260, intensity=0.85, flicker=0.18, attach_to_actor="a")],
                props=[{"prop_id": "relic", "image_path": str(pr_cut.resolve()), "height": 120, "owner_actor_id": "a", "transfer_to_actor_id": "b", "transfer_at_t": 1.6}],
                actors=[
                    ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=790, start_y=0, z_depth=0.82, facing=1, motion_id="interact", interact_at_t=1.2),
                    ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1150, start_y=0, z_depth=0.82, facing=-1, motion_id="interact", interact_at_t=1.7),
                ],
                camera_track=[CameraKeyframe(t=0.0, x=0, y=-15, zoom=1.18), CameraKeyframe(t=4.0, x=35, y=-20, zoom=1.24)],
                fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=34, speed=0.9)],
            ),
            ShotSpec(
                episode_id=seq_name,
                shot_id="03_closeup_dialogue_a",
                world_id=world.world_id,
                environment_id="env_main",
                environment_layers=env_layers,
                shot_type="closeup",
                ground_plane=gp,
                duration_s=4.0,
                light_mood="golden_dusk",
                cast_shadow_angle_end_deg=-18.0,
                point_lights=[PointLightDef(light_id="p_hand", x=960, y=780, color=world.palette.accent, radius=260, intensity=0.8, flicker=0.15, attach_to_actor="b")],
                props=[{"prop_id": "relic", "image_path": str(pr_cut.resolve()), "height": 120, "owner_actor_id": "b"}],
                actors=[
                    ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=780, start_y=0, z_depth=0.88, facing=1, motion_id="idle", expression="happy"),
                    ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1180, start_y=0, z_depth=0.84, facing=-1, motion_id="idle"),
                ],
                dialogue=[DialogueCue(actor_id="a", text=plan["char_a"]["line"], voice=voice_a, start_s=0.35, audio_path=str(wav_a), visemes=vis_a)],
                camera_track=[CameraKeyframe(t=0.0, x=-110, y=-95, zoom=1.52), CameraKeyframe(t=4.0, x=-90, y=-105, zoom=1.58)],
                fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=26, speed=0.85)],
            ),
            ShotSpec(
                episode_id=seq_name,
                shot_id="04_reverse_closeup_b",
                world_id=world.world_id,
                environment_id="env_main",
                environment_layers=env_layers,
                shot_type="over_shoulder_reverse",
                ground_plane=gp,
                duration_s=3.5,
                light_mood="twilight_glow",
                cast_shadow_angle_end_deg=-42.0,
                point_lights=[PointLightDef(light_id="p_hand", x=1060, y=780, color=world.palette.highlight, radius=280, intensity=0.9, flicker=0.18, attach_to_actor="b")],
                props=[{"prop_id": "relic", "image_path": str(pr_cut.resolve()), "height": 120, "owner_actor_id": "b"}],
                actors=[
                    ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=760, start_y=0, z_depth=0.84, facing=1, motion_id="idle"),
                    ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1160, start_y=0, z_depth=0.90, facing=-1, motion_id="idle", expression="curious"),
                ],
                dialogue=[DialogueCue(actor_id="b", text=plan["char_b"]["line"], voice=voice_b, start_s=0.35, audio_path=str(wav_b), visemes=vis_b)],
                camera_track=[CameraKeyframe(t=0.0, x=130, y=-95, zoom=1.54), CameraKeyframe(t=3.5, x=60, y=-50, zoom=1.22)],
                fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=42, speed=1.0)],
            ),
        ]
        audio_offsets = [(wav_a, 7.85), (wav_b, 11.85)]
        total_dur = 15.0
    else:
        # 12-second 3-shot generalization sequence (Wide -> Medium Handoff + A -> Reverse Close-Up B)
        shots = [
            ShotSpec(
                episode_id=seq_name,
                shot_id="01_wide_establish",
                world_id=world.world_id,
                environment_id="env_main",
                environment_layers=env_layers,
                shot_type="wide",
                ground_plane=gp,
                duration_s=4.0,
                light_mood="golden_dusk",
                cast_shadow_angle_end_deg=15.0,
                point_lights=[PointLightDef(light_id="p_hand", x=620, y=800, color=world.palette.accent, radius=240, intensity=0.8, flicker=0.15, attach_to_actor="a")],
                props=[{"prop_id": "relic", "image_path": str(pr_cut.resolve()), "height": 115, "owner_actor_id": "a"}],
                actors=[
                    ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=440, start_y=0, end_x=800, z_depth=0.78, facing=1, motion_id="walk"),
                    ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1300, start_y=0, z_depth=0.78, facing=-1, motion_id="idle"),
                ],
                camera_track=[CameraKeyframe(t=0.0, x=-100, y=0, zoom=1.02), CameraKeyframe(t=4.0, x=20, y=-10, zoom=1.10)],
                fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=28, speed=0.85)],
            ),
            ShotSpec(
                episode_id=seq_name,
                shot_id="02_medium_handoff_a",
                world_id=world.world_id,
                environment_id="env_main",
                environment_layers=env_layers,
                shot_type="medium",
                ground_plane=gp,
                duration_s=4.0,
                light_mood="golden_dusk",
                cast_shadow_angle_end_deg=-12.0,
                point_lights=[PointLightDef(light_id="p_hand", x=960, y=800, color=world.palette.accent, radius=250, intensity=0.85, flicker=0.18, attach_to_actor="a")],
                props=[{"prop_id": "relic", "image_path": str(pr_cut.resolve()), "height": 120, "owner_actor_id": "a", "transfer_to_actor_id": "b", "transfer_at_t": 1.8}],
                actors=[
                    ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=800, start_y=0, z_depth=0.84, facing=1, motion_id="interact", interact_at_t=1.3),
                    ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1140, start_y=0, z_depth=0.84, facing=-1, motion_id="interact", interact_at_t=1.9),
                ],
                dialogue=[DialogueCue(actor_id="a", text=plan["char_a"]["line"], voice=voice_a, start_s=0.35, audio_path=str(wav_a), visemes=vis_a)],
                camera_track=[CameraKeyframe(t=0.0, x=0, y=-20, zoom=1.22), CameraKeyframe(t=4.0, x=35, y=-28, zoom=1.30)],
                fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=34, speed=0.95)],
            ),
            ShotSpec(
                episode_id=seq_name,
                shot_id="03_reverse_closeup_b",
                world_id=world.world_id,
                environment_id="env_main",
                environment_layers=env_layers,
                shot_type="over_shoulder_reverse",
                ground_plane=gp,
                duration_s=4.0,
                light_mood="twilight_glow",
                cast_shadow_angle_end_deg=-40.0,
                point_lights=[PointLightDef(light_id="p_hand", x=1060, y=780, color=world.palette.highlight, radius=270, intensity=0.9, flicker=0.18, attach_to_actor="b")],
                props=[{"prop_id": "relic", "image_path": str(pr_cut.resolve()), "height": 120, "owner_actor_id": "b"}],
                actors=[
                    ActorPlacement(actor_id="a", rig_id=rig_a.rig_id, start_x=760, start_y=0, z_depth=0.84, facing=1, motion_id="idle"),
                    ActorPlacement(actor_id="b", rig_id=rig_b.rig_id, start_x=1160, start_y=0, z_depth=0.90, facing=-1, motion_id="idle"),
                ],
                dialogue=[DialogueCue(actor_id="b", text=plan["char_b"]["line"], voice=voice_b, start_s=0.35, audio_path=str(wav_b), visemes=vis_b)],
                camera_track=[CameraKeyframe(t=0.0, x=120, y=-95, zoom=1.52), CameraKeyframe(t=4.0, x=30, y=-30, zoom=1.12)],
                fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=42, speed=1.0)],
            ),
        ]
        audio_offsets = [(wav_a, 4.35), (wav_b, 8.35)]
        total_dur = 12.0

    print(f"[{seq_name}] 5/6 Rendering {len(shots)} cinematic shots via PixiJS v8...", flush=True)
    shot_mp4s = []
    shot_metrics = []
    for sh in shots:
        mp4 = seq_dir / f"shot_{sh.shot_id}.mp4"
        m = render_shot(world, rigs, sh, mp4, store=store)
        tqa = run_temporal_qa(mp4, expect_audio=False)
        shot_mp4s.append(mp4)
        shot_metrics.append({"shot_id": sh.shot_id, "shot_type": sh.shot_type, **m, "temporal_qa": tqa})
        print(f"  -> {sh.shot_id} ({sh.shot_type}): {m['effective_fps']} fps | motion_delta={tqa['mean_motion_delta']}", flush=True)

    silent_mp4 = assemble_episode(shot_mp4s, seq_dir / f"{seq_name}_silent.mp4")
    final_mp4 = mux_dialogue_and_ambience(silent_mp4, audio_offsets, seq_dir / f"{seq_name}_FINAL.mp4", total_dur)
    final_tqa = run_temporal_qa(final_mp4, expect_audio=True)

    # Extract 6-frame audit contact sheet
    sheet_path = ART_DIR / f"phase_b2_{seq_name}_audit.jpg"
    cols, rows = 3, 2
    tw, th, pad, hh = 560, 315, 8, 24
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hh) + (rows + 1) * pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    tmp_f = seq_dir / "_qa_frames"
    tmp_f.mkdir(exist_ok=True)
    ts_list = [round(total_dur * (0.08 + 0.84 * k / 5.0), 2) for k in range(6)]
    for idx_f, ts in enumerate(ts_list):
        fp = tmp_f / f"q_{idx_f}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(final_mp4), "-frames:v", "1", "-q:v", "3", str(fp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        r, c = divmod(idx_f, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + hh + pad)
        draw.rectangle([x, y, x + tw, y + hh], fill=(32, 36, 44))
        draw.text((x + 8, y + 5), f"{seq_name} t={ts:.2f}s", fill=(240, 240, 240))
        canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    canvas.save(sheet_path, quality=90)

    print(f"[{seq_name}] 6/6 Running Gemma 4 Vision QA...", flush=True)
    vqa = review_contact_sheet_with_gemma_vision(sheet_path)
    unload_gemma()

    return {
        "seq_name": seq_name,
        "wall_s": round(time.time() - t0, 2),
        "final_mp4": str(final_mp4),
        "audit_sheet": str(sheet_path),
        "dialogue": {"char_a": plan["char_a"]["line"], "char_b": plan["char_b"]["line"]},
        "shot_metrics": shot_metrics,
        "final_temporal_qa": final_tqa,
        "gemma_vision_qa": vqa,
    }


def main() -> None:
    seq1 = _produce_sequence(
        seq_name="seq1_forest_lantern_b2",
        world_id="world_forest_b2",
        theme="Two whimsical forest travelers meeting at golden twilight in an enchanted mossy stone-arch clearing to hand over a glowing starlight lantern",
        voice_a="orpheus:jess",
        voice_b="orpheus:leo",
        four_shots=True,
        seed_base=700,
    )
    seq2 = _produce_sequence(
        seq_name="seq2_coastal_observatory_b2",
        world_id="world_harbour_b2",
        theme="An ancient coastal astronomer and a young maritime navigator meeting on a windswept sandstone cliff terrace overlooking a turquoise harbour at sunset to exchange a glowing brass astrolabe",
        voice_a="orpheus:tara",
        voice_b="orpheus:dan",
        four_shots=False,
        seed_base=900,
    )
    full_report = {
        "phase_b1_recorded_failures": [
            "BiRefNet fp16 input dtype mismatch (fixed via model parameter dtype alignment)",
            "Orpheus worker CLI required --jobs/--result flags (fixed in audio_lipsync.py)",
        ],
        "sequence_1_comparison": seq1,
        "sequence_2_generalization": seq2,
    }
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    (OUT_BASE / "phase_b2_full_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print("=== PHASE B.2 COMPLETE ===")
    print(json.dumps(full_report, indent=2))


if __name__ == "__main__":
    main()
