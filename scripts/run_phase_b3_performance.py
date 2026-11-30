"""Phase B.3 — Character Performance & Artistic Cohesion: 3 Distinct 10-Second Benchmarks.

100% autonomous, zero hardcoded choreography, zero Wan dependency:
  1. Physical Comedy (10s)  : Character slips, recovers, and reacts
  2. Emotional Acting (10s) : Character transitions from sadness -> realization -> excitement during dialogue
  3. Dynamic Action (10s)   : Character runs, anticipates, leaps over an obstacle, and lands with squash-and-stretch

Key Phase B.3 Engine Breakthroughs:
  - Seamless 13x21 weighted PixiJS MeshPlane deformation (ZERO torn shoulder/elbow seams!)
  - Custom GLSL directional rim-light & surface wrap shading shader
  - Autonomous Gemma 4 narrative-intent choreography (PerformanceBeat timeline)
  - Shared visual style conditioning across character, prop/obstacle, and multi-layer painted environment
  - Rendered-frame Temporal QA + Gemma 4 Vision QA against 7/10 film rubric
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
    build_seamless_mesh_character_rig,
    decontaminate_cutout_file,
    run_painted_factory,
)
from lov_anim.renderer import assemble_episode, render_shot
from lov_anim.schemas import (
    ActorPlacement,
    CameraKeyframe,
    DialogueCue,
    EnvironmentLayer,
    GroundPlaneDef,
    PerformanceBeat,
    PointLightDef,
    ShaderFXCue,
    ShotSpec,
    WorldSpec,
)
from lov_anim.store import StudioStore
from lov_anim.vision_qa import review_contact_sheet_with_gemma_vision, run_temporal_qa

ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = ROOT / "output" / "phase_b3"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

_ALLOWED_POSES = {
    "idle",
    "walk",
    "sprint_run",
    "crouch_anticipate",
    "airborne_leap",
    "land_squash",
    "slip_fall",
    "recover_stand",
    "slumped_sad",
    "realization_lift",
    "excited_joy",
}
_ALLOWED_EMOTIONS = {"neutral", "sad", "surprised", "embarrassed", "determined", "excited", "happy"}


def _gemma_direct_performance(bench_id: str, narrative_brief: str, voice: str) -> dict[str, Any]:
    system = (
        "You are an Oscar-caliber 2D Animation Director (Klaus / Studio Ghibli / Pixar). "
        "Independently art-direct a cohesive 10-second animated film sequence (2 shots: 5s + 5s) "
        "with ONE shared visual style string across environment, obstacle/prop, and character, PLUS "
        "autonomous PerformanceBeat choreography driven purely by narrative intent. "
        "CRITICAL: Every image prompt MUST specify strictly wordless artwork (zero text/letters). "
        "Character prompt MUST be full-body 3/4 view facing right, feet planted, plain solid neutral background. "
        "Output ONLY valid JSON."
    )
    prompt = f"""BENCHMARK_ID: {bench_id}
NARRATIVE BRIEF: {narrative_brief}

Allowed pose values: {sorted(_ALLOWED_POSES)}
Allowed emotion values: {sorted(_ALLOWED_EMOTIONS)}

Return JSON with this exact schema:
{{
  "world": {{
    "world_id": "w_{bench_id}",
    "title": "<short evocative title>",
    "genre": "animated_film",
    "art_direction": "<cohesive hand-painted 2D feature film look>",
    "palette": {{
      "primary": "#1E3246",
      "secondary": "#3A5F6F",
      "accent": "#F4B961",
      "highlight": "#FFF2CC",
      "shadow_tint": "#121C29",
      "outline_dark": "#1B1E28"
    }},
    "light_moods": [
      {{"name": "mood_1", "key_angle_deg": 38, "key_color": "#F4B961", "key_intensity": 0.95, "ambient_color": "#3A5F6F", "ambient_intensity": 0.35, "rim_color": "#FFF2CC", "rim_intensity": 0.65, "bloom_strength": 0.2, "shadow_opacity": 0.45}},
      {{"name": "mood_2", "key_angle_deg": -24, "key_color": "#FFD180", "key_intensity": 1.05, "ambient_color": "#264653", "ambient_intensity": 0.3, "rim_color": "#FFF5D6", "rim_intensity": 0.72, "bloom_strength": 0.25, "shadow_opacity": 0.48}}
    ]
  }},
  "shared_style": "<shared 2D hand-painted feature animation style string (brushwork, color harmony, ink line weight) used on EVERY plate>",
  "bg_prompt": "<wide 16:9 hand-painted storybook background with a clear walkable ground floor across the bottom 20%, rich atmospheric depth, NO characters, strictly wordless>",
  "fg_prompt": "<dark-tinted foreground framing foliage/posts ONLY on far left & far right edges, center 78% completely empty plain white, strictly wordless>",
  "character_prompt": "<full-body three-quarter view facing right, expressive face, distinct silhouette, arms slightly apart, feet planted, isolated on plain solid light neutral background, zero scenery, zero text>",
  "prop_prompt": "<single hand-painted obstacle/prop (e.g. wet puddle/fruit crate/wooden barrel/glowing letter) isolated on plain solid white background, strictly wordless>",
  "prop_x": 960,
  "dialogue_line": "<expressive 7-11 word spoken line matching the narrative peak>",
  "dialogue_shot": 2,
  "shot_1": {{
    "shot_type": "wide",
    "light_mood": "mood_1",
    "start_x": 420,
    "cam_start": {{"x": -90, "y": 0, "zoom": 1.04}},
    "cam_end": {{"x": 40, "y": -10, "zoom": 1.12}},
    "beats": [
      {{"t_start": 0.0, "t_end": 2.4, "pose": "walk", "emotion": "neutral", "target_x": 860, "jump_height": 0, "lean_deg": 6, "arm_energy": 0.6, "squash_y": 1.0}},
      {{"t_start": 2.4, "t_end": 5.0, "pose": "slip_fall", "emotion": "surprised", "target_x": 1020, "jump_height": 40, "lean_deg": -35, "arm_energy": 1.3, "squash_y": 0.88}}
    ]
  }},
  "shot_2": {{
    "shot_type": "closeup",
    "light_mood": "mood_2",
    "start_x": 1020,
    "cam_start": {{"x": 60, "y": -55, "zoom": 1.42}},
    "cam_end": {{"x": 40, "y": -35, "zoom": 1.24}},
    "beats": [
      {{"t_start": 0.0, "t_end": 2.2, "pose": "recover_stand", "emotion": "embarrassed", "target_x": 1020, "jump_height": 0, "lean_deg": 4, "arm_energy": 0.5, "squash_y": 0.94}},
      {{"t_start": 2.2, "t_end": 5.0, "pose": "excited_joy", "emotion": "happy", "target_x": 1040, "jump_height": 18, "lean_deg": -4, "arm_energy": 0.9, "squash_y": 1.04}}
    ]
  }}
}}"""
    return call_gemma_json(system, prompt, temperature=0.45, num_predict=2600)


def _clean_beats(raw_beats: list[dict[str, Any]]) -> list[PerformanceBeat]:
    out: list[PerformanceBeat] = []
    for rb in raw_beats:
        pose = str(rb.get("pose") or "idle").strip().lower()
        if pose not in _ALLOWED_POSES:
            pose = "idle"
        emo = str(rb.get("emotion") or "neutral").strip().lower()
        if emo not in _ALLOWED_EMOTIONS:
            emo = "neutral"
        ts = max(0.0, float(rb.get("t_start", 0.0)))
        te = max(ts + 0.2, min(5.0, float(rb.get("t_end", 5.0))))
        out.append(
            PerformanceBeat(
                t_start=ts,
                t_end=te,
                pose=pose,  # type: ignore[arg-type]
                emotion=emo,  # type: ignore[arg-type]
                target_x=float(rb["target_x"]) if rb.get("target_x") is not None else None,
                jump_height=max(0.0, min(280.0, float(rb.get("jump_height", 0.0)))),
                lean_deg=max(-70.0, min(70.0, float(rb.get("lean_deg", 0.0)))),
                arm_energy=max(0.0, min(1.5, float(rb.get("arm_energy", 0.5)))),
                squash_y=max(0.72, min(1.28, float(rb.get("squash_y", 1.0)))),
            )
        )
    return out


def _run_benchmark(bench_id: str, brief: str, voice: str, seed_base: int) -> dict[str, Any]:
    t0 = time.time()
    bdir = OUT_BASE / bench_id
    assets_dir = bdir / "assets"
    audio_dir = bdir / "audio"
    bdir.mkdir(parents=True, exist_ok=True)
    store = StudioStore(bdir / "studio.db")

    plan_p = bdir / "plan.json"
    if plan_p.is_file():
        plan = json.loads(plan_p.read_text(encoding="utf-8"))
    else:
        print(f"[{bench_id}] 1/6 Gemma 4 directing art & autonomous choreography...", flush=True)
        plan = _gemma_direct_performance(bench_id, brief, voice)
        plan_p.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    unload_gemma()

    world = WorldSpec.model_validate(plan["world"])
    store.save_world(world)
    style = str(plan.get("shared_style") or "Hand-painted 2D animated feature film, warm gouache brushwork, expressive ink contours,")
    wordless = "strictly wordless artwork, zero text, zero letters, zero captions."

    bg_png = assets_dir / "bg.png"
    fg_raw, fg_cut = assets_dir / "fg_raw.png", assets_dir / "fg_cutout.png"
    ch_raw, ch_cut = assets_dir / "char_raw.png", assets_dir / "char_cutout.png"
    pr_raw, pr_cut = assets_dir / "prop_raw.png", assets_dir / "prop_cutout.png"

    jobs = [
        {"out_path": str(bg_png), "prompt": f"{style} {plan['bg_prompt']} {wordless}", "width": 1280, "height": 720, "seed": seed_base + 1},
        {"out_path": str(fg_raw), "cutout_path": str(fg_cut), "prompt": f"{style} {plan['fg_prompt']} {wordless}", "width": 1280, "height": 720, "seed": seed_base + 2},
        {"out_path": str(ch_raw), "cutout_path": str(ch_cut), "prompt": f"{style} {plan['character_prompt']} {wordless}", "width": 768, "height": 1024, "seed": seed_base + 3},
        {"out_path": str(pr_raw), "cutout_path": str(pr_cut), "prompt": f"{style} {plan['prop_prompt']} {wordless}", "width": 512, "height": 512, "seed": seed_base + 4},
    ]
    print(f"[{bench_id}] 2/6 Generating shared-style painted plates & BiRefNet cutouts...", flush=True)
    run_painted_factory(jobs, bdir / "factory")
    decontaminate_cutout_file(fg_cut, erode_px=2)
    decontaminate_cutout_file(pr_cut, erode_px=2)

    print(f"[{bench_id}] 3/6 Building seamless weighted-mesh character RigSpec (ZERO limb seams)...", flush=True)
    asset, rig = build_seamless_mesh_character_rig(ch_cut, f"char_{bench_id}", world.world_id, plan["character_prompt"], bdir / "rig")
    store.save_asset(asset)
    store.save_rig(rig)

    print(f"[{bench_id}] 4/6 Synthesizing Orpheus 3B voice ({voice}) & visemes...", flush=True)
    dlg_text = str(plan.get("dialogue_line") or "Whoa, I actually made it!")
    wav_p, _ = synthesize_orpheus_dialogue(dlg_text, voice, audio_dir / "dialogue.wav")
    dlg_shot_idx = int(plan.get("dialogue_shot", 2))
    vis = extract_visemes_from_wav(wav_p, offset_s=0.45)

    env_layers = [
        EnvironmentLayer(layer_id="bg", image_path=str(bg_png.resolve()), parallax=0.22, z_order=0, scale=1.06),
        EnvironmentLayer(layer_id="fg", image_path=str(fg_cut.resolve()), parallax=1.35, z_order=9, y_offset=10, scale=1.08, blur=3.0, alpha=0.86),
    ]
    gp = GroundPlaneDef(y_far=865.0, y_near=1010.0, scale_far=0.80, scale_near=1.18)
    prop_x = float(plan.get("prop_x", 960.0))
    prop_dict = {"prop_id": "prop_main", "image_path": str(pr_cut.resolve()), "x": prop_x, "y": 975.0, "height": 135.0}

    shots: list[ShotSpec] = []
    for s_idx, skey in [(1, "shot_1"), (2, "shot_2")]:
        sd = plan[skey]
        stype = sd.get("shot_type", "wide" if s_idx == 1 else "closeup")
        if stype not in ("wide", "medium", "closeup", "over_shoulder_reverse"):
            stype = "wide" if s_idx == 1 else "closeup"
        c0 = sd.get("cam_start") or {"x": 0, "y": 0, "zoom": 1.05}
        c1 = sd.get("cam_end") or {"x": 0, "y": 0, "zoom": 1.12}
        beats = _clean_beats(sd.get("beats") or [])
        dlg_list = [DialogueCue(actor_id="hero", text=dlg_text, voice=voice, start_s=0.45, audio_path=str(wav_p), visemes=vis)] if s_idx == dlg_shot_idx else []
        shots.append(
            ShotSpec(
                episode_id=bench_id,
                shot_id=f"0{s_idx}_{stype}",
                world_id=world.world_id,
                environment_id="env_main",
                environment_layers=env_layers,
                shot_type=stype,  # type: ignore[arg-type]
                ground_plane=gp,
                duration_s=5.0,
                light_mood=str(sd.get("light_mood") or ("mood_1" if s_idx == 1 else "mood_2")),
                cast_shadow_angle_end_deg=12.0 if s_idx == 1 else -34.0,
                props=[prop_dict],
                actors=[
                    ActorPlacement(
                        actor_id="hero",
                        rig_id=rig.rig_id,
                        start_x=float(sd.get("start_x", 500 if s_idx == 1 else 960)),
                        start_y=0.0,
                        z_depth=0.84 if s_idx == 1 else 0.90,
                        facing=1,
                        performance_beats=beats,
                    )
                ],
                dialogue=dlg_list,
                camera_track=[
                    CameraKeyframe(t=0.0, x=float(c0.get("x", 0)), y=float(c0.get("y", 0)), zoom=max(0.8, min(1.8, float(c0.get("zoom", 1.05))))),
                    CameraKeyframe(t=5.0, x=float(c1.get("x", 0)), y=float(c1.get("y", 0)), zoom=max(0.8, min(1.8, float(c1.get("zoom", 1.12))))),
                ],
                fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=30, speed=0.95)],
            )
        )

    print(f"[{bench_id}] 5/6 Rendering 2 shots (10s @ 1080p 30fps) with seamless weighted mesh + GLSL rim light...", flush=True)
    mp4s = []
    smetrics = []
    for sh in shots:
        mp4 = bdir / f"{sh.shot_id}.mp4"
        m = render_shot(world, {rig.rig_id: rig}, sh, mp4, store=store)
        tqa = run_temporal_qa(mp4, expect_audio=False)
        mp4s.append(mp4)
        smetrics.append({"shot_id": sh.shot_id, "shot_type": sh.shot_type, **m, "temporal_qa": tqa})
        print(f"  -> {sh.shot_id}: {m['effective_fps']} fps | motion_delta={tqa['mean_motion_delta']}", flush=True)

    silent = assemble_episode(mp4s, bdir / f"{bench_id}_silent.mp4")
    audio_offset = 0.45 if dlg_shot_idx == 1 else 5.45
    final_mp4 = mux_dialogue_and_ambience(silent, [(wav_p, audio_offset)], bdir / f"{bench_id}_FINAL.mp4", 10.0)
    final_tqa = run_temporal_qa(final_mp4, expect_audio=True)

    # 6-frame visual audit sheet
    sheet = ART_DIR / f"phase_b3_{bench_id}_audit.jpg"
    cols, rows, tw, th, pad, hh = 3, 2, 560, 315, 8, 24
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hh) + (rows + 1) * pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    tmp_f = bdir / "_qa_frames"
    tmp_f.mkdir(exist_ok=True)
    for i, ts in enumerate([0.8, 2.4, 4.2, 5.8, 7.6, 9.2]):
        fp = tmp_f / f"f{i}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(final_mp4), "-frames:v", "1", "-q:v", "3", str(fp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        r, c = divmod(i, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + hh + pad)
        draw.rectangle([x, y, x + tw, y + hh], fill=(32, 36, 44))
        draw.text((x + 8, y + 5), f"{bench_id} t={ts:.1f}s", fill=(240, 240, 240))
        canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    canvas.save(sheet, quality=90)

    print(f"[{bench_id}] 6/6 Running Gemma 4 Vision QA...", flush=True)
    vqa = review_contact_sheet_with_gemma_vision(sheet)
    unload_gemma()

    return {
        "bench_id": bench_id,
        "wall_s": round(time.time() - t0, 2),
        "final_mp4": str(final_mp4),
        "audit_sheet": str(sheet),
        "dialogue": dlg_text,
        "shot_metrics": smetrics,
        "final_temporal_qa": final_tqa,
        "gemma_vision_qa": vqa,
    }


def main() -> None:
    benchmarks = [
        (
            "bench1_physical_comedy",
            "Physical comedy in a warm sunlit cobblestone marketplace: a cheerful apprentice baker walks briskly, suddenly slips on a wet puddle near a fallen basket, flails backward in surprise, then recovers with an embarrassed laugh.",
            "orpheus:leo",
            1100,
        ),
        (
            "bench2_emotional_acting",
            "Emotional acting inside a quiet rain-lit botanical greenhouse: a young inventor starts slumped in deep sadness beside a broken clockwork bird, suddenly has a spark of realization as warm sunlight breaks through, and rises in genuine excitement during dialogue.",
            "orpheus:jess",
            1200,
        ),
        (
            "bench3_dynamic_action",
            "Dynamic action on a windswept sunset stone rooftop bridge: an agile courier sprints forward, crouches in tight anticipation, leaps in a high parabolic arc over a weathered wooden crate barrier, lands with solid impact squash, and celebrates.",
            "orpheus:dan",
            1300,
        ),
    ]
    results = []
    for bid, brief, voice, seed in benchmarks:
        results.append(_run_benchmark(bid, brief, voice, seed))

    OUT_BASE.mkdir(parents=True, exist_ok=True)
    (OUT_BASE / "phase_b3_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("=== PHASE B.3 ALL 3 PERFORMANCE BENCHMARKS COMPLETE ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
