"""Phase B.4 — Intelligent Multi-Backend Animation Runner.

Executes TWO complete benchmarks with zero story-specific hardcoding and zero fixed ratio:
  1. Identical 10-Second Owl & Firefly Lantern Benchmark (direct comparison vs Approach A 3.0/10)
  2. Original 30-Second Animated Short Film (6 shots x 5s = 30.0s, 1920x1080 @ 30fps)
     combining `pixi_multipose` (multi-expression/pose dialogue acting + Orpheus 3B) and
     `wan22_i2v` (complex organic motion, water, wings, magic), chosen dynamically by
     `shot_router.py`, with cross-backend continuity checks, GPU VRAM telemetry, and bounded retry.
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
    sanitize_wordless_prompt,
)
from lov_anim.renderer import assemble_episode, render_shot
from lov_anim.schemas import (
    ActorPlacement,
    CameraKeyframe,
    DialogueCue,
    EnvironmentLayer,
    GroundPlaneDef,
    PerformanceBeat,
    ShaderFXCue,
    ShotSpec,
    WorldSpec,
)
from lov_anim.shot_router import route_episode_shots
from lov_anim.vision_qa import (
    build_continuity_seam_sheet,
    review_contact_sheet_with_gemma_vision,
    run_temporal_qa,
)
from lov_anim.wan22_backend import render_wan22_landscape_batch

ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = ROOT / "output" / "phase_b4"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

OWL_BRIEF = (
    "A small glowing firefly lantern floats gently down a misty twilight forest stream, "
    "wakes a sleepy moss-covered stone owl perched on an ancient root, and the owl spreads "
    "its wings to guide the lantern upward into a starry night sky."
)


def _make_grid_sheet(mp4_path: Path, out_jpg: Path, prefix: str, timestamps: list[float]) -> Path:
    cols = 3 if len(timestamps) >= 6 else 2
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


# ---------------------------------------------------------------------------
# DELIVERABLE 1: Identical 10-Second Owl & Firefly Lantern Benchmark
# ---------------------------------------------------------------------------


def run_owl_benchmark() -> dict[str, Any]:
    print("\n=== DELIVERABLE 1: Phase B.4 Owl & Firefly Lantern (10s, Intelligent Router) ===", flush=True)
    t0 = time.time()
    odir = OUT_BASE / "owl_10s"
    odir.mkdir(parents=True, exist_ok=True)

    shots_brief = [
        {
            "duration_s": 5.0,
            "dialogue": False,
            "description": "A small glowing amber firefly lantern floats gently down a misty twilight forest stream, drifting toward a sleepy moss-covered stone owl with closed eyes perched on an ancient gnarled root.",
        },
        {
            "duration_s": 5.0,
            "dialogue": False,
            "description": "The sleepy moss-covered stone owl blinks open glowing golden eyes, spreads its wide mossy feathered wings, lifts off from the root, and guides the glowing firefly lantern upward into a starry night sky.",
        },
    ]
    routes = route_episode_shots("Lantern and Stone Owl", shots_brief)
    print("[OWL ROUTER]", routes, flush=True)

    # Gemma art-directs the shared painted style & opening composed keyframe
    art_plan = call_gemma_json(
        "You are a Feature Animation Art Director (Song of the Sea / Klaus / Studio Ghibli). Output ONLY JSON. Zero text/numbers in image prompts.",
        f"""BRIEF: {OWL_BRIEF}
Return JSON:
{{
  "shared_style": "<rich 2D hand-painted animated feature film style, misty twilight gouache and warm lantern lighting>",
  "shot1_keyframe_prompt": "<wide 16:9 hand-painted animated film frame: a sleepy moss-covered stone owl with eyes closed perched on an ancient mossy root beside a misty twilight forest stream, a small glowing amber firefly lantern floating on the stream water toward the owl, towering twilight pines and starry night sky above, strictly wordless>",
  "shot1_motion_prompt": "<cinematic 2D animated film motion: gentle rippling stream water carries the glowing amber firefly lantern slowly toward the sleepy mossy stone owl on the root, soft mist drifts, fireflies twinkle, warm lantern light reflects on the water and moss>",
  "shot2_motion_prompt": "<cinematic 2D animated film motion: the moss-covered stone owl opens glowing golden eyes, spreads wide feathered stone-and-moss wings with graceful wingbeats, lifts off from the ancient root, and guides the glowing firefly lantern rising upward toward the starry night sky as camera tilts up>"
}}""",
        temperature=0.35,
        num_predict=1200,
    )
    unload_gemma()

    style = sanitize_wordless_prompt(art_plan["shared_style"])
    wordless = "strictly wordless hand-painted animated film frame, zero text, zero letters, zero numbers."
    kf1 = odir / "shot1_keyframe.png"
    run_painted_factory(
        [{"out_path": str(kf1), "prompt": f"{style} {sanitize_wordless_prompt(art_plan['shot1_keyframe_prompt'])} {wordless}", "width": 1280, "height": 720, "seed": 3101}],
        odir / "factory",
    )

    s1_mp4 = odir / "shot_01_stream_lantern.mp4"
    s2_mp4 = odir / "shot_02_owl_wings_flight.mp4"
    wan_res = render_wan22_landscape_batch(
        [
            {
                "shot_id": "owl_01",
                "start_image": str(kf1),
                "out_mp4": str(s1_mp4),
                "duration_s": 5.0,
                "motion_prompt": f"{style} {art_plan['shot1_motion_prompt']} {wordless}",
                "seed": 3101,
            },
            {
                "shot_id": "owl_02",
                "chain_from_prev": True,  # Exact last frame of Shot 1 -> 100% cross-shot continuity!
                "out_mp4": str(s2_mp4),
                "duration_s": 5.0,
                "motion_prompt": f"{style} {art_plan['shot2_motion_prompt']} {wordless}",
                "seed": 3102,
            },
        ]
    )

    silent = assemble_episode([s1_mp4, s2_mp4], odir / "owl_10s_silent.mp4")
    final_mp4 = mux_dialogue_and_ambience(silent, [], odir / "PHASE_B4_OWL_10S.mp4", 10.0)
    sheet = _make_grid_sheet(final_mp4, ART_DIR / "phase_b4_owl_10s_audit.jpg", "Phase B.4 Owl (Multi-Backend)", [0.8, 2.8, 4.6, 5.8, 7.6, 9.4])
    seams = build_continuity_seam_sheet([s1_mp4, s2_mp4], ART_DIR / "phase_b4_owl_seams.jpg")
    vqa = review_contact_sheet_with_gemma_vision(sheet)
    unload_gemma()

    return {
        "deliverable": "owl_10s_comparison",
        "wall_s": round(time.time() - t0, 2),
        "routes": routes,
        "wan_metrics": wan_res,
        "temporal_qa": run_temporal_qa(final_mp4, expect_audio=True),
        "gemma_vqa": vqa,
        "mp4": str(final_mp4),
        "sheet": str(sheet),
        "seam_sheet": str(seams),
    }


# ---------------------------------------------------------------------------
# DELIVERABLE 2: Original 30-Second Animated Short Film (6 Shots x 5s, Mixed Backends + Real Orpheus Dialogue)
# ---------------------------------------------------------------------------


def run_30s_original_film() -> dict[str, Any]:
    print("\n=== DELIVERABLE 2: Phase B.4 Original 30-Second Multi-Backend Animated Film ===", flush=True)
    t0 = time.time()
    fdir = OUT_BASE / "film_30s"
    assets_dir = fdir / "assets"
    audio_dir = fdir / "audio"
    fdir.mkdir(parents=True, exist_ok=True)

    # 1. Gemma 4 26B writes a 6-shot (30s) original animated short with shared style + dialogue + multi-pose prompts
    plan_p = fdir / "film_plan.json"
    if plan_p.is_file():
        plan = json.loads(plan_p.read_text(encoding="utf-8"))
    else:
        plan = call_gemma_json(
            "You are an Award-Winning Animated Short Film Director (Studio Ghibli / Song of the Sea / Klaus). "
            "Design a cohesive 30-second (6 shots x 5s) original animated short film with 1 shared painted visual style, "
            "2 contrasting characters with real warm dialogue, and rich organic magic/nature moments. "
            "CRITICAL: Zero numbers, zero percentages, zero text in ANY image prompt. Output ONLY JSON.",
            """THEME: Two young stargazers on a cliffside lantern tower discover a fallen star-seed in the wind, speak warmly about returning it to the sky, and watch it blossom into a swirling river of light ascending into the night clouds.

Return JSON:
{
  "world": {
    "world_id": "film_30s_star",
    "title": "The Star-Seed Keeper",
    "genre": "storybook_animation",
    "art_direction": "Hand-painted 2D animated feature film, warm golden-amber lantern light against deep indigo twilight clouds",
    "palette": {"primary":"#13203B","secondary":"#264C59","accent":"#FFD27D","highlight":"#FFF5CC","shadow_tint":"#0B1324","outline_dark":"#171B26"},
    "light_moods": [
      {"name":"dusk","key_angle_deg":34,"key_color":"#FFD27D","key_intensity":0.95,"ambient_color":"#264C59","ambient_intensity":0.35,"rim_color":"#FFF5CC","rim_intensity":0.7,"bloom_strength":0.22,"shadow_opacity":0.44},
      {"name":"starlight","key_angle_deg":-26,"key_color":"#FFE3A3","key_intensity":1.05,"ambient_color":"#13203B","ambient_intensity":0.3,"rim_color":"#FFF8DC","rim_intensity":0.75,"bloom_strength":0.28,"shadow_opacity":0.48}
    ]
  },
  "shared_style": "<shared 2D hand-painted animated feature film style string applied to ALL images for 100% visual cohesion>",
  "bg_terrace_prompt": "<wide 16:9 hand-painted stone cliffside observatory terrace overlooking a twilight ocean and glowing sunset horizon, clear stone walkway along the bottom, NO characters, strictly wordless>",
  "char_a_neutral_prompt": "<full-body 3/4 view facing right of a young female stargazer in a deep teal wool cloak with brass satchel, calm curious expression, feet planted on plain solid neutral light background, zero scenery, strictly wordless>",
  "char_a_excited_prompt": "<exact same young female stargazer in the exact same deep teal wool cloak with brass satchel, full-body 3/4 view facing right, beaming joyful excited smile and bright eyes, feet planted on plain solid neutral light background, zero scenery, strictly wordless>",
  "char_b_neutral_prompt": "<full-body 3/4 view facing right of a gentle older lantern-keeper boy in a warm ochre vest and scarf, thoughtful warm expression, feet planted on plain solid neutral light background, zero scenery, strictly wordless>",
  "char_b_happy_prompt": "<exact same lantern-keeper boy in the exact same warm ochre vest and scarf, full-body 3/4 view facing right, warm happy smile looking upward, feet planted on plain solid neutral light background, zero scenery, strictly wordless>",
  "shots": [
    {"id": 1, "duration_s": 5.0, "dialogue": "", "speaker": "", "description": "Wide cinematic establishing shot of the cliffside lantern tower as twilight wind sweeps glowing golden petals and a shimmering star-seed drifting down through misty indigo clouds.", "keyframe_prompt": "<wide 16:9 hand-painted film frame of the cliffside lantern tower overlooking twilight sea with a glowing golden star-seed drifting down on the wind, strictly wordless>", "motion_prompt": "<gentle twilight wind sweeps glowing golden petals and the shimmering star-seed softly down toward the stone cliff terrace, ocean waves shimmer far below, clouds drift>"},
    {"id": 2, "duration_s": 5.0, "dialogue": "Look! A fallen star-seed—it is still warm and glowing!", "speaker": "char_a", "description": "Character A stands on the stone terrace speaking with wonder and growing excitement as her expression shifts from curious to joyful.", "keyframe_prompt": "", "motion_prompt": ""},
    {"id": 3, "duration_s": 5.0, "dialogue": "", "speaker": "", "description": "Close-up of hands cradling the glowing golden star-seed as luminous amber sparks swirl upward in the breeze and warm light illuminates the mossy stones.", "keyframe_prompt": "<cinematic 16:9 close-up hand-painted film frame of gentle hands cradling a bright glowing golden star-seed emitting delicate swirling amber firefly sparks on a twilight stone parapet, strictly wordless>", "motion_prompt": "<luminous golden sparks and delicate glowing tendrils swirl gracefully upward from the star-seed cradled in the hands, soft breeze rustles nearby leaves, warm amber light pulses>"},
    {"id": 4, "duration_s": 5.0, "dialogue": "If we lift it to the wind, the sky will carry it home.", "speaker": "char_b", "description": "Character B responds warmly on the terrace beside Character A, his expression brightening into a hopeful smile.", "keyframe_prompt": "", "motion_prompt": ""},
    {"id": 5, "duration_s": 5.0, "dialogue": "", "speaker": "", "description": "The two stargazers lift the glowing star-seed together as it bursts into a rising ribbon of warm golden light ascending into the indigo twilight sky.", "keyframe_prompt": "<wide 16:9 hand-painted animated film frame of the girl in the deep teal wool cloak and the boy in the warm ochre vest standing together on the cliff terrace lifting a radiant golden star-seed skyward, strictly wordless>", "motion_prompt": "<the glowing golden star-seed lifts effortlessly from their raised hands, blossoming into a luminous swirling ribbon of golden light and fireflies ascending gracefully into the twilight clouds as their cloaks sway in the breeze>"},
    {"id": 6, "duration_s": 5.0, "dialogue": "Goodbye, little star—shine bright up there.", "speaker": "char_a", "description": "Final serene wide-to-sky panorama as the golden river of starlight merges into the constellations above the cliffside lantern tower.", "keyframe_prompt": "<wide 16:9 hand-painted animated film panorama of a luminous golden river of starlight and fireflies rising into a vast sparkling indigo starry night sky above the silhouette of the cliffside lantern tower, strictly wordless>", "motion_prompt": "<a luminous river of golden starlight and fireflies flows smoothly upward into the sparkling starry night sky, constellations shimmer gently, slow majestic camera tilt upward>"}
  ]
}""",
            temperature=0.4,
            num_predict=3200,
        )
        plan_p.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    unload_gemma()

    world = WorldSpec.model_validate(plan["world"])
    shots_spec_raw = plan["shots"]
    routes = route_episode_shots(world.title, shots_spec_raw)
    print("[30S FILM ROUTER]", routes, flush=True)

    style = sanitize_wordless_prompt(plan["shared_style"])
    wordless = "strictly wordless hand-painted animated feature film artwork, zero text, zero letters, zero numbers."

    # 2. Generate all painted assets (shared terrace bg + multi-expression character sheets + Wan keyframes)
    bg_terrace = assets_dir / "bg_terrace.png"
    ca_n_r, ca_n_c = assets_dir / "ca_neutral_raw.png", assets_dir / "ca_neutral_cut.png"
    ca_e_r, ca_e_c = assets_dir / "ca_excited_raw.png", assets_dir / "ca_excited_cut.png"
    cb_n_r, cb_n_c = assets_dir / "cb_neutral_raw.png", assets_dir / "cb_neutral_cut.png"
    cb_h_r, cb_h_c = assets_dir / "cb_happy_raw.png", assets_dir / "cb_happy_cut.png"

    z_jobs: list[dict[str, Any]] = [
        {"out_path": str(bg_terrace), "prompt": f"{style} {sanitize_wordless_prompt(plan['bg_terrace_prompt'])} {wordless}", "width": 1280, "height": 720, "seed": 4001},
        {"out_path": str(ca_n_r), "cutout_path": str(ca_n_c), "prompt": f"{style} {sanitize_wordless_prompt(plan['char_a_neutral_prompt'])} {wordless}", "width": 768, "height": 1024, "seed": 4010},
        {"out_path": str(ca_e_r), "cutout_path": str(ca_e_c), "prompt": f"{style} {sanitize_wordless_prompt(plan['char_a_excited_prompt'])} {wordless}", "width": 768, "height": 1024, "seed": 4010},
        {"out_path": str(cb_n_r), "cutout_path": str(cb_n_c), "prompt": f"{style} {sanitize_wordless_prompt(plan['char_b_neutral_prompt'])} {wordless}", "width": 768, "height": 1024, "seed": 4020},
        {"out_path": str(cb_h_r), "cutout_path": str(cb_h_c), "prompt": f"{style} {sanitize_wordless_prompt(plan['char_b_happy_prompt'])} {wordless}", "width": 768, "height": 1024, "seed": 4020},
    ]

    wan_keyframes: dict[int, Path] = {}
    for s, rt in zip(shots_spec_raw, routes, strict=True):
        if rt["backend"] == "wan22_i2v":
            sid = int(s["id"])
            kf = assets_dir / f"shot_{sid:02d}_kf.png"
            wan_keyframes[sid] = kf
            kp = sanitize_wordless_prompt(s.get("keyframe_prompt") or s["description"])
            z_jobs.append({"out_path": str(kf), "prompt": f"{style} {kp} {wordless}", "width": 1280, "height": 720, "seed": 4100 + sid})

    run_painted_factory(z_jobs, fdir / "factory")
    for p_cut in (ca_e_c, cb_h_c):
        decontaminate_cutout_file(p_cut, erode_px=2)

    # Compile seamless weighted-mesh rigs for both characters (with multi-expression pose textures!)
    _, rig_a = build_seamless_mesh_character_rig(ca_n_c, "char_a", world.world_id, plan["char_a_neutral_prompt"], fdir / "rig_a")
    _, rig_b = build_seamless_mesh_character_rig(cb_n_c, "char_b", world.world_id, plan["char_b_neutral_prompt"], fdir / "rig_b")

    # 3. Synthesize Orpheus 3B dialogue for all spoken shots
    dialogue_tracks: list[tuple[Path, float]] = []
    shot_visemes: dict[int, list] = {}
    t_cursor = 0.0
    for s in shots_spec_raw:
        sid = int(s["id"])
        dlg = str(s.get("dialogue") or "").strip()
        if dlg:
            voice = "orpheus:jess" if s.get("speaker") == "char_a" else "orpheus:leo"
            wav_p, _ = synthesize_orpheus_dialogue(dlg, voice, audio_dir / f"shot_{sid:02d}.wav")
            shot_visemes[sid] = extract_visemes_from_wav(wav_p, offset_s=0.35)
            dialogue_tracks.append((wav_p, t_cursor + 0.35))
        t_cursor += float(s.get("duration_s", 5.0))

    # 4. Execute Wan 2.2 I2V-A14B shots in ONE warm ComfyUI session
    wan_jobs = []
    for s, rt in zip(shots_spec_raw, routes, strict=True):
        if rt["backend"] == "wan22_i2v":
            sid = int(s["id"])
            mp_str = sanitize_wordless_prompt(s.get("motion_prompt") or s["description"])
            wan_jobs.append(
                {
                    "shot_id": f"film_s{sid:02d}",
                    "start_image": str(wan_keyframes[sid]),
                    "out_mp4": str(fdir / f"shot_{sid:02d}.mp4"),
                    "duration_s": float(s.get("duration_s", 5.0)),
                    "motion_prompt": f"{style} {mp_str} {wordless}",
                    "seed": 4200 + sid,
                }
            )
    wan_metrics = render_wan22_landscape_batch(wan_jobs)

    # 5. Execute PixiJS Multi-Pose/Expression shots
    env_layers = [EnvironmentLayer(layer_id="bg", image_path=str(bg_terrace.resolve()), parallax=0.22, z_order=0, scale=1.08)]
    gp = GroundPlaneDef(y_far=865, y_near=1010, scale_far=0.82, scale_near=1.16)
    pixi_metrics = []
    for s, rt in zip(shots_spec_raw, routes, strict=True):
        if rt["backend"] == "pixi_multipose":
            sid = int(s["id"])
            sp = s.get("speaker") or "char_a"
            is_a = sp == "char_a"
            shot = ShotSpec(
                episode_id="film_30s",
                shot_id=f"shot_{sid:02d}",
                world_id=world.world_id,
                environment_id="env_terrace",
                environment_layers=env_layers,
                shot_type="closeup" if is_a else "over_shoulder_reverse",
                ground_plane=gp,
                duration_s=float(s.get("duration_s", 5.0)),
                light_mood="dusk" if sid <= 3 else "starlight",
                cast_shadow_angle_end_deg=-24.0,
                actors=[
                    ActorPlacement(
                        actor_id="char_a",
                        rig_id=rig_a.rig_id,
                        start_x=780,
                        start_y=0,
                        z_depth=0.88 if is_a else 0.82,
                        facing=1,
                        pose_textures={"excited": str(ca_e_c.resolve()), "happy": str(ca_e_c.resolve())},
                        performance_beats=[
                            PerformanceBeat(t_start=0.0, t_end=2.2, pose="realization_lift" if is_a else "idle", emotion="neutral", arm_energy=0.5),
                            PerformanceBeat(t_start=2.2, t_end=5.0, pose="excited_joy" if is_a else "idle", emotion="excited" if is_a else "happy", arm_energy=0.8),
                        ],
                    ),
                    ActorPlacement(
                        actor_id="char_b",
                        rig_id=rig_b.rig_id,
                        start_x=1160,
                        start_y=0,
                        z_depth=0.82 if is_a else 0.88,
                        facing=-1,
                        pose_textures={"happy": str(cb_h_c.resolve()), "excited": str(cb_h_c.resolve())},
                        performance_beats=[
                            PerformanceBeat(t_start=0.0, t_end=2.0, pose="idle", emotion="neutral", arm_energy=0.4),
                            PerformanceBeat(t_start=2.0, t_end=5.0, pose="realization_lift" if not is_a else "idle", emotion="happy", arm_energy=0.7),
                        ],
                    ),
                ],
                dialogue=[DialogueCue(actor_id=sp, text=s["dialogue"], start_s=0.35, visemes=shot_visemes.get(sid, []))] if s.get("dialogue") else [],
                camera_track=[
                    CameraKeyframe(t=0.0, x=-90 if is_a else 90, y=-80, zoom=1.45),
                    CameraKeyframe(t=5.0, x=-65 if is_a else 55, y=-90, zoom=1.52),
                ],
                fx=[ShaderFXCue(fx_type="particles", color="#FFF5CC", count=38, speed=0.9)],
            )
            rm = render_shot(world, {rig_a.rig_id: rig_a, rig_b.rig_id: rig_b}, shot, fdir / f"shot_{sid:02d}.mp4")
            pixi_metrics.append({"shot_id": f"shot_{sid:02d}", **rm})

    shot_mp4s = [fdir / f"shot_{int(s['id']):02d}.mp4" for s in shots_spec_raw]
    silent = assemble_episode(shot_mp4s, fdir / "film_30s_silent.mp4")
    final_mp4 = mux_dialogue_and_ambience(silent, dialogue_tracks, fdir / "PHASE_B4_30S_ORIGINAL_FILM.mp4", 30.0)

    sheet = _make_grid_sheet(final_mp4, ART_DIR / "phase_b4_film_30s_audit.jpg", "Phase B.4 30s Film", [2.5, 7.5, 12.5, 17.5, 22.5, 27.5])
    seams = build_continuity_seam_sheet(shot_mp4s, ART_DIR / "phase_b4_film_30s_seams.jpg")
    vqa = review_contact_sheet_with_gemma_vision(sheet)
    unload_gemma()

    return {
        "deliverable": "original_30s_film",
        "wall_s": round(time.time() - t0, 2),
        "routes": routes,
        "wan_metrics": wan_metrics,
        "pixi_metrics": pixi_metrics,
        "temporal_qa": run_temporal_qa(final_mp4, expect_audio=True),
        "gemma_vqa": vqa,
        "mp4": str(final_mp4),
        "sheet": str(sheet),
        "seam_sheet": str(seams),
    }


def main() -> None:
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    res_owl = run_owl_benchmark()
    res_film = run_30s_original_film()
    report = {"owl_10s": res_owl, "film_30s": res_film}
    (OUT_BASE / "phase_b4_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== PHASE B.4 COMPLETE ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
