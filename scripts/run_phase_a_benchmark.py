"""Phase A Validation Runner for LOV Animation Studio.

1. Zero-Touch 3-Genre Generalization Test:
   Gemma 4 26B independently designs WorldSpec + AssetSpec -> RigCompiler compiles RigSpec ->
   PixiJS v8 renders animated shots for 3 completely unrelated genres:
     - Sci-Fi Robot
     - Underwater Creature
     - Historical Character
2. 35-Second, 6-Capability Benchmark:
   - Shot 1 (5s): Cinematic environment reveal (parallax + camera zoom)
   - Shot 2 (5s): Character walking and turning (12fps walk + facing flip)
   - Shot 3 (8s): Emotional dialogue and lip sync (Preston Blair A-H+X visemes)
   - Shot 4 (5s): Character interacting with an object (prop pickup)
   - Shot 5 (5s): Dynamic lighting and moving shadows (dramatic mood + moving lantern light)
   - Shot 6 (7s): Complex particles and camera motion (70 particles + wide pull-out)
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from lov_anim.director import create_world_and_character_with_gemma, unload_gemma
from lov_anim.renderer import assemble_episode, render_shot
from lov_anim.schemas import (
    ActorPlacement,
    CameraKeyframe,
    DialogueCue,
    PointLightDef,
    ShaderFXCue,
    ShotSpec,
    VisemeCue,
)
from lov_anim.store import StudioStore

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "phase_a"


def _synthetic_visemes(start_s: float, dur_s: float) -> list[VisemeCue]:
    seq = ["A", "D", "E", "B", "C", "F", "D", "H", "X"]
    cues: list[VisemeCue] = []
    t = start_s
    idx = 0
    while t < start_s + dur_s - 0.12:
        nxt = min(start_s + dur_s, t + 0.14)
        cues.append(VisemeCue(start_s=round(t, 2), end_s=round(nxt, 2), viseme=seq[idx % len(seq)]))  # type: ignore[arg-type]
        t = nxt
        idx += 1
    return cues


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = StudioStore(OUT_DIR / "studio.db")

    # 1. Mode 1 (Asset Creation): Gemma 4 26B generates 3 completely unrelated worlds + characters!
    concepts = [
        ("world_scifi", "char_robot", "A charming retro-futuristic sci-fi explorer robot with a domed visor, glowing chest core, articulated limbs, and swaying antenna on a neon-twilight planet"),
        ("world_ocean", "char_creature", "A whimsical bioluminescent underwater octopus-sprite explorer with expressive eyes, glowing lure, and flowing deformable fins in a deep teal coral reef"),
        ("world_history", "char_warrior", "A stylized storybook ancient South Indian Chola maritime navigator wearing a royal draped cloak, turban ornament, and holding a brass astrolabe at a harbour"),
    ]

    created = []
    t_gen_start = time.time()
    for wid, aid, concept in concepts:
        t0 = time.time()
        print(f"[GEMMA ASSET CREATION] Designing {aid} ({wid})...", flush=True)
        world, asset, rig = create_world_and_character_with_gemma(concept, wid, aid)
        store.save_world(world)
        store.save_asset(asset)
        store.save_rig(rig)
        print(
            f"  -> OK in {time.time() - t0:.1f}s | parts={len(asset.parts)} | bones={len(rig.bones)} | meshes={len(rig.mesh_bindings)}",
            flush=True,
        )
        created.append((world, asset, rig))
    total_gemma_s = round(time.time() - t_gen_start, 2)
    unload_gemma()

    # 2. Zero-Touch 3-Genre Generalization Renders (4s showcase per character)
    gen_mp4s: list[Path] = []
    gen_metrics = []
    for world, _asset, rig in created:
        shot = ShotSpec(
            episode_id="zero_touch_3genre",
            shot_id=f"gen_{world.world_id}",
            world_id=world.world_id,
            environment_id=f"env_{world.world_id}",
            duration_s=4.0,
            light_mood="default",
            point_lights=[
                PointLightDef(light_id="key", x=960, y=540, color=world.palette.accent, radius=420, intensity=0.9, flicker=0.2, attach_to_actor="a1")
            ],
            actors=[
                ActorPlacement(
                    actor_id="a1",
                    rig_id=rig.rig_id,
                    start_x=640,
                    start_y=700,
                    end_x=1180,
                    end_y=700,
                    scale=1.15,
                    facing=1,
                    flip_at_t=2.4,
                    motion_id="walk",
                )
            ],
            camera_track=[
                CameraKeyframe(t=0.0, x=-90, y=0, zoom=1.02),
                CameraKeyframe(t=4.0, x=90, y=-15, zoom=1.14),
            ],
            fx=[ShaderFXCue(fx_type="particles", color=world.palette.highlight, count=42, speed=1.1)],
        )
        mp4 = OUT_DIR / f"gen_{world.world_id}.mp4"
        m = render_shot(world, {rig.rig_id: rig}, shot, mp4, store=store)
        gen_mp4s.append(mp4)
        gen_metrics.append({"world": world.world_id, **m})
        print(f"[GEN RENDER] {world.world_id} -> {m['effective_fps']} fps ({m['wall_s']}s)", flush=True)

    assemble_episode(gen_mp4s, OUT_DIR / "ZERO_TOUCH_3GENRE_SHOWCASE.mp4")

    # 3. 35-Second, 6-Capability Benchmark using the first Gemma-created world & rig
    world0, _asset0, rig0 = created[0]
    bench_shots = [
        # Test 1: Cinematic environment reveal (5s)
        ShotSpec(
            episode_id="phase_a_35s",
            shot_id="01_env_reveal",
            world_id=world0.world_id,
            environment_id="env_main",
            duration_s=5.0,
            light_mood="default",
            point_lights=[PointLightDef(light_id="sun", x=1400, y=320, color=world0.palette.accent, radius=560, intensity=1.1)],
            camera_track=[
                CameraKeyframe(t=0.0, x=-240, y=-40, zoom=1.25),
                CameraKeyframe(t=5.0, x=140, y=10, zoom=1.0),
            ],
            fx=[ShaderFXCue(fx_type="particles", color=world0.palette.highlight, count=40, speed=0.8)],
        ),
        # Test 2: Character walking and turning (5s)
        ShotSpec(
            episode_id="phase_a_35s",
            shot_id="02_walk_turn",
            world_id=world0.world_id,
            environment_id="env_main",
            duration_s=5.0,
            actors=[
                ActorPlacement(
                    actor_id="hero",
                    rig_id=rig0.rig_id,
                    start_x=520,
                    start_y=700,
                    end_x=1320,
                    end_y=700,
                    scale=1.15,
                    facing=1,
                    flip_at_t=3.0,
                    motion_id="walk",
                )
            ],
            camera_track=[CameraKeyframe(t=0.0, x=-120, y=0, zoom=1.05), CameraKeyframe(t=5.0, x=120, y=0, zoom=1.08)],
        ),
        # Test 3: Emotional dialogue and lip sync (8s)
        ShotSpec(
            episode_id="phase_a_35s",
            shot_id="03_dialogue_lipsync",
            world_id=world0.world_id,
            environment_id="env_main",
            duration_s=8.0,
            actors=[
                ActorPlacement(
                    actor_id="hero",
                    rig_id=rig0.rig_id,
                    start_x=960,
                    start_y=720,
                    scale=1.55,
                    facing=1,
                    motion_id="idle",
                    expression="curious",
                )
            ],
            dialogue=[
                DialogueCue(
                    actor_id="hero",
                    text="Every world begins with a single spark of light and a single step forward.",
                    start_s=0.4,
                    visemes=_synthetic_visemes(0.4, 7.2),
                )
            ],
            camera_track=[CameraKeyframe(t=0.0, x=0, y=-40, zoom=1.12), CameraKeyframe(t=8.0, x=0, y=-60, zoom=1.22)],
        ),
        # Test 4: Character interacting with an object (5s)
        ShotSpec(
            episode_id="phase_a_35s",
            shot_id="04_object_interact",
            world_id=world0.world_id,
            environment_id="env_main",
            duration_s=5.0,
            props=[{"prop_id": "orb", "x": 1060, "y": 760, "color": world0.palette.accent}],
            actors=[
                ActorPlacement(
                    actor_id="hero",
                    rig_id=rig0.rig_id,
                    start_x=880,
                    start_y=700,
                    scale=1.2,
                    facing=1,
                    motion_id="interact",
                    interact_prop_id="orb",
                    interact_at_t=1.6,
                )
            ],
            camera_track=[CameraKeyframe(t=0.0, x=0, y=0, zoom=1.08), CameraKeyframe(t=5.0, x=40, y=-20, zoom=1.18)],
        ),
        # Test 5: Dynamic lighting and moving shadows (5s)
        ShotSpec(
            episode_id="phase_a_35s",
            shot_id="05_dynamic_lighting",
            world_id=world0.world_id,
            environment_id="env_main",
            duration_s=5.0,
            light_mood="dramatic",
            point_lights=[
                PointLightDef(light_id="lantern", x=800, y=640, color=world0.palette.accent, radius=480, intensity=1.35, flicker=0.35, attach_to_actor="hero")
            ],
            actors=[
                ActorPlacement(
                    actor_id="hero",
                    rig_id=rig0.rig_id,
                    start_x=640,
                    start_y=700,
                    end_x=1260,
                    end_y=700,
                    scale=1.2,
                    facing=1,
                    motion_id="walk",
                )
            ],
            camera_track=[CameraKeyframe(t=0.0, x=-60, y=0, zoom=1.05), CameraKeyframe(t=5.0, x=80, y=0, zoom=1.1)],
        ),
        # Test 6: Complex particles and camera motion (7s)
        ShotSpec(
            episode_id="phase_a_35s",
            shot_id="06_particles_camera",
            world_id=world0.world_id,
            environment_id="env_main",
            duration_s=7.0,
            light_mood="dramatic",
            point_lights=[
                PointLightDef(light_id="core", x=960, y=620, color=world0.palette.highlight, radius=620, intensity=1.25, flicker=0.25)
            ],
            actors=[
                ActorPlacement(actor_id="hero", rig_id=rig0.rig_id, start_x=960, start_y=700, scale=1.15, facing=1, motion_id="idle")
            ],
            camera_track=[
                CameraKeyframe(t=0.0, x=0, y=-40, zoom=1.35),
                CameraKeyframe(t=3.5, x=90, y=-10, zoom=1.12),
                CameraKeyframe(t=7.0, x=-40, y=10, zoom=0.95),
            ],
            fx=[ShaderFXCue(fx_type="particles", color=world0.palette.highlight, count=90, speed=1.4)],
        ),
    ]

    bench_mp4s: list[Path] = []
    bench_metrics = []
    for sh in bench_shots:
        mp4 = OUT_DIR / f"bench_{sh.shot_id}.mp4"
        m = render_shot(world0, {rig0.rig_id: rig0}, sh, mp4, store=store)
        bench_mp4s.append(mp4)
        bench_metrics.append({"shot_id": sh.shot_id, **m})
        print(f"[BENCH 35S] {sh.shot_id} -> {m['effective_fps']} fps ({m['wall_s']}s)", flush=True)

    final_35s = assemble_episode(bench_mp4s, OUT_DIR / "PHASE_A_35S_BENCHMARK.mp4")

    report = {
        "gemma_3genre_asset_gen_s": total_gemma_s,
        "zero_touch_3genre": gen_metrics,
        "benchmark_35s": bench_metrics,
        "outputs": {
            "zero_touch_mp4": str(OUT_DIR / "ZERO_TOUCH_3GENRE_SHOWCASE.mp4"),
            "benchmark_35s_mp4": str(final_35s),
        },
    }
    (OUT_DIR / "phase_a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== PHASE A COMPLETE ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
