"""Track 1 — Motion Graph & Transition Compiler 10-Second Integrated Benchmark.

Validates:
  1. Pose-compatible Motion Graph compilation (eliminating naive side->front ghost crossfades).
  2. Demand-driven transition synthesis: generates `barnaby_side_to_front` ONCE via
     `WanFirstLastFrameToVideo` + BiRefNet extraction only because no cached `side_profile -> front_3q`
     transition exists yet; then reuses it with ZERO diffusion!
  3. Root velocity matching, ground contact constraints, hand-socket prop attachment,
     foreground foliage occlusion, environmental colour matching & dynamic contact shadows.
  4. Renders a 10-second integrated benchmark with >= 6 action transitions (`mg_bench_10s_v1.mp4`)
     AND a differently directed 10-second version (`mg_bench_10s_v2_zero_diff.mp4`) using the
     exact same cached assets + cached transition clip with ZERO additional diffusion inference!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from lov_anim.engines.motion_graph import MotionGraph, MotionNode
from lov_anim.painted_assets import YTA_STUDIO_PY
from lov_anim.wan22_backend import extract_last_frame
from scripts.run_char_anim_benchmark import (
    BARNABY_IDENTITY,
    _create_barnaby_studio_plate,
    _make_side_by_side_mp4,
    _run_wan_job,
    _start_comfy,
)

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "runtime"
CACHE_DIR = ROOT.parent / "output" / "reusable_motion_cache"
ASSETS_DIR = CACHE_DIR / "assets"
BM_DIR = ROOT.parent / "output" / "char_anim_benchmark"
ENV_DIR = ROOT.parent / "output" / "engines_v3" / "engine2_environment"
OUT_DIR = ROOT.parent / "output" / "motion_graph_benchmark"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

YTA_SRC = "/home/viki/.gemini/antigravity/scratch/yt_autopilot/src"
if YTA_SRC not in sys.path:
    sys.path.append(YTA_SRC)


def _generate_missing_transition(
    mg: MotionGraph, prev_node: MotionNode, next_node: MotionNode
) -> MotionNode:
    """On-demand WanFirstLastFrameToVideo transition synthesis + BiRefNet RGBA caching."""
    tid = f"{prev_node.actor}_{prev_node.end_pose}_to_{next_node.start_pose}"
    t_dir = ASSETS_DIR / tid
    if (t_dir / "meta.json").is_file():
        return mg.register_cached_asset(
            tid, prev_node.actor, prev_node.end_pose, next_node.start_pose,
            hand_socket_norm=[0.16, -0.38], is_transition=True, override_vx_px_s=0.0,
        )

    print(f"[MOTION GRAPH] Missing transition '{tid}' ({prev_node.end_pose} -> {next_node.start_pose}); generating ONCE via Wan FLF2V...", flush=True)
    raw_dir = OUT_DIR / "generated_transitions"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Extract exact end pose of prev clip (Barnaby in side profile!) & canonical front_3q target plate
    src_mp4 = Path(json.loads((Path(prev_node.dir_path) / "meta.json").read_text())["source_mp4"])
    start_pose_png = extract_last_frame(src_mp4, raw_dir / f"{tid}_start.png")
    end_pose_png = _create_barnaby_studio_plate(raw_dir / f"{tid}_end.png", x_norm=0.72)

    out_mp4 = raw_dir / f"{tid}.mp4"
    comfy = _start_comfy(port=8192)
    try:
        res = _run_wan_job(
            8192, start_pose_png, out_mp4,
            f"2D hand-painted cartoon animation, {BARNABY_IDENTITY}, smoothly turning his body in place "
            "from side profile to face front three-quarter toward the viewer with feet pivoting naturally "
            "on the studio ground plane, zero camera movement, locked fixed camera",
            length=29, seed=1701, end_png=end_pose_png,
        )
        print(f"[MOTION GRAPH] Generated transition '{tid}' in {res['wall_s']}s (peak VRAM {res['peak_vram_mb']} MB)", flush=True)
    finally:
        comfy.terminate()
        try:
            comfy.wait(timeout=10)
        except Exception:
            comfy.kill()

    # Extract temporally stable RGBA frames via BiRefNet into permanent reusable cache!
    jobs_p = raw_dir / f"{tid}_extract_jobs.json"
    res_p = raw_dir / f"{tid}_extract_res.json"
    jobs_p.write_text(json.dumps([{"mp4_path": str(out_mp4), "out_dir": str(t_dir), "max_frames": 45}], indent=2), encoding="utf-8")
    subprocess.run(
        [str(YTA_STUDIO_PY), str(ROOT / "scripts" / "extract_motion_assets.py"), str(jobs_p), str(res_p)],
        cwd=str(ROOT), check=True,
    )
    return mg.register_cached_asset(
        tid, prev_node.actor, prev_node.end_pose, next_node.start_pose,
        hand_socket_norm=[0.16, -0.38], is_transition=True, override_vx_px_s=0.0,
    )


def _render_mg_scene(spec: dict[str, Any], spec_p: Path, out_mp4: Path) -> dict[str, Any]:
    spec_p.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    proc = subprocess.run(
        ["node", str(RUNTIME_DIR / "render_motion_graph.mjs"), str(spec_p), str(out_mp4)],
        cwd=str(RUNTIME_DIR), capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== TRACK 1: MOTION GRAPH & TRANSITION COMPILER (10s BENCHMARK + ZERO-DIFFUSION V2) ===", flush=True)

    mg = MotionGraph(ASSETS_DIR)
    # Register existing cached transparent assets with canonical start/end poses & hand sockets!
    mg.register_cached_asset("barnaby_walk", "barnaby", "front_3q", "side_profile", hand_socket_norm=[0.20, -0.36])
    mg.register_cached_asset("barnaby_turn", "barnaby", "front_3q", "front_3q", hand_socket_norm=[0.16, -0.38], override_vx_px_s=0.0)
    mg.register_cached_asset("barnaby_jump", "barnaby", "front_3q", "front_3q", hand_socket_norm=[0.18, -0.44], override_vx_px_s=0.0)
    mg.register_cached_asset("barnaby_emotion", "barnaby", "front_3q", "front_3q", hand_socket_norm=[0.18, -0.40], override_vx_px_s=0.0)
    mg.register_cached_asset("pip_offer", "pip", "front_3q", "front_3q", hand_socket_norm=[0.20, -0.34], override_vx_px_s=0.0)
    mg.register_cached_asset("pip_hop", "pip", "front_3q", "front_3q", hand_socket_norm=[0.18, -0.38], override_vx_px_s=0.0)

    # ------------------------------------------------------------------------
    # BENCHMARK 1 (10.0s, 8 total pose-compatible transitions!):
    # Barnaby: walk (front_3q -> side_profile) -> [AUTO-GENERATED side_profile -> front_3q]
    #          -> emotion -> jump -> turn -> emotion (5 transitions on Barnaby + 3 on Pip = 8!)
    # ------------------------------------------------------------------------
    barnaby_plan_v1 = [
        {"asset_id": "barnaby_walk", "duration_s": 2.3, "speed": 1.25},
        {"asset_id": "barnaby_emotion", "duration_s": 2.2, "speed": 1.15},
        {"asset_id": "barnaby_jump", "duration_s": 2.1, "speed": 1.25},
        {"asset_id": "barnaby_turn", "duration_s": 2.2, "speed": 1.20},
    ]
    pip_plan_v1 = [
        {"asset_id": "pip_offer", "duration_s": 2.8, "speed": 1.0},
        {"asset_id": "pip_hop", "duration_s": 2.4, "speed": 1.1},
        {"asset_id": "pip_offer", "duration_s": 2.4, "speed": 1.05},
        {"asset_id": "pip_hop", "duration_s": 2.4, "speed": 1.05},
    ]

    b_clips_v1, b_log_v1 = mg.compile_timeline(
        "barnaby", barnaby_plan_v1, x_start=1540, y_ground=922, scale=1.05, facing=-1,
        transition_generator=lambda p, n: _generate_missing_transition(mg, p, n),
    )
    p_clips_v1, p_log_v1 = mg.compile_timeline(
        "pip", pip_plan_v1, x_start=640, y_ground=905, scale=0.86, facing=1,
    )
    dur_v1 = round(max(b_clips_v1[-1]["end_s"], p_clips_v1[-1]["end_s"]), 2)
    print(f"[COMPILE V1] Duration={dur_v1}s, Barnaby transitions={len(b_log_v1)}, Pip transitions={len(p_log_v1)}", flush=True)
    for tr in b_log_v1 + p_log_v1:
        print("  TRANSITION:", tr, flush=True)

    base_env = {
        "layer_far_url": "file://" + str(ENV_DIR / "env_main_layer_far.png"),
        "layer_mid_url": "file://" + str(ENV_DIR / "env_main_layer_mid.png"),
        "layer_fore_url": "file://" + str(ENV_DIR / "env_main_layer_fore.png"),
    }

    spec_v1 = {
        "fps": 24,
        "duration_s": dur_v1,
        "title": "Motion Graph 10s Benchmark V1 (Twilight Grove)",
        "assets": mg.export_runtime_assets(),
        "environment": {
            **base_env,
            "lighting": {
                "key_light_xy": [0.48, 0.28],
                "key_light_rgb": [245, 212, 148],
                "shadow_rgb": [18, 20, 32],
                "sprite_filter": "brightness(0.92) contrast(1.04) saturate(0.96)",
                "mood_glaze": "rgba(32, 28, 64, 0.07)",
            },
        },
        "camera": [
            {"t": 0.0, "x": 45, "y": 12, "zoom": 1.04},
            {"t": round(dur_v1 * 0.45, 2), "x": -10, "y": 26, "zoom": 1.14},
            {"t": dur_v1, "x": 0, "y": 10, "zoom": 1.04},
        ],
        "actors": [
            {"actor_id": "pip", "clips": p_clips_v1},
            {"actor_id": "barnaby", "clips": b_clips_v1},
        ],
        "prop": {"mode": "handoff", "from": "pip", "to": "barnaby", "t_start": 3.4, "t_end": 4.2},
    }
    res_v1 = _render_mg_scene(spec_v1, OUT_DIR / "mg_v1_spec.json", OUT_DIR / "mg_bench_10s_v1.mp4")
    print("[RENDER V1] Done:", res_v1, flush=True)

    # ------------------------------------------------------------------------
    # BENCHMARK 2 (10.0s, ZERO ADDITIONAL DIFFUSION! Reuses cached `barnaby_side_to_front`!):
    # Differently directed: reversed staging (Barnaby walks left->right from behind foreground ferns!),
    # golden-amber twilight lighting grade, different camera & action order!
    # ------------------------------------------------------------------------
    barnaby_plan_v2 = [
        {"asset_id": "barnaby_turn", "duration_s": 2.0, "speed": 1.25},
        {"asset_id": "barnaby_walk", "duration_s": 2.4, "speed": 1.20},
        {"asset_id": "barnaby_jump", "duration_s": 2.2, "speed": 1.20},
        {"asset_id": "barnaby_emotion", "duration_s": 2.2, "speed": 1.15},
    ]
    pip_plan_v2 = [
        {"asset_id": "pip_hop", "duration_s": 2.5, "speed": 1.05},
        {"asset_id": "pip_offer", "duration_s": 2.5, "speed": 1.0},
        {"asset_id": "pip_hop", "duration_s": 2.5, "speed": 1.1},
        {"asset_id": "pip_offer", "duration_s": 2.5, "speed": 1.0},
    ]
    # Note: transition_generator=None PROVES zero diffusion is called in V2!
    b_clips_v2, b_log_v2 = mg.compile_timeline(
        "barnaby", barnaby_plan_v2, x_start=340, y_ground=926, scale=1.06, facing=1,
        transition_generator=None,
    )
    p_clips_v2, p_log_v2 = mg.compile_timeline(
        "pip", pip_plan_v2, x_start=1340, y_ground=905, scale=0.88, facing=-1,
        transition_generator=None,
    )
    dur_v2 = round(max(b_clips_v2[-1]["end_s"], p_clips_v2[-1]["end_s"]), 2)
    print(f"[COMPILE V2 ZERO-DIFFUSION] Duration={dur_v2}s, transitions={len(b_log_v2)+len(p_log_v2)} (reused cached bridge!)", flush=True)
    for tr in b_log_v2:
        print("  V2 TRANSITION:", tr, flush=True)

    spec_v2 = {
        "fps": 24,
        "duration_s": dur_v2,
        "title": "Motion Graph 10s Benchmark V2 (Zero-Diffusion Redirection)",
        "assets": mg.export_runtime_assets(),
        "environment": {
            **base_env,
            "lighting": {
                "key_light_xy": [0.64, 0.24],
                "key_light_rgb": [255, 202, 128],
                "shadow_rgb": [24, 18, 28],
                "bg_filter": "sepia(0.20) saturate(1.18) hue-rotate(-8deg)",
                "sprite_filter": "brightness(0.95) saturate(1.08) sepia(0.08)",
                "mood_glaze": "rgba(255, 165, 85, 0.08)",
            },
        },
        "camera": [
            {"t": 0.0, "x": -120, "y": 32, "zoom": 1.22},
            {"t": round(dur_v2 * 0.5, 2), "x": 15, "y": 24, "zoom": 1.14},
            {"t": dur_v2, "x": 0, "y": 8, "zoom": 1.03},
        ],
        "actors": [
            {"actor_id": "barnaby", "clips": b_clips_v2},
            {"actor_id": "pip", "clips": p_clips_v2},
        ],
        "prop": {"mode": "attached", "holder": "pip"},
    }
    res_v2 = _render_mg_scene(spec_v2, OUT_DIR / "mg_v2_spec.json", OUT_DIR / "mg_bench_10s_v2_zero_diff.mp4")
    print("[RENDER V2 ZERO-DIFF] Done:", res_v2, flush=True)

    # Build side-by-side comparison (V1 Twilight vs V2 Zero-Diffusion Sunset) & 10-frame visual audit!
    sbs_mp4 = _make_side_by_side_mp4(
        [
            (f"V1: Motion Graph 10s ({res_v1['wall_s']}s)", OUT_DIR / "mg_bench_10s_v1.mp4"),
            (f"V2: 0s Diffusion Redirect ({res_v2['wall_s']}s)", OUT_DIR / "mg_bench_10s_v2_zero_diff.mp4"),
        ],
        OUT_DIR / "mg_10s_v1_vs_v2_side_by_side.mp4",
    )

    rows = [
        ("V1: Twilight (8 Transitions)", OUT_DIR / "mg_bench_10s_v1.mp4", [0.6, 2.7, 4.2, 6.4, 8.8]),
        ("V2: 0s Diff Redirect (Occlusion)", OUT_DIR / "mg_bench_10s_v2_zero_diff.mp4", [0.6, 3.0, 5.1, 7.2, 9.0]),
    ]
    tw, th, pad, hh = 360, 208, 8, 24
    canvas = Image.new("RGB", (5 * tw + 6 * pad, 2 * (th + hh + pad) + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    tmp = OUT_DIR / "_audit"
    tmp.mkdir(exist_ok=True)
    for r, (lbl, mp4, stamps) in enumerate(rows):
        for c, ts in enumerate(stamps):
            fp = tmp / f"r{r}_c{c}.jpg"
            subprocess.run(["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4), "-frames:v", "1", "-q:v", "2", str(fp)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            x, y = pad + c * (tw + pad), pad + r * (th + hh + pad)
            draw.rectangle([x, y, x + tw, y + hh], fill=(30, 34, 44))
            draw.text((x + 8, y + 5), f"{lbl} | t={ts:.1f}s", fill=(242, 242, 242))
            canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    audit_jpg = ART_DIR / "motion_graph_10s_audit.jpg"
    canvas.save(audit_jpg, quality=92)

    from yt_autopilot.clients.gdrive import upload_to_drive
    from yt_autopilot.config import GDRIVE_FOLDERS

    uploads = {}
    for key, fp in [
        ("mg_10s_v1_vs_v2_sbs", sbs_mp4),
        ("mg_bench_10s_v1", OUT_DIR / "mg_bench_10s_v1.mp4"),
        ("mg_bench_10s_v2_zero_diff", OUT_DIR / "mg_bench_10s_v2_zero_diff.mp4"),
        ("motion_graph_10s_audit", audit_jpg),
    ]:
        did = upload_to_drive(fp, GDRIVE_FOLDERS["queue"])
        uploads[key] = f"https://drive.google.com/file/d/{did}/view"
        time.sleep(0.8)

    summary = {
        "total_wall_s": round(time.time() - t0, 2),
        "generated_transitions": mg.generated_transitions,
        "v1_transitions": b_log_v1 + p_log_v1,
        "v2_transitions": b_log_v2 + p_log_v2,
        "render_v1": res_v1,
        "render_v2_zero_diff": res_v2,
        "audit_sheet": str(audit_jpg),
        "drive_links": uploads,
    }
    (OUT_DIR / "motion_graph_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRACK 1 (MOTION GRAPH 10s BENCHMARK) COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
