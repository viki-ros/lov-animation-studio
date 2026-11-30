"""LOV Studio — Reusable Animation Asset & Seamless Composition Benchmark.

Validates reproducing Wan 2.2 Direct I2V character animation quality using independently generated,
transparent, temporally stable cached motion assets assembled through a deterministic runtime:
  1. Temporally stable character extraction (BiRefNet + 3-frame alpha filter + edge decontamination)
  2. Seamless transitions between independently generated actions (foot-anchor crossfade)
  3. Precise character positioning & movement timing
  4. Multi-character composition & object interaction (Pip + Barnaby + glowing lantern)
  5. Second differently directed scene (Scene B) rendered from the EXACT SAME cached assets with
     ZERO additional diffusion inference!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from lov_anim.painted_assets import YTA_STUDIO_PY
from scripts.run_char_anim_benchmark import (
    _make_comparison_sheet,
    _make_side_by_side_mp4,
    _run_wan_job,
    _start_comfy,
)

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "runtime"
BM_DIR = ROOT.parent / "output" / "char_anim_benchmark"
WAN_CTRL_DIR = ROOT.parent / "output" / "wan_control_benchmark"
ENV_DIR = ROOT.parent / "output" / "engines_v3" / "engine2_environment"
OUT_DIR = ROOT.parent / "output" / "reusable_motion_cache"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

PIP_RGBA = Path("/home/viki/.gemini/antigravity/scratch/output/engines_v3/engine1_characters/char_a_canonical.png")

YTA_SRC = "/home/viki/.gemini/antigravity/scratch/yt_autopilot/src"
if YTA_SRC not in sys.path:
    sys.path.append(YTA_SRC)

PIP_STUDIO_IDENTITY = (
    "Charming 2D hand-painted gouache cartoon fairy sprite wearing a chunky knit teal turtleneck sweater "
    "with large translucent glowing golden moth wings, warm rosy cheeks, warm ink outlines, "
    "plain solid warm cream studio background with a flat light beige ground plane and soft ground shadow, "
    "fixed locked-off static camera, full body head to feet clearly visible"
)


def _create_pip_studio_plate(out_png: Path, w: int = 832, h: int = 480) -> Path:
    bg = Image.new("RGBA", (w, h), (242, 238, 229, 255))
    draw = ImageDraw.Draw(bg)
    ground_y = int(h * 0.72)
    draw.rectangle([0, ground_y, w, h], fill=(224, 217, 204, 255))
    draw.line([(0, ground_y), (w, ground_y)], fill=(196, 188, 174, 255), width=2)

    ch = Image.open(PIP_RGBA).convert("RGBA")
    ch_h = int(h * 0.66)
    ch = ch.resize((ch_h, ch_h), Image.Resampling.LANCZOS)
    cx, fy = int(w * 0.50), int(h * 0.87)
    draw.ellipse([cx - int(ch_h * 0.18), fy - int(ch_h * 0.04), cx + int(ch_h * 0.18), fy + int(ch_h * 0.04)], fill=(182, 174, 160, 170))
    bg.alpha_composite(ch, (cx - ch_h // 2, fy - int(ch_h * 0.94)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    bg.convert("RGB").save(out_png)
    return out_png


def _render_cached_scene(spec: dict[str, Any], spec_path: Path, out_mp4: Path) -> dict[str, Any]:
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    proc = subprocess.run(
        ["node", str(RUNTIME_DIR / "render_cached_scene.mjs"), str(spec_path), str(out_mp4)],
        cwd=str(RUNTIME_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_dir = OUT_DIR / "raw_studio_clips"
    assets_dir = OUT_DIR / "assets"
    raw_dir.mkdir(exist_ok=True)
    assets_dir.mkdir(exist_ok=True)

    print("\n=== LOV STUDIO: REUSABLE ANIMATION ASSET & SEAMLESS COMPOSITION BENCHMARK ===", flush=True)

    # 1. Generate 2 cached Pip studio clips ONCE (reusing all 4 existing Barnaby studio clips!)
    pip_plate = _create_pip_studio_plate(raw_dir / "plate_pip_studio.png")
    pip_offer_mp4 = raw_dir / "pip_flutter_offer.mp4"
    pip_hop_mp4 = raw_dir / "pip_joy_hop.mp4"

    pip_gen_metrics: dict[str, Any] = {}
    if not (pip_offer_mp4.is_file() and pip_hop_mp4.is_file()):
        comfy_proc = _start_comfy(port=8192)
        try:
            print("[CACHE BUILD] Generating Pip studio action 1 (flutter & offer)...", flush=True)
            pip_gen_metrics["pip_flutter_offer"] = _run_wan_job(
                8192, pip_plate, pip_offer_mp4,
                f"2D hand-painted cartoon animation, {PIP_STUDIO_IDENTITY}, the fairy sprite gently flutters her "
                "luminous golden moth wings, leans slightly forward extending both hands warmly in a friendly offering "
                "gesture with a bright smile, then settles softly back with gentle wingbeats, locked-off fixed static camera",
                length=57, seed=1501,
            )
            print("[CACHE BUILD] Generating Pip studio action 2 (joyful hop & cheer)...", flush=True)
            pip_gen_metrics["pip_joy_hop"] = _run_wan_job(
                8192, pip_plate, pip_hop_mp4,
                f"2D hand-painted cartoon animation, {PIP_STUDIO_IDENTITY}, the fairy sprite crouches slightly and "
                "flutters her golden wings rapidly to perform a joyful little celebratory hop into the air with arms raised "
                "and beaming smile, then lands softly back on the studio ground plane, locked-off fixed static camera",
                length=57, seed=1502,
            )
        finally:
            comfy_proc.terminate()
            try:
                comfy_proc.wait(timeout=10)
            except Exception:
                comfy_proc.kill()
    else:
        print("[CACHE BUILD] Reusing existing Pip studio clips", flush=True)

    # 2. Extract temporally stable transparent RGBA motion assets via BiRefNet (4 Barnaby + 2 Pip!)
    extract_jobs = [
        {"mp4_path": str(BM_DIR / "walk_C_wan_direct.mp4"), "out_dir": str(assets_dir / "barnaby_walk"), "max_frames": 84},
        {"mp4_path": str(BM_DIR / "02_turn_C.mp4"), "out_dir": str(assets_dir / "barnaby_turn"), "max_frames": 84},
        {"mp4_path": str(BM_DIR / "03_jump_C.mp4"), "out_dir": str(assets_dir / "barnaby_jump"), "max_frames": 84},
        {"mp4_path": str(BM_DIR / "05_emotion_C.mp4"), "out_dir": str(assets_dir / "barnaby_emotion"), "max_frames": 84},
        {"mp4_path": str(pip_offer_mp4), "out_dir": str(assets_dir / "pip_offer"), "max_frames": 84},
        {"mp4_path": str(pip_hop_mp4), "out_dir": str(assets_dir / "pip_hop"), "max_frames": 84},
    ]
    jobs_p = OUT_DIR / "extract_jobs.json"
    res_p = OUT_DIR / "extract_results.json"
    jobs_p.write_text(json.dumps(extract_jobs, indent=2), encoding="utf-8")
    print("[EXTRACT] Running temporally stable BiRefNet RGBA extraction for 6 motion assets...", flush=True)
    t_ex0 = time.time()
    subprocess.run(
        [str(YTA_STUDIO_PY), str(ROOT / "scripts" / "extract_motion_assets.py"), str(jobs_p), str(res_p)],
        cwd=str(ROOT), check=True,
    )
    extract_s = round(time.time() - t_ex0, 2)
    extract_metas = json.loads(res_p.read_text(encoding="utf-8"))

    # Load all cached asset metadata for deterministic runtime
    assets_map: dict[str, Any] = {}
    for m in extract_metas:
        aid = m["asset_id"]
        assets_map[aid] = {
            "dir_url": "file://" + str(assets_dir / aid),
            "fps": m["fps"],
            "num_frames": m["num_frames"],
            "frames": m["frames"],
        }

    base_env = {
        "layer_far_url": "file://" + str(ENV_DIR / "env_main_layer_far.png"),
        "layer_mid_url": "file://" + str(ENV_DIR / "env_main_layer_mid.png"),
        "layer_fore_url": "file://" + str(ENV_DIR / "env_main_layer_fore.png"),
    }

    # ------------------------------------------------------------------------
    # 3. SCENE A — Cached Asset Composition (Multi-Char + Handoff + Action Transition)
    #    ZERO diffusion at render time!
    # ------------------------------------------------------------------------
    scene_a = {
        "fps": 24,
        "duration_s": 6.0,
        "title": "Scene A — Cached Asset Composition (Zero Diffusion Render)",
        "assets": assets_map,
        "environment": {
            **base_env,
            "lighting": {
                "key_light_xy": [0.48, 0.28],
                "key_light_rgb": [245, 212, 148],
                "shadow_rgb": [18, 20, 32],
                "sprite_filter": "brightness(0.93) contrast(1.04) saturate(0.98)",
                "mood_glaze": "rgba(38, 32, 68, 0.06)",
            },
        },
        "camera": [
            {"t": 0.0, "x": -35, "y": 10, "zoom": 1.04},
            {"t": 3.0, "x": 10, "y": 24, "zoom": 1.12},
            {"t": 6.0, "x": 20, "y": 20, "zoom": 1.08},
        ],
        "actors": [
            {
                "actor_id": "pip",
                "clips": [
                    {"asset_id": "pip_offer", "start_s": 0.0, "end_s": 3.4, "x_start": 690, "x_end": 760, "y_ground": 905, "scale": 0.86, "facing": 1, "speed": 1.0, "crossfade_s": 0.28},
                    {"asset_id": "pip_hop", "start_s": 3.4, "end_s": 6.0, "x_start": 760, "x_end": 750, "y_ground": 905, "scale": 0.86, "facing": 1, "speed": 1.0, "crossfade_s": 0.28},
                ],
            },
            {
                "actor_id": "barnaby",
                "clips": [
                    {"asset_id": "barnaby_walk", "start_s": 0.0, "end_s": 2.6, "x_start": 1460, "x_end": 1135, "y_ground": 920, "scale": 1.05, "facing": -1, "speed": 1.15, "crossfade_s": 0.30},
                    {"asset_id": "barnaby_emotion", "start_s": 2.6, "end_s": 6.0, "x_start": 1135, "x_end": 1125, "y_ground": 920, "scale": 1.05, "facing": -1, "speed": 1.0, "crossfade_s": 0.30},
                ],
            },
        ],
        "prop": {"mode": "handoff", "from": "pip", "to": "barnaby", "t_start": 2.5, "t_end": 3.3},
    }
    print("\n[SCENE A] Rendering deterministic cached-asset Scene A (0.0s diffusion!)...", flush=True)
    res_scene_a = _render_cached_scene(scene_a, OUT_DIR / "sceneA_spec.json", OUT_DIR / "sceneA_cached_composition.mp4")
    print("[SCENE A] Done:", res_scene_a, flush=True)

    # ------------------------------------------------------------------------
    # 4. SCENE B — Differently Directed Scene from EXACT SAME Cached Assets!
    #    ZERO additional diffusion inference (0.0s GPU diffusion)!
    # ------------------------------------------------------------------------
    scene_b = {
        "fps": 24,
        "duration_s": 6.5,
        "title": "Scene B — Zero-Diffusion Redirection (Same Cached Assets)",
        "assets": assets_map,
        "environment": {
            **base_env,
            "lighting": {
                "key_light_xy": [0.62, 0.24],
                "key_light_rgb": [255, 198, 124],
                "shadow_rgb": [24, 18, 30],
                "bg_filter": "sepia(0.18) saturate(1.18) hue-rotate(-8deg)",
                "sprite_filter": "brightness(0.95) saturate(1.06) sepia(0.08)",
                "mood_glaze": "rgba(255, 165, 85, 0.08)",
            },
        },
        "camera": [
            {"t": 0.0, "x": -110, "y": 40, "zoom": 1.28},
            {"t": 3.2, "x": 15, "y": 32, "zoom": 1.18},
            {"t": 6.5, "x": 0, "y": 8, "zoom": 1.03},
        ],
        "actors": [
            {
                "actor_id": "barnaby",
                "clips": [
                    {"asset_id": "barnaby_turn", "start_s": 0.0, "end_s": 2.6, "x_start": 740, "x_end": 760, "y_ground": 920, "scale": 1.06, "facing": 1, "speed": 1.15, "crossfade_s": 0.28},
                    {"asset_id": "barnaby_jump", "start_s": 2.6, "end_s": 6.5, "x_start": 760, "x_end": 820, "y_ground": 920, "scale": 1.06, "facing": 1, "speed": 0.92, "crossfade_s": 0.28},
                ],
            },
            {
                "actor_id": "pip",
                "clips": [
                    {"asset_id": "pip_hop", "start_s": 0.0, "end_s": 3.2, "x_start": 1240, "x_end": 1160, "y_ground": 905, "scale": 0.88, "facing": -1, "speed": 1.0, "crossfade_s": 0.28},
                    {"asset_id": "pip_offer", "start_s": 3.2, "end_s": 6.5, "x_start": 1160, "x_end": 1130, "y_ground": 905, "scale": 0.88, "facing": -1, "speed": 1.0, "crossfade_s": 0.28},
                ],
            },
        ],
        "prop": {"mode": "none"},
    }
    print("[SCENE B] Rendering differently directed Scene B (0.0s additional diffusion!)...", flush=True)
    res_scene_b = _render_cached_scene(scene_b, OUT_DIR / "sceneB_spec.json", OUT_DIR / "sceneB_zero_diffusion_redirection.mp4")
    print("[SCENE B] Done:", res_scene_b, flush=True)

    # 5. Side-by-Side Comparison (Direct Wan Scene vs Cached Asset Scene A) + 15-Frame Audit Sheet
    direct_wan_mp4 = WAN_CTRL_DIR / "test2_two_char_handoff.mp4"
    sbs_mp4 = _make_side_by_side_mp4(
        [
            ("Direct Wan 2.2 Scene (114.7s GPU)", direct_wan_mp4),
            (f"Cached Assets Scene A ({res_scene_a['wall_s']}s, 0MB GPU)", OUT_DIR / "sceneA_cached_composition.mp4"),
        ],
        OUT_DIR / "comparison_direct_wan_vs_cached.mp4",
    )

    # Build 15-frame visual audit sheet (5 frames x 3 rows: Direct Wan, Cached Scene A, Zero-Diffusion Scene B)
    rows = [
        ("Direct Wan 2.2 Scene", direct_wan_mp4, [0.2, 1.0, 1.8, 2.6, 3.5]),
        ("Cached Scene A (Handoff)", OUT_DIR / "sceneA_cached_composition.mp4", [0.4, 1.6, 2.7, 3.8, 5.2]),
        ("Scene B (0s Diffusion!)", OUT_DIR / "sceneB_zero_diffusion_redirection.mp4", [0.5, 1.8, 3.2, 4.6, 5.8]),
    ]
    tw, th, pad, hh = 360, 208, 8, 24
    canvas = Image.new("RGB", (5 * tw + 6 * pad, 3 * (th + hh + pad) + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    tmp = OUT_DIR / "_audit_frames"
    tmp.mkdir(exist_ok=True)
    for r, (lbl, mp4, stamps) in enumerate(rows):
        for c, ts in enumerate(stamps):
            fp = tmp / f"r{r}_c{c}.jpg"
            subprocess.run(["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4), "-frames:v", "1", "-q:v", "2", str(fp)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            x, y = pad + c * (tw + pad), pad + r * (th + hh + pad)
            draw.rectangle([x, y, x + tw, y + hh], fill=(30, 34, 44))
            draw.text((x + 8, y + 5), f"{lbl} | t={ts:.1f}s", fill=(242, 242, 242))
            canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    audit_jpg = ART_DIR / "reusable_asset_benchmark_audit.jpg"
    canvas.save(audit_jpg, quality=92)

    # 6. Upload all deliverables to Google Drive
    from yt_autopilot.clients.gdrive import upload_to_drive
    from yt_autopilot.config import GDRIVE_FOLDERS

    uploads: dict[str, str] = {}
    for key, fpath in [
        ("comparison_direct_wan_vs_cached", sbs_mp4),
        ("sceneA_cached_composition", OUT_DIR / "sceneA_cached_composition.mp4"),
        ("sceneB_zero_diffusion_redirection", OUT_DIR / "sceneB_zero_diffusion_redirection.mp4"),
        ("reusable_asset_audit_sheet", audit_jpg),
    ]:
        did = upload_to_drive(fpath, GDRIVE_FOLDERS["queue"])
        uploads[key] = f"https://drive.google.com/file/d/{did}/view"
        time.sleep(0.8)

    summary = {
        "total_wall_s": round(time.time() - t0, 2),
        "pip_cache_gen": pip_gen_metrics,
        "birefnet_extract_all_6_s": extract_s,
        "extracted_assets": [
            {"id": m["asset_id"], "frames": m["num_frames"], "wall_s": m["extract_wall_s"], "alpha_delta": m["mean_temporal_alpha_delta"]}
            for m in extract_metas
        ],
        "scene_a_render": res_scene_a,
        "scene_b_render_zero_diffusion": res_scene_b,
        "audit_sheet": str(audit_jpg),
        "drive_links": uploads,
    }
    (OUT_DIR / "reusable_asset_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== REUSABLE ANIMATION ASSET BENCHMARK COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
