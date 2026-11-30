"""Controlled P0 comparison. Reads the frozen V1 scene; never overwrites its cache/video."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from lov_anim.director import unload_gemma
from lov_anim.motion_assets import prepare_cadence

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "output" / "motion_jitter_p0"
BASELINE = ROOT.parent / "output" / "motion_graph_benchmark"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare() -> tuple[dict, list[dict]]:
    scene = json.loads((BASELINE / "mg_v1_spec.json").read_text())
    jobs = {}
    for actor in scene["actors"]:
        for clip in actor["clips"]:
            aid, speed = clip["asset_id"], clip.get("speed", 1)
            variant = f"{aid}__speed_{speed:g}"
            asset = scene["assets"][aid]
            meta = json.loads((Path(asset["dir_url"][7:]) / "meta.json").read_text())
            duration = clip["end_s"] - clip["start_s"]
            moving = abs(clip["x_end"] - clip["x_start"]) > 1
            job = {
                "actor": actor["actor_id"],
                "original_asset": aid,
                "source_mp4": meta["source_mp4"],
                "mp4_path": str(OUTPUT / "prepared" / f"{variant}.mkv"),
                "out_dir": str(OUTPUT / "assets" / variant),
                "native_fps": 16,
                "playback_speed": speed,
                "duration_s": duration,
                "root_mode": "walk" if moving else "in_place" if clip.get("is_transition") else "stationary",
                "prepared_cadence": True,
            }
            if variant in jobs:
                job["duration_s"] = max(duration, jobs[variant]["duration_s"])
            jobs[variant] = job
            clip["asset_id"] = variant
    for job in jobs.values():
        output = Path(job["mp4_path"])
        receipt = output.with_suffix(".receipt.json")
        signature = {
            "source_sha256": digest(Path(job["source_mp4"])),
            "speed": job["playback_speed"],
            "duration_s": job["duration_s"],
            "target_fps": scene["fps"],
            "native_fps": 16,
            "preparer_sha256": digest(ROOT / "src/lov_anim/motion_assets.py"),
        }
        if not output.exists() or not receipt.exists() or json.loads(receipt.read_text()) != signature:
            print(
                f"[CADENCE] {output.stem}: native16 -> exact speed {job['playback_speed']} -> optical-flow24",
                flush=True,
            )
            prepare_cadence(
                Path(job["source_mp4"]),
                output,
                speed=job["playback_speed"],
                fps=scene["fps"],
                duration_s=job["duration_s"],
            )
            receipt.write_text(json.dumps(signature, indent=2))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "extract_jobs.json").write_text(json.dumps(list(jobs.values()), indent=2))
    (OUTPUT / "candidate_plan.json").write_text(json.dumps(scene, indent=2))
    return scene, list(jobs.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    scene, jobs = prepare()
    if args.prepare_only:
        return
    if not args.skip_extract:
        from lov_anim.painted_assets import YTA_STUDIO_PY

        unload_gemma()
        subprocess.run(
            [
                str(YTA_STUDIO_PY),
                str(ROOT / "scripts/extract_motion_assets.py"),
                str(OUTPUT / "extract_jobs.json"),
                str(OUTPUT / "extract_results.json"),
            ],
            cwd=ROOT,
            check=True,
        )
    from lov_anim.engines.motion_graph import MotionGraph

    graph = MotionGraph(OUTPUT / "assets")
    old_scene = json.loads((BASELINE / "mg_v1_spec.json").read_text())
    for job in jobs:
        variant = Path(job["out_dir"]).name
        old = old_scene["assets"][job["original_asset"]]
        graph.register_cached_asset(
            variant,
            job["actor"],
            old["start_pose"],
            old["end_pose"],
            hand_socket_norm=old["hand_socket_norm"],
            is_transition=job["root_mode"] == "in_place",
        )
    for actor in scene["actors"]:
        old_clips = actor["clips"]
        x = old_clips[0]["x_start"]
        for clip in old_clips:
            node = graph.nodes[clip["asset_id"]]
            graph.apply_tracked_root(clip, node, x)
            x = clip["x_end"]
    scene["assets"] = graph.export_runtime_assets()
    scene["title"] = "P0 candidate: fixed registration, optical-flow cadence, tracked root"
    spec = OUTPUT / "candidate_scene.json"
    spec.write_text(json.dumps(scene, indent=2))
    after = OUTPUT / "mg_bench_10s_jitter_candidate.mp4"
    subprocess.run(
        ["node", "render_motion_graph.mjs", str(spec), str(after)], cwd=ROOT / "runtime", check=True
    )
    comparison = OUTPUT / "jitter_fix_before_vs_after.mp4"
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    filters = (
        f"[0:v]scale=960:540,drawtext=fontfile={font}:text='BEFORE - existing V1':x=20:y=20:"
        "fontsize=25:fontcolor=white:box=1:boxcolor=black@0.7[a];"
        f"[1:v]scale=960:540,drawtext=fontfile={font}:text='AFTER - P0 candidate - review required':x=20:y=20:"
        "fontsize=23:fontcolor=white:box=1:boxcolor=black@0.7[b];[a][b]hstack=inputs=2[v]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(BASELINE / "mg_bench_10s_v1.mp4"),
            "-i",
            str(after),
            "-filter_complex",
            filters,
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-t",
            str(scene["duration_s"]),
            str(comparison),
        ],
        check=True,
    )
    report = {
        "human_approved": False,
        "status": "awaiting_human_visual_review",
        "baseline": str(BASELINE / "mg_bench_10s_v1.mp4"),
        "baseline_sha256": digest(BASELINE / "mg_bench_10s_v1.mp4"),
        "candidate": str(after),
        "comparison": str(comparison),
        "wall_s": time.time() - t0,
        "controls": "Same source clips, camera, environment, lighting, action boundaries, speeds, actor starting positions and prop timing.",
        "changes": "Fixed union crop, canonical actor scale, optical-flow RGB retiming before segmentation, source root trajectory. No diffusion generation.",
        "limitations": "Optical-flow disocclusions and generated pose seams still require human review. Root travel intentionally follows source, not the old linear endpoint.",
    }
    (OUTPUT / "comparison_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
