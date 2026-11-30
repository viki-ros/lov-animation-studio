"""Render an isolated Rev2D parameter performance and matched review artifacts."""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.experiments.resource_monitor import ResourceMonitor


def run_logged(command, log, timings, stage, cwd=None):
    started = time.perf_counter()
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    log.write_text(result.stdout + result.stderr)
    timings[stage] = time.perf_counter() - started
    if result.returncode:
        raise RuntimeError(f"{stage} failed; see {log}")


def encode(frames, out, fps):
    command = [
        "ffmpeg",
        "-n",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            proc.stdin.write(np.asarray(frame.convert("RGB")).tobytes())
    finally:
        proc.stdin.close()
    if proc.wait():
        raise RuntimeError("FFmpeg encoding failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.runtime, args.project, args.output = (p.resolve() for p in (args.runtime, args.project, args.output))
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.project / "direction.json").read_text())
    spec = json.loads((args.project / "avatar.json").read_text())
    model = args.project / f"{spec['name']}.r2d.json"
    cli = ["node", str(args.runtime / "bin/rev2d.js")]
    timings = {}
    fps, duration = 24, config["duration_s"]
    count = round(fps * duration)
    started = time.perf_counter()
    with ResourceMonitor(args.output / "resource_samples.json") as monitor:
        monitor.stage = "build"
        run_logged(
            cli + ["avatar", "build", str(args.project), "--json"],
            args.output / "build.json",
            timings,
            "build_s",
        )
        run_logged(
            cli + ["validate", str(model), "--json"], args.output / "validation.json", timings, "validate_s"
        )
        monitor.stage = "render_sprites"
        run_logged(
            cli
            + [
                "frames",
                str(model),
                "-o",
                str(args.output / "sprites"),
                "--anim",
                "directed_performance",
                "--times",
                f"0:{(count - 1) / fps}:{count}",
                "--ss",
                "2",
                "--json",
            ],
            args.output / "frames_log.json",
            timings,
            "sprite_render_s",
        )
        run_logged(
            cli + ["analyze", str(model), "--anim", "directed_performance", "--json"],
            args.output / "analysis.json",
            timings,
            "analysis_s",
        )
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
        source = Image.open(args.project / "source.png").convert("RGBA")
        files = sorted((args.output / "sprites").glob("frame_*.png"))
        if len(files) != count:
            raise RuntimeError("Incorrect renderer frame count")
        source_alpha = np.asarray(source)[:, :, 3]
        rows = np.where(source_alpha > 128)[0]
        feet_y = int(rows.max() - 0.13 * (rows.max() - rows.min()))
        first = np.array(Image.open(files[0]).convert("RGBA"))
        boot_rgb = first[feet_y:, :, :3]
        points = cv2.goodFeaturesToTrack(cv2.cvtColor(boot_rgb, cv2.COLOR_RGB2GRAY), 60, 0.01, 3)
        observations = []
        for i, file in enumerate(files):
            im = np.asarray(Image.open(file).convert("RGBA"))
            current = im[feet_y:, :, :3]
            drift = []
            if points is not None:
                q, status, error = cv2.calcOpticalFlowPyrLK(
                    cv2.cvtColor(boot_rgb, cv2.COLOR_RGB2GRAY),
                    cv2.cvtColor(current, cv2.COLOR_RGB2GRAY),
                    points,
                    None,
                )
                ok = (status[:, 0] == 1) & (error[:, 0] < 10)
                drift = np.linalg.norm((q - points)[ok, 0], axis=1).tolist()
            observations.append(
                {
                    "frame": i,
                    "time_s": i / fps,
                    "foot_region_rgb_mad": float(np.abs(current.astype(float) - boot_rgb).mean()),
                    "foot_alpha_mad": float(
                        np.abs(im[feet_y:, :, 3].astype(float) - first[feet_y:, :, 3]).mean()
                    ),
                    "boot_lk_drift_source_px": drift,
                }
            )
        (args.output / "pixel_observations.json").write_text(json.dumps(observations, indent=2))

        def composite(file, comparison=False):
            canvas = Image.new("RGB", (1920, 1080), "#eadfc9")
            draw = ImageDraw.Draw(canvas)
            draw.line((100, 1000, 1820, 1000), fill="#b7a78b", width=2)
            draw.text(
                (90, 42),
                spec["name"].upper() + " | LOCAL DIRECTOR / PAINTED 2D RUNTIME TEST",
                fill="#423c32",
                font=font,
            )
            draw.text(
                (90, 88),
                "Experimental / human approval pending / silent diagnostic",
                fill="#655c4d",
                font=small,
            )
            moving = Image.open(file).convert("RGBA")
            scale = 870 / source.height
            size = (round(source.width * scale), 870)
            if comparison:
                for image, center, label in [
                    (source, 480, "SOURCE REFERENCE"),
                    (moving, 1440, "REV2D / GEMMA-DIRECTED"),
                ]:
                    canvas.paste(
                        image.resize(size, Image.Resampling.LANCZOS),
                        (center - size[0] // 2, 135),
                        image.resize(size, Image.Resampling.LANCZOS),
                    )
                    draw.text((center - 200, 1024), label, fill="#423c32", font=small)
            else:
                image = moving.resize(size, Image.Resampling.LANCZOS)
                canvas.paste(image, (960 - size[0] // 2, 135), image)
            return canvas

        monitor.stage = "composite_encode"
        stage_start = time.perf_counter()
        encode((composite(f) for f in files), args.output / "VIKI_REV2D_6s_1080p_UNAPPROVED.mp4", fps)
        encode((composite(f, True) for f in files), args.output / "comparison_normal.mp4", fps)
        timings["composite_encode_s"] = time.perf_counter() - stage_start
        run_logged(
            [
                "ffmpeg",
                "-n",
                "-v",
                "error",
                "-i",
                str(args.output / "comparison_normal.mp4"),
                "-filter_complex",
                "[0:v]split[a][b];[a]setpts=PTS-STARTPTS,fps=48[n];[b]setpts=2*(PTS-STARTPTS),fps=48[s];[n][s]concat=n=2:v=1:a=0[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(args.output / "VIKI_SOURCE_vs_REV2D_NORMAL_THEN_SLOW.mp4"),
            ],
            args.output / "comparison_encode.txt",
            timings,
            "comparison_s",
        )
        sheet = Image.new("RGB", (1440, 960), "#eadfc9")
        sd = ImageDraw.Draw(sheet)
        for j, n in enumerate([0, 24, 48, 72, 96, 120]):
            im = (
                Image.open(files[n])
                .convert("RGBA")
                .crop((83, 42, 195, 147))
                .resize((448, 420), Image.Resampling.NEAREST)
            )
            x, y = (j % 3) * 480 + 15, (j // 3) * 480 + 40
            sheet.paste(im, (x, y), im)
            sd.text((x, y - 30), f"f{n} / {n / fps:.2f}s", fill="#423c32", font=small)
        sheet.save(args.output / "VIKI_FACE_CONTACT_SHEET.png")
        shutil.copy2(args.project.parent / "face_sweep.png", args.output / "VIKI_BLINK_EXTREMES.png")
    timings["total_render_audit_s"] = time.perf_counter() - started
    samples = json.loads((args.output / "resource_samples.json").read_text())
    metrics = {
        "timings": timings,
        "fps": fps,
        "frames": count,
        "duration_s": duration,
        "whole_device_sampled_peak_vram_mib": max(
            (s["whole_device_vram_mib"] for s in samples), default=None
        ),
        "process_tree_sampled_peak_rss_mib": max(
            (s["process_tree_rss_kib"] / 1024 for s in samples), default=None
        ),
        "sampling_interval_s": 0.5,
        "max_foot_alpha_mad": max(o["foot_alpha_mad"] for o in observations),
        "max_foot_region_rgb_mad": max(o["foot_region_rgb_mad"] for o in observations),
        "max_boot_lk_displacement_source_px": max(
            (d for o in observations for d in o["boot_lk_drift_source_px"]), default=None
        ),
        "limitations": [
            "Stationary foot test only, not a walk/contact test",
            "True gaze target accuracy unmeasured",
            "Face source has low spatial resolution",
            "No articulated arm or object manipulation in this probe",
        ],
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
