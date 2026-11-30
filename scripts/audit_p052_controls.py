"""Rendered observations, control metrics and unabridged matched-format review."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts.experiments.p051.monitor import StageMonitor
from scripts.p052_asset_annotations import OUT, PREFIX, ROOT
from scripts.render_p03_stress import write_movie
from scripts.render_p05_performance import canonical_object


def decode(path, limit=None):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while limit is None or len(frames) < limit:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def stats(values):
    values = np.asarray(values, float)
    return (
        {
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
        if values.size
        else None
    )


def run():
    start = time.perf_counter()
    metrics = {}
    movies = {}
    for k in "ABC":
        rows = json.loads((OUT / f"{k}_FRAME_AUDIT.json").read_text())
        movies[k] = decode(OUT / f"{PREFIX}_{k}_4p5s_1080p16_UNAPPROVED.mp4")
        alpha = np.array([x["feet_alpha_bottom_working_px"] for x in rows], float)
        metrics[k] = {
            "native_frames": len(rows),
            "unreachable_frames": [x["frame"] for x in rows if x["unreachable"]],
            "mesh_flipped_triangle_occurrences": sum(
                m["flipped_triangles"] for x in rows for m in x["mesh"].values()
            ),
            "frames_with_flipped_mesh": [
                x["frame"] for x in rows if any(m["flipped_triangles"] for m in x["mesh"].values())
            ],
            "all_mesh_area_ratio_range": [
                min(m["min_area_ratio"] for x in rows for m in x["mesh"].values()),
                max(m["max_area_ratio"] for x in rows for m in x["mesh"].values()),
            ],
            "image_foot_bottom_motion_screen_px": stats(np.abs(alpha - alpha[0]) * 1.44),
            "true_anatomical_identity_accuracy": "not measured; visible decomposition/deformation failures",
            "human_approval": "UNAPPROVED",
        }
    a = json.loads((OUT / "A_FRAME_AUDIT.json").read_text())
    held = [x for x in a if x["object_owner"] == "actor"]
    metrics["A"]["analytic_socket_object_offset_residual_working_px"] = stats(
        [
            np.linalg.norm(
                np.array(x["socket_reference_px"]) - np.array(x["object_center_working_px"]) - [29, -25]
            )
            for x in held
        ]
    )
    metrics["A"]["rendered_front_hand_prop_mask_gap_screen_px"] = stats(
        [x["rendered_hand_prop_mask_gap_screen_px"] for x in held]
    )
    # Independently locate the pot in final encoded pixels, with a fixed broad ROI and template.
    prop, _ = canonical_object()
    template = cv2.resize(cv2.resize(prop, (70, 75)), (101, 108))
    observations = []
    for i in [56, 60, 64, 68, 71]:
        scene = movies["A"][i]
        roi = scene[760:970, 650:1000]
        match = cv2.matchTemplate(roi, template[:, :, :3], cv2.TM_SQDIFF, mask=template[:, :, 3])
        score, _, location, _ = cv2.minMaxLoc(match)
        x, y = location
        observed = np.array([650 + x + 50.5, 760 + y + 107])
        command = np.array([600 + 156 * 1.44, 925])
        observations.append(
            {
                "frame": i,
                "observed_bottom_center_screen_px": observed.tolist(),
                "commanded_bottom_screen_px": command.tolist(),
                "error_world_px": float(np.linalg.norm(observed - command)),
                "template_SSD": score,
                "qualification": "template observation of encoded image; no semantic grasp/contact ground truth",
            }
        )
    metrics["A"]["encoded_final_placement_observations"] = observations
    metrics["A"]["commanded_placement_within5_screenworld_px"] = all(
        x["error_world_px"] <= 5 for x in observations
    )
    # Independent pupil observation quantifies rendered texture response, not gaze angle accuracy.
    b = json.loads((OUT / "B_FRAME_AUDIT.json").read_text())
    metrics["B"]["gaze_target_working_px"] = [120, 160]
    metrics["B"]["eye_centroid_response_working_px"] = [
        [
            np.array(x["eye_image_observations"][eye]["dark_centroid"]).tolist()
            if x["eye_image_observations"][eye]["dark_centroid"] is not None
            else None
            for x in b
        ]
        for eye in range(2)
    ]
    metrics["B"]["true_gaze_target_error"] = (
        "not measurable from two-dimensional artwork without reviewed eye geometry; centroid is a proxy"
    )
    metrics["C"]["secondary_control"] = (
        "damped spring drives head follow-through after torso anticipation; no root travel or walk claim"
    )
    (OUT / f"{PREFIX}_CONTROL_METRICS.json").write_text(json.dumps(metrics, indent=2))
    # Full normal/slow sequence. No cuts within tests and no omitted bad middles.
    with StageMonitor(OUT / "audit_resources.json") as monitor:
        monitor.stage = "normal_then_slow_and_historical_comparison"

        def frames():
            for repeat in [1, 2]:
                for k in "ABC":
                    for i, frame in enumerate(movies[k]):
                        image = Image.fromarray(frame.copy())
                        draw = ImageDraw.Draw(image)
                        draw.rectangle((0, 0, 1920, 80), fill="#182029")
                        draw.text(
                            (25, 22),
                            f"P052 Test{k} | {'1.0x' if repeat == 1 else '0.5x uniform holds'} | native frame{i} | UNAPPROVED - visible defects retained",
                            fill="white",
                        )
                        for _ in range(repeat):
                            yield np.array(image)

        write_movie(OUT / f"{PREFIX}_ABC_NORMAL_THEN_SLOW.mp4", frames())
        legacy = decode(
            "/home/viki/.gemini/antigravity/scratch/output/perf_upgrade_v4/LOV_PERF_UPGRADE_BENCHMARK.mp4", 90
        )
        wan = np.load(ROOT / "benchmarks/2026-11-28_P03_v001/segments/emotion.npz")

        def historical_frames():
            for i in range(48):
                card = Image.new("RGB", (1920, 1080), "#202a32")
                draw = ImageDraw.Draw(card)
                for col, (im, label) in enumerate(
                    [
                        (
                            Image.fromarray(legacy[min(round(i / 16 * 30), len(legacy) - 1)]),
                            "Historical V4 - original camera/cuts retained",
                        ),
                        (Image.fromarray(wan["rgb"][i]), "Existing Wan emotion - native16fps"),
                        (Image.fromarray(movies["C"][i]), "P052 control-first body movement"),
                    ]
                ):
                    tile = ImageOps.contain(im, (630, 740))
                    card.paste(tile, (col * 640 + (640 - tile.width) // 2, 180 + (740 - tile.height) // 2))
                    draw.text((col * 640 + 8, 100), label, fill="white")
                draw.text(
                    (25, 1000),
                    "Same3s viewing duration, different action/staging: historical visual reference, NOT a causal quality score comparison.",
                    fill="white",
                )
                yield np.array(card)

        write_movie(OUT / f"{PREFIX}_C_vs_WAN_vs_V4_CONTEXT.mp4", historical_frames())
    for k in "ABC":
        sheet = Image.new("RGB", (1920, 1180), "#202a32")
        d = ImageDraw.Draw(sheet)
        for j, i in enumerate([0, 12, 20, 24, 32, 44, 55, 64, 71]):
            image = Image.open(OUT / f"{k}_scene_f{i:03}.jpg").crop((570, 280, 1340, 970))
            image = ImageOps.contain(image, (625, 335))
            x = (j % 3) * 640
            y = (j // 3) * 385 + 25
            sheet.paste(image, (x, y))
            d.text((x + 10, y + 340), f"Test{k}: frame{i}, t={i / 16:.4f}s - UNAPPROVED", fill="white")
        sheet.save(OUT / f"{PREFIX}_{k}_MATCHED_CROP_AUDIT.jpg", quality=95)
    # Every native output frame, including failures, retained in contact sheets.
    for k in "ABC":
        sheet = Image.new("RGB", (1920, 1728), "#202a32")
        d = ImageDraw.Draw(sheet)
        for i, frame in enumerate(movies[k]):
            tile = Image.fromarray(frame).resize((240, 135))
            x = (i % 8) * 240
            y = (i // 8) * 192
            sheet.paste(tile, (x, y))
            d.text((x + 4, y + 139), f"{k}f{i} {i / 16:.3f}s", fill="white")
        sheet.save(OUT / f"{PREFIX}_{k}_ALL_FRAMES.jpg", quality=93)
    (OUT / "AUDIT_TIMING.json").write_text(json.dumps({"wall_s": time.perf_counter() - start}, indent=2))


if __name__ == "__main__":
    run()
