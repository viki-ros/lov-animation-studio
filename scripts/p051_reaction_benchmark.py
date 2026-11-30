"""Hybrid local facial intent over existing generated body; isolated, never library-admitted."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter1d

from lov_anim.motion_assets import smooth_root
from scripts.experiments.appearance_core import (
    bounded_offsets,
    lab,
    likelihoods,
    material_statistics,
    normalize,
    painted_shadow,
    propagate_probabilities,
    relight,
)
from scripts.experiments.p051.constraints import local_face_control, parse_point, track_points
from scripts.experiments.p051.monitor import StageMonitor
from scripts.experiments.performance_core import torso_root
from scripts.extract_motion_assets import _decontaminate_rgba
from scripts.render_p03_stress import write_movie
from scripts.render_p05_performance import profiles
from scripts.run_p02_stitch_grounding_test import mid_matrix, temporal_alpha
from scripts.run_p03_stress_test import actor_alpha
from scripts.run_p04_appearance_test import compose
from scripts.run_p051_isolated import OUT, P03, P05, PREFIX, ROOT

CAM = {"x": 0, "y": 0, "zoom": 1.04}


def run():
    started = time.perf_counter()
    observations = json.loads((OUT / "observer_alternatives.json").read_text())
    faces = [r for r in observations if r["kind"] == "face"]
    driver = next(r for r in faces if not r["reflected"])
    observer = next(r for r in faces if r["reflected"])
    eyes = np.array(
        [parse_point(driver["answer"][k], driver["crop"], 1000) for k in ["left_eye", "right_eye"]]
    )
    head = parse_point(driver["answer"]["head_center"], driver["crop"], 1000)
    oeyes = np.array(
        [
            parse_point([1000 - observer["answer"][k][0], observer["answer"][k][1]], observer["crop"], 1000)
            for k in ["left_eye", "right_eye"]
        ]
    )[::-1]
    cross_error = np.linalg.norm(eyes - oeyes, axis=1)
    radius = driver["answer"]["eye_radius"] / 1000 * (driver["crop"][2] - driver["crop"][0])
    z = np.load(P03 / "segments/pip_offer.npz")
    body = z["rgb"][:49]
    alpha = z["alpha"][:49]
    points, valid = track_points(body, np.vstack([eyes, head]))
    control = {
        "gaze_direction_in_source": 1,
        "blink_center_s": 1.05,
        "blink_sigma_s": 0.12,
        "nod_center_s": 1.8,
        "nod_sigma_s": 0.28,
        "source_body": "pip_offer",
        "frames": 49,
        "fps": 16,
        "reference_localization_cross_view_error_source_px": cross_error.tolist(),
        "repeatability_not_accuracy": True,
    }
    (OUT / "REACTION_CONTROL_SPEC.json").write_text(json.dumps(control, indent=2))
    controlled = []
    audit = []
    for i, im in enumerate(body):
        t = i / 16
        gaze = float(np.clip((t - 0.3) / 0.8, 0, 1))
        blink = float(np.exp(-0.5 * ((t - 1.05) / 0.12) ** 2))
        nod = float(np.exp(-0.5 * ((t - 1.8) / 0.28) ** 2))
        good = bool(np.all(valid[i]))
        modified = (
            local_face_control(im, points[i, :2], radius, points[i, 2], gaze, blink, nod)
            if good
            else im.copy()
        )
        controlled.append(modified)
        audit.append(
            {
                "frame": i,
                "source_frame": i,
                "gaze_intent": gaze,
                "blink_intent": blink,
                "nod_intent": nod,
                "face_tracking_valid": good,
                "commanded_gaze_displacement_source_px": gaze * radius * 0.18,
                "true_eye_gaze_accuracy_deg": None,
                "landmarks": points[i].tolist(),
                "mean_abs_RGB_change": float(np.mean(np.abs(modified.astype(float) - im))),
            }
        )
    prof = profiles()
    assets = {}
    with StageMonitor(OUT / "reaction_render_resources.json") as monitor:
        monitor.stage = "fit_unchanged_P04_appearance"
        for role, rgbs, alphas, unit, x, mirror in [
            ("partner", controlled, alpha, 374.4 / 255 * 0.86, 1370, True),
            (
                "main",
                list(np.load(P03 / "segments/emotion.npz")["rgb"][:49]),
                np.load(P03 / "segments/emotion.npz")["alpha"][:49],
                374.4 / 285 * 1.05,
                1058.8710664051587,
                False,
            ),
        ]:
            alphas = temporal_alpha(rgbs, list(alphas))
            rgba = [_decontaminate_rgba(im, a) for im, a in zip(rgbs, alphas, strict=True)]
            roots = np.array([torso_root(actor_alpha(a)) for a in alphas])
            roots[:, 0] = smooth_root(roots[:, 0].tolist(), 16)
            roots[:, 1] = np.percentile(roots[:, 1], 85)
            probabilities = []
            confidences = []
            measured = []
            old_rgb = old_p = None
            for im in rgba:
                p, c = likelihoods(im, prof[role]["prototypes"])
                p = propagate_probabilities(old_rgb, im[:, :, :3], old_p, p)
                stat, _ = material_statistics(im, p, c, prof[role]["prototypes"])
                probabilities.append(p)
                confidences.append(c)
                measured.append(stat)
                old_rgb, old_p = im[:, :, :3], p
            offsets = gaussian_filter1d(
                bounded_offsets(np.array(measured), prof[role]["prototypes"], prof[role]["editable"]),
                2.5,
                axis=0,
                mode="nearest",
            )
            assets[role] = {
                "rgba": rgba,
                "root": roots,
                "p": probabilities,
                "confidence": confidences,
                "offset": offsets,
                "unit": unit,
                "x": x,
                "mirror": mirror,
            }
        data = ROOT.parent / "output"
        lighting = json.loads((data / "perf_upgrade_v4/scene_perf_upgrade_v4.json").read_text())[
            "environment"
        ]["lighting"]
        keyxy = np.array(lighting["key_light_xy"]) * [1920, 1080]
        amb = lab(np.array([[lighting["ambient_rgb"]]], np.uint8))[0, 0]
        keylab = lab(np.array([[lighting["key_light_rgb"]]], np.uint8))[0, 0]
        bg = np.array(Image.open(data / "engines_v3/engine2_environment/env_main_1080p.png").convert("RGB"))
        bg = (
            cv2.warpAffine(bg, mid_matrix(CAM), (1920, 1080), borderMode=cv2.BORDER_REFLECT_101).astype(
                np.float32
            )
            / 255
        )
        monitor.stage = "isolated_two_character_reaction_render"

        def frames():
            for i in range(49):
                result = bg.copy()
                for role in ["partner", "main"]:
                    a = assets[role]
                    im = a["rgba"][i]
                    u = a["unit"]
                    sign = -1 if a["mirror"] else 1
                    root = a["root"][i]
                    m = np.array(
                        [[sign * u, 0, a["x"] - sign * u * root[0]], [0, u, 925 - u * root[1]]], np.float32
                    )
                    norm = normalize(im, a["p"][i], a["confidence"][i], a["offset"][i])
                    response = np.einsum(
                        "hwk,k->hw",
                        a["p"][i],
                        np.array([0.85 if e else 0.35 for e in prof[role]["editable"]], np.float32),
                    )
                    lit = relight(norm, m, keyxy, amb, keylab, response)
                    sh = painted_shadow(actor_alpha(im[:, :, 3]), m, 925, keyxy)
                    result *= 1 - cv2.warpAffine(sh, mid_matrix(CAM), (1920, 1080))[:, :, None]
                    result, _ = compose(result, lit, m)
                rgb = np.clip(result * 255, 0, 255).astype(np.uint8)
                if i in [0, 12, 17, 24, 36, 48]:
                    Image.fromarray(rgb).save(OUT / f"reaction_scene_f{i:03}.jpg", quality=96)
                yield rgb

        write_movie(OUT / f"{PREFIX}_C_REACTION_3s_1080p16_UNAPPROVED.mp4", frames())
        monitor.stage = "raw_body_face_control_comparison"
        failed = np.load(P05 / "segments/partner_react.npz")["rgb"]

        def comparisons():
            for i in range(49):
                canvas = Image.new("RGB", (1920, 1080), "#202830")
                d = ImageDraw.Draw(canvas)
                for j, (im, label) in enumerate(
                    [
                        (failed[i], "Failed new reaction: unrequested human/gift"),
                        (body[i], "Existing single-character generated body"),
                        (controlled[i], "Same body + bounded local facial intention"),
                    ]
                ):
                    tile = ImageOps.contain(Image.fromarray(im), (620, 400))
                    canvas.paste(tile, (j * 640 + (640 - tile.width) // 2, 160))
                    d.text((j * 640 + 12, 95), label, fill="white")
                    if j > 0:
                        cx, cy = points[i, 2]
                        crop = Image.fromarray(im).crop(
                            (
                                int(cx - radius * 7),
                                int(cy - radius * 6),
                                int(cx + radius * 7),
                                int(cy + radius * 6),
                            )
                        )
                        crop = ImageOps.contain(crop, (410, 340))
                        canvas.paste(crop, (j * 640 + 100, 610))
                d.text(
                    (30, 1010),
                    f"f{i} native16fps. Reused body, no new diffusion. Facial localization remains uncertain; no lip sync or full-scene approval.",
                    fill="white",
                )
                if i in [0, 12, 17, 24, 36, 48]:
                    canvas.save(OUT / f"reaction_comparison_f{i:03}.jpg", quality=96)
                yield np.array(canvas)

        write_movie(OUT / f"{PREFIX}_C_HYBRID_COMPARISON_3s_UNAPPROVED.mp4", comparisons())
    metrics = {
        "frames": 49,
        "fps": 16,
        "duration_s": 3.0625,
        "new_diffusion_jobs": 0,
        "new_model_downloads": 0,
        "body_source": "P03 pip_offer, frames0..48",
        "head_eye_cross_view_error_source_px": cross_error.tolist(),
        "head_eye_cross_view_error_world_px": (cross_error * (374.4 / 255 * 0.86)).tolist(),
        "true_gaze_accuracy": "not measured",
        "facial_landmarks_reliable": False,
        "all_tracking_points_valid_fraction": float(np.mean(np.all(valid, axis=1))),
        "artistic_approval": False,
        "full26s_rebuild_authorized_by_results": False,
        "note": "C is an isolated diagnostic; same source model/view consistency is repeatability, not accuracy. No assumption that one clip proves controllability. No source frame repair or new body generation.",
        "wall_s": time.perf_counter() - started,
        "frame_audit": audit,
    }
    (OUT / f"{PREFIX}_REACTION_METRICS.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "frame_audit"}), flush=True)


if __name__ == "__main__":
    run()
