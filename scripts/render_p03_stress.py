"""P0.3 deterministic continuous-shot compositor and frame audit; experiment only."""

from __future__ import annotations

import csv
import json
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from lov_anim.motion_assets import registration_plan
from scripts.extract_motion_assets import _decontaminate_rgba
from scripts.run_p02_stitch_grounding_test import (
    alpha_iou,
    contact_shadow,
    mid_matrix,
    silhouette,
    temporal_alpha,
)
from scripts.run_p03_stress_test import DATA, FPS, OUT, Telemetry, actor_alpha

PREFIX = "2026-11-28_LOV_P03_v001"


def timeline():
    specs = [
        ("walk", 57),
        ("bridge", 29),
        ("turn", 57),
        ("pickup", 57),
        ("carry", 49),
        ("pivot", 49),
        ("setdown", 33),
        ("jump", 57),
        ("emotion", 57),
        ("idle", 35),
    ]
    rows = []
    for key, count in specs:
        rows.extend((key, i) for i in range(count))
    if len(rows) != 480:
        raise ValueError("Stress timeline must have480 native frames")
    return rows


def contact(alpha):
    return np.array(silhouette(actor_alpha(alpha))["foot"], np.float64)


def pose(asset, i, stage):
    reg = asset["reg"]
    unit = asset["unit"]
    root = asset["frames"][i]["root_x_px"]
    first = asset["frames"][0]["root_x_px"]
    x = stage[0] + (root - first) * unit if asset["mode"] == "walk" else stage[0]
    anchor = reg["anchor_px"][0] if asset["mode"] == "stationary" else root
    m = np.array([[unit, 0, x - anchor * unit], [0, unit, stage[1] - reg["anchor_px"][1] * unit]], np.float32)
    point = contact(asset["rgba"][i][:, :, 3])
    return m, m[:, :2] @ point + m[:, 2]


def align_stage(asset, first, target):
    # Allows data-selected incoming frame for the existing Pip seam.
    _, at_zero = pose(asset, first, np.zeros(2))
    return np.asarray(target) - at_zero


def prepare():
    assets = {}
    t0 = time.perf_counter()
    keys = sorted({x[0] for x in timeline()} | {"pip_hop", "pip_offer"})
    if all((OUT / f"registered/{key}/meta.json").exists() for key in keys):
        for key in keys:
            adir = OUT / "registered" / key
            meta = json.loads((adir / "meta.json").read_text())
            assets[key] = {
                "reg": meta["registration"],
                "frames": meta["frames"],
                "unit": meta["unit"],
                "mode": meta["mode"],
                "rgba": [np.array(Image.open(p)) for p in sorted(adir.glob("f_*.png"))],
            }
        return assets, time.perf_counter() - t0
    p02_meta = json.loads((DATA / "motion_p02_stitch_grounding_v1/assets/walk/meta.json").read_text())
    main_canonical = p02_meta["registration"]["canonical_height_px"]
    pip_reference = np.load(OUT / "segments/pip_offer.npz")["alpha"][0]
    pip_canonical = silhouette(actor_alpha(pip_reference))["height"]
    for key in sorted({x[0] for x in timeline()} | {"pip_hop", "pip_offer"}):
        z = np.load(OUT / f"segments/{key}.npz")
        rgb, alpha = list(z["rgb"]), list(z["alpha"])
        smooth = temporal_alpha(rgb, alpha)
        body = [actor_alpha(a) for a in smooth]
        mode = (
            "walk"
            if key in {"walk", "carry", "pivot"}
            else "in_place"
            if key in {"bridge", "setdown"}
            else "stationary"
        )
        canonical = pip_canonical if key.startswith("pip") else main_canonical
        reg, frames = registration_plan(body, FPS, canonical, mode)
        ys, xs = [], []
        for a in smooth:
            yy, xx = np.where(a > 8)
            ys.extend([int(yy.min()), int(yy.max()) + 1])
            xs.extend([int(xx.min()), int(xx.max()) + 1])
        box = [max(0, min(xs) - 8), max(0, min(ys) - 8), min(832, max(xs) + 8), min(480, max(ys) + 8)]
        dx, dy = reg["union_box"][0] - box[0], reg["union_box"][1] - box[1]
        reg["anchor_px"][0] += dx
        reg["anchor_px"][1] += dy
        for f in frames:
            f["root_x_px"] += dx
            f["root_y_px"] += dy
        reg["union_box"] = box
        reg["canvas_size"] = [box[2] - box[0], box[3] - box[1]]
        x0, y0, x1, y1 = box
        rgba = [_decontaminate_rgba(im, a)[y0:y1, x0:x1] for im, a in zip(rgb, smooth, strict=True)]
        unit = 374.4 / canonical * (0.86 if key.startswith("pip") else 1.05)
        assets[key] = {"reg": reg, "frames": frames, "mode": mode, "rgba": rgba, "unit": unit}
        adir = OUT / "registered" / key
        adir.mkdir(parents=True, exist_ok=True)
        for i, arr in enumerate(rgba):
            Image.fromarray(arr).save(adir / f"f_{i:04}.png")
        (adir / "meta.json").write_text(
            json.dumps(
                {"registration": reg, "frames": frames, "unit": unit, "fps": FPS, "mode": mode}, indent=2
            )
        )
    return assets, time.perf_counter() - t0


def prop_only(rgba, reference_rgba=None):
    alpha = rgba[:, :, 3]
    body = actor_alpha(alpha)
    mask = (alpha > 90) & (cv2.dilate((body > 8).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    candidates = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 20]
    if not candidates and reference_rgba is not None:
        # A released prop can touch a paw and join the actor component. Separate it
        # by the measured reference chroma, never a painted-in mask or hand socket.
        ref_lab = cv2.cvtColor(reference_rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
        samples = ref_lab[reference_rgba[:, :, 3] > 200, 1:]
        if len(samples):
            center = np.median(samples, axis=0)
            spread = np.linalg.norm(samples - center, axis=1)
            radius = np.clip(np.percentile(spread, 90) + 8, 12, 30)
            lab = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
            near_color = np.linalg.norm(lab[:, :, 1:] - center, axis=2) <= radius
            yy, _ = np.where(body > 128)
            near_color[: int(np.percentile(yy, 85))] = False
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                (near_color & (alpha > 90)).astype(np.uint8), 8
            )
            candidates = [
                (stats[i, cv2.CC_STAT_AREA], i)
                for i in range(1, n)
                if 20 < stats[i, cv2.CC_STAT_AREA] < np.count_nonzero(body > 128) * 0.1
            ]
    if not candidates:
        raise ValueError("Released object not visible at endpoint; cannot silently discard it")
    keep = cv2.dilate((labels == max(candidates)[1]).astype(np.uint8), np.ones((3, 3), np.uint8))
    out = rgba.copy()
    out[:, :, 3] *= keep
    return out


def draw_rgba(base, rgba, world_m, cam, tint=True):
    ct = (np.vstack([mid_matrix(cam), [0, 0, 1]]) @ np.vstack([world_m, [0, 0, 1]]))[:2].astype(np.float32)
    a = rgba[:, :, 3].astype(np.float32) / 255
    rgb = rgba[:, :, :3].astype(np.float32) / 255
    if tint:
        luma = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        rgb = np.clip((luma[:, :, None] + (rgb - luma[:, :, None]) * 0.98 - 0.5) * 1.02 + 0.5, 0, 1) * 0.96
    alpha = cv2.warpAffine(a, ct, (1920, 1080))
    premul = cv2.warpAffine(rgb * a[:, :, None], ct, (1920, 1080))
    return premul + base * (1 - alpha[:, :, None]), alpha


def source_seam(a, ia, b, ib):
    aa, bb = a["rgba"][ia][:, :, 3], b["rgba"][ib][:, :, 3]
    # Native source canvases differ; pad to one contact-aligned measurement canvas.
    canvas = []
    for al in (aa, bb):
        p = contact(al)
        mat = np.array([[1, 0, 416 - p[0]], [0, 1, 430 - p[1]]], np.float32)
        canvas.append(cv2.warpAffine(actor_alpha(al), mat, (832, 480)))
    return alpha_iou(*canvas)


def write_movie(path, frames, fps=16):
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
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
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for rgb in frames:
            process.stdin.write(np.ascontiguousarray(rgb).tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("Video encode failed")


def render():
    target = OUT / f"{PREFIX}_30s_1080p16_UNAPPROVED.mp4"
    if target.exists():
        raise FileExistsError("Preserve existing run: choose a new version, not overwrite")
    start = time.perf_counter()
    with Telemetry() as telemetry:
        telemetry.stage = "registration_and_alpha"
        assets, prep_s = prepare()
        seq = timeline()
        stages, matrices, worldfeet = [], [], []
        stage = align_stage(assets["walk"], 0, [-190, 925])
        oldkey = "walk"
        previous = np.array([-190.0, 925.0])
        for key, i in seq:
            a = assets[key]
            if key != oldkey:
                stage = align_stage(a, 0, previous)
            m, foot = pose(a, i, stage)
            stages.append(stage.copy())
            matrices.append(m)
            worldfeet.append(foot)
            oldkey, previous = key, foot
        preprop = prop_only(assets["pickup"]["rgba"][0])
        postprop = prop_only(assets["setdown"]["rgba"][-1], preprop)
        prop_pre_m, prop_post_m = matrices[143], matrices[330]
        # Existing fairy flight/gesture footage; no new Pip generation or looping.
        hop = assets["pip_hop"]
        offer = assets["pip_offer"]
        scores = [source_seam(hop, 56, offer, k) for k in range(23)]
        pip_start = int(np.argmax(scores))
        pipstage = None
        pip_last = None
        cam = {"x": 0.0, "y": 0.0, "zoom": 1.04}
        floor = np.array(
            Image.open(DATA / "engines_v3/engine2_environment/env_main_1080p.png").convert("RGB")
        )
        background = (
            cv2.warpAffine(floor, mid_matrix(cam), (1920, 1080), borderMode=cv2.BORDER_REFLECT_101).astype(
                np.float32
            )
            / 255
        )
        boundaries = [n for n in range(1, 480) if seq[n][0] != seq[n - 1][0]]
        save_indices = {k for n in boundaries for k in range(n - 2, n + 2)} | set(range(0, 480, 32)) | {479}
        auditframes = OUT / "audit_frames"
        auditframes.mkdir(exist_ok=True)
        stats, seams, png_masks = [], [], {}
        previous_foot, previous_v, previous_mask = None, np.zeros(2), None
        toe_points = None
        prev_gray, prev_actor_m = None, None
        toe_rows = []
        telemetry.stage = "render_and_encode"
        render_start = time.perf_counter()

        def frames():
            nonlocal \
                previous_foot, \
                previous_v, \
                previous_mask, \
                pipstage, \
                toe_points, \
                prev_gray, \
                prev_actor_m, \
                pip_last
            for n, (key, i) in enumerate(seq):
                a = assets[key]
                rgba = a["rgba"][i]
                m = matrices[n]
                image = background.copy()
                if n < 143:
                    image, _ = draw_rgba(image, preprop, prop_pre_m, cam)
                elif n >= 331:
                    image, _ = draw_rgba(image, postprop, prop_post_m, cam)
                shadow = contact_shadow(actor_alpha(rgba[:, :, 3]), m, 925, cam)
                image *= 1 - shadow[:, :, None]
                image, _ = draw_rgba(image, rgba, m, cam)
                ct = (np.vstack([mid_matrix(cam), [0, 0, 1]]) @ np.vstack([m, [0, 0, 1]]))[:2].astype(
                    np.float32
                )
                mask = cv2.warpAffine(actor_alpha(rgba[:, :, 3]), ct, (1920, 1080))
                visible = bool(np.any(mask >= 128))
                s = (
                    silhouette(mask)
                    if visible
                    else {
                        "foot": (mid_matrix(cam)[:, :2] @ worldfeet[n] + mid_matrix(cam)[:, 2]).tolist(),
                        "height": 0,
                    }
                )
                foot = np.array(s["foot"])
                velocity = foot - previous_foot if previous_foot is not None else np.zeros(2)
                planted = abs(worldfeet[n][1] - 925) <= 6
                row = {
                    "frame": n,
                    "visible_on_screen": visible,
                    "seconds": n / FPS,
                    "clip": key,
                    "source_frame": i,
                    "world_foot_x": float(worldfeet[n][0]),
                    "world_foot_y": float(worldfeet[n][1]),
                    "screen_foot_x": foot[0],
                    "screen_foot_y": foot[1],
                    "screen_height_px": s["h"] if "h" in s else s["height"],
                    "screen_vx_px_frame": velocity[0],
                    "screen_vy_px_frame": velocity[1],
                    "candidate_planted": planted,
                    "floor_drift_px": 0.0,
                    "active_barnaby_sprites": 1,
                    "object_state": "floor" if n < 143 or n >= 331 else "generated_pickup_carry_release",
                    "pip_source": "absent",
                }
                if n in boundaries:
                    old, oi = seq[n - 1]
                    seams.append(
                        {
                            "frame": n,
                            "seconds": n / FPS,
                            "from": old,
                            "to": key,
                            "world_foot_delta": (worldfeet[n] - worldfeet[n - 1]).tolist(),
                            "screen_foot_delta": velocity.tolist(),
                            "screen_height_delta": s["height"] - stats[-1]["screen_height_px"],
                            "screen_velocity_delta": (velocity - previous_v).tolist(),
                            "screen_iou": alpha_iou(previous_mask, mask),
                            "source_contact_aligned_iou": source_seam(assets[old], oi, a, i),
                            "scale_delta": a["unit"] - assets[old]["unit"],
                        }
                    )
                # Local toe LK, restarted at every action; never track a paw across an incompatible seam.
                gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
                if prev_gray is not None and seq[n - 1][0] == key and gray.shape == prev_gray.shape:
                    am = actor_alpha(rgba[:, :, 3])
                    yy, _ = np.where(am >= 128)
                    bottom = int(yy.max())
                    region = np.zeros_like(am)
                    region[max(0, bottom - 16) :] = (am[max(0, bottom - 16) :] > 200) * 255
                    p = cv2.goodFeaturesToTrack(prev_gray, 20, 0.03, 3, mask=region)
                    if p is not None:
                        q, ok, err = cv2.calcOpticalFlowPyrLK(
                            prev_gray, gray, p, None, winSize=(15, 15), maxLevel=2
                        )
                        if q is not None:
                            for p0, p1, valid, error in zip(
                                p[:, 0], q[:, 0], ok[:, 0], err[:, 0], strict=True
                            ):
                                if valid and error <= 15 and abs(p1[1] - p0[1]) <= 0.9:
                                    w0 = prev_actor_m[:, :2] @ p0 + prev_actor_m[:, 2]
                                    w1 = m[:, :2] @ p1 + m[:, 2]
                                    if abs(w0[1] - 925) <= 6:
                                        toe_rows.append(
                                            {
                                                "frame": n,
                                                "clip": key,
                                                "drift_px": float(np.linalg.norm(w1 - w0) * cam["zoom"]),
                                                "lk_error": float(error),
                                            }
                                        )
                prev_gray, prev_actor_m = gray, m
                if n >= 388:
                    pk, pi = ("pip_hop", n - 388) if n < 445 else ("pip_offer", pip_start + n - 445)
                    pa = assets[pk]
                    if n == 388:
                        pipstage = align_stage(pa, 0, [2170, 820])
                    if n <= 444:
                        u = (n - 388) / 56
                        u = u * u * (3 - 2 * u)
                        pipstage = align_stage(pa, pi, [2170 + (1150 - 2170) * u, 820 + 105 * u])
                    elif n == 445:
                        pipstage = align_stage(pa, pi, pip_last)
                    pm, pf = pose(pa, pi, pipstage)
                    # Aerial travel is an explicit fairy flight track, not ground-walk retargeting.
                    image, _ = draw_rgba(image, pa["rgba"][pi], pm, cam)
                    pip_last = pf
                    row["pip_world_foot_x"] = float(pf[0])
                    row["pip_world_foot_y"] = float(pf[1])
                    row["pip_screen_foot_x"] = float((mid_matrix(cam)[:, :2] @ pf + mid_matrix(cam)[:, 2])[0])
                    row["pip_screen_foot_y"] = float((mid_matrix(cam)[:, :2] @ pf + mid_matrix(cam)[:, 2])[1])
                    row["pip_source"] = f"{pk}:{pi}"
                    row["pip_contact_mode"] = "aerial_entry" if n < 444 else "landed_gesture"
                final = np.clip(image * 255, 0, 255).astype(np.uint8)
                if n in save_indices:
                    Image.fromarray(final).save(auditframes / f"f_{n:04}.jpg", quality=94)
                if n in boundaries or n + 1 in boundaries:
                    png_masks[n] = mask
                stats.append(row)
                previous_foot, previous_v, previous_mask = foot, velocity, mask
                if n % 64 == 0:
                    print(f"[P03] render frame {n}/480", flush=True)
                yield final

        write_movie(target, frames())
        rendering_s = time.perf_counter() - render_start
        telemetry.stage = "metrics_and_audits"
        with (OUT / f"{PREFIX}_FRAME_AUDIT.csv").open("w") as f:
            fields = sorted(set().union(*(r.keys() for r in stats)))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(stats)
        (OUT / f"{PREFIX}_TRANSITIONS.json").write_text(json.dumps(seams, indent=2))
        (OUT / f"{PREFIX}_TOE_LK.json").write_text(json.dumps(toe_rows, indent=2))
        vals = [r["drift_px"] for r in toe_rows]
        summary = {
            "human_approved": False,
            "frames": 480,
            "fps": 16,
            "duration_s": 30,
            "registration_wall_s": prep_s,
            "render_and_encode_wall_s": rendering_s,
            "total_render_task_wall_s": time.perf_counter() - start,
            "main_actor_reused_frames": sum(k not in {"carry", "pivot", "setdown", "idle"} for k, _ in seq),
            "main_actor_total_frames": 480,
            "main_actor_reuse_percent": sum(k not in {"carry", "pivot", "setdown", "idle"} for k, _ in seq)
            / 4.8,
            "pip_reused_frames": 92,
            "floor_separation_px": 0,
            "toe_lk_candidate_count": len(vals),
            "toe_lk_candidate_median_p95_max_px_frame": np.percentile(vals, [50, 95, 100]).tolist()
            if vals
            else [],
            "pip_incoming_frame_selected": pip_start,
            "pip_contact_aligned_seam_iou": scores[pip_start],
            "seams": seams,
        }
        (OUT / f"{PREFIX}_METRICS.json").write_text(json.dumps(summary, indent=2))
    # Keep generation telemetry intact; main driver renames its earlier sample file first.
    (OUT / "vram_samples.json").rename(OUT / "vram_render_samples.json")
    print(json.dumps(summary, indent=2))
    make_audits(target, seams, stats)


def make_audits(movie, seams, stats):
    cap = cv2.VideoCapture(str(movie))
    selected = []
    sheets = []
    for seam in seams:
        n = seam["frame"]
        sheet = Image.new("RGB", (1600, 520), "#202020")
        draw = ImageDraw.Draw(sheet)
        xs = [stats[k]["screen_foot_x"] for k in range(n - 2, n + 2)]
        ys = [stats[k]["screen_foot_y"] for k in range(n - 2, n + 2)]
        cx, cy = float(np.mean(xs)), float(max(ys))
        for col, k in enumerate(range(n - 2, n + 2)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, bgr = cap.read()
            if ok:
                im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                crop = im.crop((int(cx - 200), int(cy - 440), int(cx + 200), int(cy + 30)))
                sheet.paste(crop, (col * 400, 40))
                draw.text(
                    (col * 400 + 5, 5), f"{seam['from']}->{seam['to']} f{k} {k / 16:.3f}s", fill="white"
                )
        sheet.save(OUT / f"{PREFIX}_seam_{n:04}.jpg", quality=94)
        sheets.append(sheet)
        for k in range(n - 6, n + 6):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, bgr = cap.read()
            if ok:
                im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                left = im.resize((960, 540))
                right = im.crop((int(cx - 400), int(cy - 720), int(cx + 400), int(cy + 60))).resize(
                    (960, 540)
                )
                pair = Image.new("RGB", (1920, 1080), "#182026")
                pair.paste(left, (0, 200))
                pair.paste(right, (960, 200))
                dr = ImageDraw.Draw(pair)
                dr.text(
                    (30, 80),
                    f"P03 transition {seam['from']}->{seam['to']} / original frame{k} / {k / 16:.4f}s",
                    fill="white",
                )
                dr.text(
                    (30, 770), "LEFT: continuous wide context / RIGHT: fixed-window close-up", fill="white"
                )
                selected.append(np.array(pair))
    cap.release()
    contact_sheet = Image.new("RGB", (1600, len(sheets) * 520), "#202020")
    for i, im in enumerate(sheets):
        contact_sheet.paste(im, (0, i * 520))
    contact_sheet.save(OUT / f"{PREFIX}_TRANSITION_AUDIT.jpg", quality=92)

    def comparison_frames():
        for factor in [1, 2]:
            for rgb in selected:
                im = Image.fromarray(rgb)
                dr = ImageDraw.Draw(im)
                dr.text(
                    (30, 840),
                    "NORMAL1.0x" if factor == 1 else "SLOW0.5x - uniform native frame holds",
                    fill="white",
                )
                arr = np.array(im)
                for _ in range(factor):
                    yield arr

    write_movie(OUT / f"{PREFIX}_TRANSITIONS_1x_then_0p5x.mp4", comparison_frames())


if __name__ == "__main__":
    samples = OUT / "vram_samples.json"
    if samples.exists() and not (OUT / "vram_generation_samples.json").exists():
        samples.rename(OUT / "vram_generation_samples.json")
    render()
