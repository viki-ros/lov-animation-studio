"""Isolated native-cadence stitch/grounding experiment; no production engine changes.

CPU orchestration plus an offline-only BiRefNet worker. Existing baseline files are read-only.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "output"
OUT = DATA / "motion_p02_stitch_grounding_v1"
PY_GPU = ROOT.parent / "yt_autopilot/.studio_ai_venv/bin/python"
FPS = 16
SIZE = (1920, 1080)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def silhouette(alpha: np.ndarray) -> dict:
    ys, xs = np.where(alpha >= 128)
    if len(xs) < 30:
        raise ValueError("Empty silhouette")
    bottom = ys >= ys.max() - max(2, int((ys.max() - ys.min()) * 0.03))
    return {
        "foot": [float(np.median(xs[bottom])), float(ys.max())],
        "height": int(ys.max() - ys.min() + 1),
        "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
    }


def alpha_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = a >= 128, b >= 128
    return float(np.count_nonzero(aa & bb) / max(1, np.count_nonzero(aa | bb)))


def temporal_alpha(rgb: list[np.ndarray], alphas: list[np.ndarray]) -> list[np.ndarray]:
    """Motion-aligned, gated .15/.70/.15 alpha votes; endpoints stay exactly unchanged.

    Flow transports mask confidence only: never synthesizes or warps RGB frames.
    Disagreeing/occluded edges fall back to current confidence rather than ghost trails.
    """
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgb]
    yy, xx = np.indices(alphas[0].shape, dtype=np.float32)
    result = [a.copy() for a in alphas]
    for i in range(1, len(alphas) - 1):
        current = alphas[i].astype(np.float32)
        total, weight = current * 0.70, np.full(current.shape, 0.70, np.float32)
        for j in (i - 1, i + 1):
            flow = cv2.calcOpticalFlowFarneback(gray[i], gray[j], None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mx, my = xx + flow[:, :, 0], yy + flow[:, :, 1]
            warped = cv2.remap(alphas[j], mx, my, cv2.INTER_LINEAR).astype(np.float32)
            warped_gray = cv2.remap(gray[j], mx, my, cv2.INTER_LINEAR).astype(np.float32)
            agree = (np.abs(warped - current) <= 48) & (np.abs(warped_gray - gray[i]) <= 20)
            vote = agree.astype(np.float32) * 0.15
            total += warped * vote
            weight += vote
        # Keep solid interior and empty exterior, allow only small confidence changes at edges.
        estimate = np.clip(total / weight, current - 16, current + 16)
        result[i] = np.rint(np.where((current > 8) & (current < 247), estimate, current)).astype(np.uint8)
    return result


def select_sequence() -> list[tuple[str, int]]:
    # 31 walk + 29 bridge + 24 emotion = 84 frames / 16 = 5.25s.
    return (
        [("walk", i) for i in range(26, 57)]
        + [("bridge", i) for i in range(29)]
        + [("emotion", i) for i in range(24)]
    )


def worker(jobs_path: Path) -> None:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    from lov_anim.director import unload_gemma
    from scripts.extract_motion_assets import _segment_one

    unload_gemma()
    model = (
        AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet", trust_remote_code=True, local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    tfm = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    try:
        for job in json.loads(jobs_path.read_text()):
            output = Path(job["npz"])
            if output.exists():
                continue
            clip = _segment_one(model, tfm, next(model.parameters()).dtype, Path(job["native"]))
            if len(clip["rgb"]) != job["count"] or abs(clip["fps"] - FPS) > 1e-5:
                raise ValueError("Native recovery has unexpected cadence/count")
            np.savez(output, rgb=np.array(clip["rgb"]), alpha=np.array(clip["alphas"]))
            print(f"[P02] segmented {job['id']}: {len(clip['rgb'])} native frames", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def camera(keys: list[dict], t: float) -> dict:
    if t <= keys[0]["t"]:
        return keys[0]
    if t >= keys[-1]["t"]:
        return keys[-1]
    for a, b in pairwise(keys):
        if a["t"] <= t <= b["t"]:
            u = (t - a["t"]) / (b["t"] - a["t"])
            u = u * u * (3 - 2 * u)
            return {k: a[k] + (b[k] - a[k]) * u for k in ("x", "y", "zoom")}
    raise ValueError("Camera keys not sorted")


def mid_matrix(cam: dict) -> np.ndarray:
    z = cam["zoom"]
    return np.array([[z, 0, 960 - z * (960 + cam["x"])], [0, z, 540 - z * (540 + cam["y"])]], np.float32)


def contact_shadow(alpha: np.ndarray, matrix: np.ndarray, ground_y: float, cam: dict) -> np.ndarray:
    """Project the lowest opaque paws, not the whole body, onto the ground plane."""
    feet = silhouette(alpha)
    bottom = feet["box"][3]
    profile = np.max(alpha[max(0, bottom - 3) : bottom + 1], axis=0).astype(np.float32) / 255
    profile[profile < 0.5] = 0
    foot_world_y = float(matrix[1, 1] * bottom + matrix[1, 2])
    lift = max(0.0, ground_y - foot_world_y)
    fade = math.exp(-lift / 6.0)
    if fade < 0.005:
        return np.zeros((1080, 1920), np.float32)
    # Shadow is a thin source-alpha projection with a modest near-ground penumbra.
    local = np.zeros((7, len(profile)), np.float32)
    local[3] = profile * 0.42 * fade
    projection = np.array([[matrix[0, 0], 0, matrix[0, 2]], [0, 1, ground_y - 2.0]], np.float32)
    world = cv2.warpAffine(local, projection, SIZE, flags=cv2.INTER_LINEAR)
    screen = cv2.warpAffine(world, mid_matrix(cam), SIZE, flags=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(screen, (13, 9), 1.5)


def frame_pose(asset: dict, index: int, stage: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray]:
    reg, frame = asset["registration"], asset["frames"][index]
    unit = asset["unit"]
    root = frame["root_x_px"]
    initial = asset["frames"][first]["root_x_px"]
    root_x = stage[0] - unit * (root - initial) if asset["mode"] == "walk" else stage[0]
    anchor_x = reg["anchor_px"][0] if asset["mode"] == "stationary" else root
    matrix = np.array(
        [[-unit, 0, root_x + anchor_x * unit], [0, unit, stage[1] - reg["anchor_px"][1] * unit]], np.float32
    )
    foot = np.array(silhouette(asset["rgba"][index][:, :, 3])["foot"])
    world = matrix[:, :2] @ foot + matrix[:, 2]
    return matrix, world


def aligned_stage(asset: dict, first: int, target: np.ndarray) -> np.ndarray:
    _, foot = frame_pose(asset, first, np.zeros(2), first)
    return target - foot


def toe_drift(
    rgbs: list[np.ndarray],
    alphas: list[np.ndarray],
    matrices: list[np.ndarray],
    cams: list[dict],
    ground_y: float,
    fps: float,
) -> dict:
    values, accepted = [], []
    for n in range(1, len(rgbs)):
        a = alphas[n - 1]
        bottom = silhouette(a)["box"][3]
        mask = np.zeros_like(a)
        mask[max(0, bottom - 16) :] = (a[max(0, bottom - 16) :] > 200) * 255
        g0, g1 = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgbs[n - 1 : n + 1]]
        points = cv2.goodFeaturesToTrack(g0, 20, 0.03, 3, mask=mask)
        if points is None:
            continue
        q, ok, errors = cv2.calcOpticalFlowPyrLK(g0, g1, points, None, winSize=(15, 15), maxLevel=2)
        if q is None:
            continue
        for p0, p1, valid, err in zip(points[:, 0], q[:, 0], ok[:, 0], errors[:, 0], strict=True):
            # Time-normalized equivalent to diagnostic threshold 0.6px at24fps.
            if not valid or err > 15 or abs(p1[1] - p0[1]) * fps > 14.4:
                continue
            v0 = matrices[n - 1][:, :2] @ p0 + matrices[n - 1][:, 2]
            v1 = matrices[n][:, :2] @ p1 + matrices[n][:, 2]
            if abs(v0[1] - ground_y) > 22:
                continue
            drift = float(np.linalg.norm(v1 - v0) * cams[n]["zoom"])
            values.append(drift)
            accepted.append({"frame": n, "drift_px": drift, "drift_px_s": drift * fps})
    if not values:
        raise ValueError("No candidate planted toe tracks")
    return {
        "n": len(values),
        "median_px_frame": float(np.median(values)),
        "p95_px_frame": float(np.percentile(values, 95)),
        "max_px_frame": float(max(values)),
        "median_px_s": float(np.median(values) * fps),
        "p95_px_s": float(np.percentile(values, 95) * fps),
        "max_px_s": float(max(values) * fps),
        "tracks": accepted,
    }


def edge_mad(rgbs: list[np.ndarray], alphas: list[np.ndarray]) -> dict:
    residual = []
    yy, xx = np.indices(alphas[0].shape, dtype=np.float32)
    for i in range(1, len(alphas)):
        g0, g1 = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in rgbs[i - 1 : i + 1]]
        flow = cv2.calcOpticalFlowFarneback(g1, g0, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        warped = cv2.remap(alphas[i - 1], xx + flow[:, :, 0], yy + flow[:, :, 1], cv2.INTER_LINEAR)
        solid = (alphas[i] >= 128).astype(np.uint8)
        band = cv2.dilate(solid, np.ones((5, 5), np.uint8)) - cv2.erode(solid, np.ones((5, 5), np.uint8))
        residual.append(float(np.abs(alphas[i].astype(float) - warped.astype(float))[band > 0].mean() / 255))
    return {
        "median": float(np.median(residual)),
        "p95": float(np.percentile(residual, 95)),
        "per_frame": residual,
    }


def main(resume: bool) -> None:
    from lov_anim.director import unload_gemma
    from lov_anim.motion_assets import measure_silhouette, registration_plan
    from scripts.extract_motion_assets import _decontaminate_rgba

    OUT.mkdir(parents=True, exist_ok=True)
    final = OUT / "LOV_P02_barnaby_5s_1080p_UNAPPROVED.mp4"
    if final.exists() and not resume:
        raise FileExistsError("Experiment output exists; use --resume for intentional continuation")
    sources = {
        "walk": DATA / "char_anim_benchmark/walk_C_wan_direct.mp4",
        "bridge": DATA / "motion_graph_benchmark/generated_transitions/barnaby_side_profile_to_front_3q.mp4",
        "emotion": DATA / "char_anim_benchmark/05_emotion_C.mp4",
    }
    baseline = DATA / "motion_jitter_p0/mg_bench_10s_jitter_candidate.mp4"
    preserved = [*sources.values(), baseline, DATA / "motion_graph_benchmark/mg_bench_10s_v1.mp4"]
    before_hashes = {str(p): digest(p) for p in preserved}
    jobs = []
    for key, source in sources.items():
        native = OUT / f"{key}_native16.mkv"
        if not native.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-n",
                    "-i",
                    str(source),
                    "-vf",
                    "fps=16",
                    "-an",
                    "-c:v",
                    "ffv1",
                    str(native),
                ],
                check=True,
            )
        jobs.append(
            {
                "id": key,
                "source": str(source),
                "native": str(native),
                "npz": str(OUT / f"{key}_segmentation.npz"),
                "count": 29 if key == "bridge" else 57,
            }
        )
    job_path = OUT / "jobs.json"
    job_path.write_text(json.dumps(jobs, indent=2))
    if any(not Path(j["npz"]).exists() for j in jobs):
        unload_gemma()
        env = dict(
            os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONPATH=f"{ROOT}:{ROOT / 'src'}"
        )
        subprocess.run(
            [str(PY_GPU), str(Path(__file__)), "--worker", str(job_path)], env=env, cwd=ROOT, check=True
        )
    clips = {}
    for job in jobs:
        data = np.load(job["npz"])
        rgb, raw = list(data["rgb"]), list(data["alpha"])
        smooth = temporal_alpha(rgb, raw)
        rgba = [_decontaminate_rgba(im, a) for im, a in zip(rgb, smooth, strict=True)]
        clips[job["id"]] = {"rgb_full": rgb, "raw": raw, "smooth": smooth, "full_rgba": rgba}
    canonical = float(
        np.median(
            [
                measure_silhouette(c["raw"][0])[5] - measure_silhouette(c["raw"][0])[3] + 1
                for c in clips.values()
            ]
        )
    )
    for key, clip in clips.items():
        mode = {"walk": "walk", "bridge": "in_place", "emotion": "stationary"}[key]
        reg, metadata = registration_plan(clip["smooth"], FPS, canonical, mode)
        x0, y0, x1, y1 = reg["union_box"]
        clip.update(
            registration=reg,
            frames=metadata,
            mode=mode,
            unit=374.4 / canonical * 1.05,
            rgba=[a[y0:y1, x0:x1] for a in clip["full_rgba"]],
        )
        asset_dir = OUT / "assets" / key
        asset_dir.mkdir(parents=True, exist_ok=True)
        for i, rgba in enumerate(clip["rgba"]):
            Image.fromarray(rgba).save(asset_dir / f"f_{i:04}.png")
        (asset_dir / "meta.json").write_text(
            json.dumps(
                {
                    "registration": reg,
                    "frames": metadata,
                    "fps": FPS,
                    "speed": 1,
                    "seam_s": 0,
                    "canonical_height_px": canonical,
                },
                indent=2,
            )
        )
    old_scene = json.loads((DATA / "motion_jitter_p0/candidate_scene.json").read_text())
    # Match initial P0 source time and foot staging, without retaining its truncated exit.
    reference_frame, offset = 31, 31 / 24
    old_clip = old_scene["actors"][1]["clips"][0]
    old_asset = old_scene["assets"][old_clip["asset_id"]]
    old_reg = old_asset["registration"]
    fm = old_asset["frames"][reference_frame]
    old_alpha = np.array(Image.open(Path(old_asset["dir_url"][7:]) / fm["file"]))[:, :, 3]
    old_foot = silhouette(old_alpha)["foot"]
    old_unit = old_reg["display_height_px"] / old_reg["canonical_height_px"] * old_clip["scale"]
    target = np.array(
        [
            old_clip["x_start"] - old_unit * (old_foot[0] - old_asset["frames"][0]["root_x_px"]),
            old_clip["y_ground"] + old_unit * (old_foot[1] - old_reg["anchor_px"][1]),
        ]
    )
    stage = aligned_stage(clips["walk"], 26, target)
    sequence = select_sequence()
    ground = float(target[1])
    floor = np.array(Image.open(DATA / "engines_v3/engine2_environment/env_main_1080p.png").convert("RGB"))
    frames_dir = OUT / "frames"
    frames_dir.mkdir(exist_ok=True)
    states, rendered_masks, worlds = [], [], []
    previous_key, previous_world = "walk", target
    for n, (key, index) in enumerate(sequence):
        asset = clips[key]
        first = 26 if key == "walk" else 0
        if key != previous_key:
            stage = aligned_stage(asset, first, previous_world)
        matrix, world = frame_pose(asset, index, stage, first)
        cam = camera(old_scene["camera"], offset + n / FPS)
        bg = (
            cv2.warpAffine(
                floor, mid_matrix(cam), SIZE, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            ).astype(np.float32)
            / 255
        )
        rgba = asset["rgba"][index]
        shadow = contact_shadow(rgba[:, :, 3], matrix, ground, cam)
        bg *= 1 - shadow[:, :, None]
        # Restrained color match, no warm glow and no separate parallax floor layers.
        rgb = rgba[:, :, :3].astype(np.float32) / 255
        luma = rgb @ np.array([0.299, 0.587, 0.114])
        rgb = np.clip(((luma[:, :, None] + (rgb - luma[:, :, None]) * 0.98) - 0.5) * 1.02 + 0.5, 0, 1) * 0.96
        alpha = rgba[:, :, 3].astype(np.float32) / 255
        transform = (np.vstack([mid_matrix(cam), [0, 0, 1]]) @ np.vstack([matrix, [0, 0, 1]]))[:2]
        warped_a = cv2.warpAffine(alpha, transform.astype(np.float32), SIZE, flags=cv2.INTER_LINEAR)
        warped_rgb = cv2.warpAffine(
            rgb * alpha[:, :, None], transform.astype(np.float32), SIZE, flags=cv2.INTER_LINEAR
        )
        final_rgb = np.clip((warped_rgb + bg * (1 - warped_a[:, :, None])) * 255, 0, 255).astype(np.uint8)
        Image.fromarray(final_rgb).save(frames_dir / f"f_{n:04}.png")
        rendered_masks.append(np.rint(warped_a * 255).astype(np.uint8))
        worlds.append(world.tolist())
        states.append(
            {
                "frame": n,
                "clip": key,
                "source_frame": index,
                "world_foot": world.tolist(),
                "matrix": matrix.tolist(),
                "camera": cam,
                "seam_s": 0,
                "active_sprites": 1,
            }
        )
        previous_key, previous_world = key, world
    if not final.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-framerate",
                "16",
                "-i",
                str(frames_dir / "f_%04d.png"),
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                str(final),
            ],
            check=True,
        )
    # All diagnostics are saved before any comparison encoding; nothing claims artistic approval.
    seams = []
    for n in (31, 60):
        left, right = states[n - 1], states[n]
        aa, bb = rendered_masks[n - 1], rendered_masks[n]
        sa, sb = silhouette(aa), silhouette(bb)
        v0 = np.array(worlds[n - 1]) - worlds[n - 2]
        v1 = np.array(worlds[n]) - worlds[n - 1]
        ca = clips[left["clip"]]["full_rgba"][left["source_frame"]][:, :, 3]
        cb = clips[right["clip"]]["full_rgba"][0][:, :, 3]
        pa, pb = silhouette(ca), silhouette(cb)
        delta = np.array(pa["foot"]) - pb["foot"]
        aligned = cv2.warpAffine(
            cb, np.array([[1, 0, delta[0]], [0, 1, delta[1]]], np.float32), (832, 480), flags=cv2.INTER_LINEAR
        )
        prior_screen = np.array(silhouette(rendered_masks[n - 2])["foot"])
        screen_v0 = np.array(sa["foot"]) - prior_screen
        screen_v1 = np.array(sb["foot"]) - sa["foot"]
        seams.append(
            {
                "from": left["clip"],
                "to": right["clip"],
                "output_frame": n,
                "seconds": n / FPS,
                "precomposition_source_foot_delta": (np.array(pb["foot"]) - pa["foot"]).tolist(),
                "precomposition_height_delta": pb["height"] - pa["height"],
                "precomposition_iou": alpha_iou(ca, cb),
                "foot_aligned_source_iou": alpha_iou(ca, aligned),
                "world_foot_delta": (np.array(worlds[n]) - worlds[n - 1]).tolist(),
                "world_velocity_before": v0.tolist(),
                "world_velocity_after": v1.tolist(),
                "world_velocity_delta": (v1 - v0).tolist(),
                "screen_foot_delta": (np.array(sb["foot"]) - sa["foot"]).tolist(),
                "screen_velocity_before": screen_v0.tolist(),
                "screen_velocity_after": screen_v1.tolist(),
                "screen_velocity_delta": (screen_v1 - screen_v0).tolist(),
                "screen_height_delta": sb["height"] - sa["height"],
                "screen_height_pct": 100 * (sb["height"] - sa["height"]) / sa["height"],
                "screen_iou": alpha_iou(aa, bb),
                "scale_factor_delta": 0,
            }
        )
    native_walk = clips["walk"]
    walk_states = states[:31]
    walk_matrices = [np.array(s["matrix"], np.float32) for s in walk_states]
    walk_rgbs = [a[:, :, :3] for a in native_walk["rgba"][26:57]]
    walk_alphas = [a[:, :, 3] for a in native_walk["rgba"][26:57]]
    drift = toe_drift(walk_rgbs, walk_alphas, walk_matrices, [s["camera"] for s in walk_states], ground, FPS)
    # P0 baseline equivalent source interval (1.625s to its truncated 2.875s).
    old = old_asset
    baseline_rgbs, baseline_alphas, baseline_matrices, baseline_cams = [], [], [], []
    for index in range(31, 56):
        arr = np.array(Image.open(Path(old["dir_url"][7:]) / old["frames"][index]["file"]))
        baseline_rgbs.append(arr[:, :, :3])
        baseline_alphas.append(arr[:, :, 3])
        baseline_matrices.append(
            np.array(
                [
                    [-old_unit, 0, old_clip["x_start"] + old_unit * old["frames"][0]["root_x_px"]],
                    [0, old_unit, old_clip["y_ground"] - old_unit * old_reg["anchor_px"][1]],
                ],
                np.float32,
            )
        )
        baseline_cams.append(camera(old_scene["camera"], index / 24))
    old_ground = float(old_clip["y_ground"])
    p0_drift = toe_drift(baseline_rgbs, baseline_alphas, baseline_matrices, baseline_cams, old_ground, 24)
    # Re-evaluate native subset over common source-time support, before the original P0 truncation.
    common_count = 21  # native26..46; source1.625..2.875s
    common = toe_drift(
        walk_rgbs[:common_count],
        walk_alphas[:common_count],
        walk_matrices[:common_count],
        [s["camera"] for s in walk_states[:common_count]],
        ground,
        FPS,
    )
    edge = {}
    for key, asset in clips.items():
        raw_export = [
            _decontaminate_rgba(im, a)[:, :, 3] for im, a in zip(asset["rgb_full"], asset["raw"], strict=True)
        ]
        edge[key] = {
            "raw": edge_mad(asset["rgb_full"], raw_export),
            "stabilized": edge_mad(asset["rgb_full"], [a[:, :, 3] for a in asset["full_rgba"]]),
        }
    # Lowest-contact vs broad median root comparison. Root cancellation is algebraically invariant.
    roots = {}
    for band in (0.03, 0.15):
        trace = []
        for rgba in native_walk["rgba"][26:57]:
            ys, xs = np.where(rgba[:, :, 3] >= 128)
            trace.append(float(np.median(xs[ys >= ys.max() - max(2, int((ys.max() - ys.min()) * band))])))
        roots[str(band)] = {
            "rms_second_difference_source_px": float(np.sqrt(np.mean(np.diff(trace, n=2) ** 2))),
            "trace": trace,
        }
    (OUT / "diagnostics.json").write_text(
        json.dumps(
            {
                "human_approved": False,
                "fps": FPS,
                "frames": len(sequence),
                "duration_s": len(sequence) / FPS,
                "canonical_height": canonical,
                "seams": seams,
                "native_walk_toe_drift": drift,
                "native_common_toe_drift": common,
                "p0_common_toe_drift": p0_drift,
                "alpha_edges": edge,
                "root_estimators": roots,
                "floor_far_mid_separation_px": 0.0,
                "floor_mode": "one original plate, one mid transform",
                "preserved_hashes": before_hashes,
                "states": states,
            },
            indent=2,
        )
    )
    comparison = OUT / "LOV_P02_barnaby_5s_BEFORE_vs_AFTER.mp4"
    if not comparison.exists():
        font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        filters = (
            "[0:v]trim=start_frame=31:end_frame=157,setpts=PTS-STARTPTS,fps=48,scale=960:540,"
            f"drawtext=fontfile={font}:text='BEFORE P0 - original chronology':x=16:y=18:fontsize=22:"
            "fontcolor=white:box=1:boxcolor=black@0.7[l];"
            "[1:v]setpts=PTS-STARTPTS,fps=48,scale=960:540,"
            f"drawtext=fontfile={font}:text='AFTER P0.2 - native16 - UNAPPROVED':x=16:y=18:fontsize=22:"
            "fontcolor=white:box=1:boxcolor=black@0.7[r];[l][r]hstack=inputs=2,tpad=stop_mode=clone:stop_duration=0.125,trim=end_frame=252,setpts=PTS-STARTPTS,split[n][s];"
            f"[n]drawtext=fontfile={font}:text='NORMAL 1.0x':x=16:y=500:fontsize=24:fontcolor=white[n1];"
            "[s]setpts=2*(PTS-STARTPTS),fps=48,tpad=stop_mode=clone:stop_duration=0.125,trim=end_frame=504,"
            f"drawtext=fontfile={font}:text='SLOW MOTION 0.5x':x=16:y=500:fontsize=24:fontcolor=white[s1];"
            "[n1][s1]concat=n=2:v=1:a=0[v]"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-i",
                str(baseline),
                "-i",
                str(final),
                "-filter_complex",
                filters,
                "-map",
                "[v]",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                str(comparison),
            ],
            check=True,
        )
    if any(digest(Path(p)) != value for p, value in before_hashes.items()):
        raise RuntimeError("A baseline source was unexpectedly changed")
    print(json.dumps({"candidate": str(final), "comparison": str(comparison), "seams": seams}, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        main(args.resume)
