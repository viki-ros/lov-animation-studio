"""Isolated P0.4 same-timeline CPU appearance experiment. Never invokes generation."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from scripts.experiments.appearance_core import (
    bounded_offsets,
    edge_premultiply,
    lab,
    likelihoods,
    material_statistics,
    normalize,
    painted_shadow,
    propagate_probabilities,
    relight,
    robust_prototype,
)
from scripts.render_p03_stress import align_stage, pose, prop_only, timeline, write_movie
from scripts.run_p02_stitch_grounding_test import alpha_iou, mid_matrix
from scripts.run_p03_stress_test import actor_alpha

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "benchmarks/2026-11-28_P03_v001"
OUT = ROOT / "benchmarks/2026-11-28_P04_v001"
DATA = ROOT.parent / "output"
PREFIX = "2026-11-28_LOV_P04_v001"
CAM = {"x": 0, "y": 0, "zoom": 1.04}


class RunMonitor:
    def __init__(self):
        self.stage = "start"
        self.started = time.perf_counter()
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            try:
                value = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                )
                self.samples.append(
                    {
                        "elapsed_s": time.perf_counter() - self.started,
                        "stage": self.stage,
                        "whole_device_mib": float(value.splitlines()[0]),
                    }
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(4)
        (OUT / f"{PREFIX}_VRAM.json").write_text(json.dumps(self.samples, indent=2))


def references():
    registry = json.loads((ROOT / "docs/ASSET_REGISTRY.json").read_text())
    by_id = {c["char_id"]: c for c in registry["characters"]}
    # Material contract derives from already-approved canonical rig parts, not patches
    # to individual action frames. No RGB color or per-frame coordinate is entered.
    specs = {
        "main": (
            "char_b",
            [
                ("fur", "left_arm.png", "middle", 1),
                ("apron", "torso.png", "middle", 1),
                ("skin", "head.png", "light", 1),
                ("accessories", None, "warm", 0),
                ("ink", None, "dark", 0),
                ("highlights", None, "light", 0),
            ],
        ),
        "second": (
            "char_a",
            [
                ("coat", "torso.png", "middle", 1),
                ("wings", "left_appendage.png", "middle", 1),
                ("skin", "head.png", "middle", 1),
                ("accessories", None, "warm", 0),
                ("ink", None, "dark", 0),
            ],
        ),
    }
    result, contract = {}, {}
    for actor, (cid, materials) in specs.items():
        entry = by_id[cid]
        reference = np.array(Image.open(entry["canonical_rgba"]).convert("RGBA"))
        values, sources = [], []
        for name, part, selection, editable in materials:
            path = Path(entry["semantic_rig_dir"]) / part if part else Path(entry["canonical_rgba"])
            rgba = np.array(Image.open(path).convert("RGBA"))
            # Protected highlight prototype uses the brightest canonical pixels, not skin.
            if name == "highlights":
                v = lab(reference[:, :, :3])
                valid = reference[:, :, 3] > 220
                proto = np.median(v[valid & (v[:, :, 0] >= np.percentile(v[valid, 0], 99.7))], axis=0)
            else:
                proto = robust_prototype(rgba, selection)
            values.append(proto)
            sources.append(
                {
                    "material": name,
                    "source": str(path),
                    "selection": selection,
                    "editable": bool(editable),
                    "canonical_lab": proto.tolist(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        result[actor] = {
            "names": [x[0] for x in materials],
            "prototypes": np.array(values),
            "editable": [x[3] for x in materials],
        }
        contract[actor] = {
            "character_id": cid,
            "canonical": entry["canonical_rgba"],
            "materials": sources,
            "anatomy_validation": "UNVERIFIED; existing human-confirmed structural drift cannot be repaired by palette processing",
            "production_eligible": False,
        }
    (OUT / f"{PREFIX}_CANONICAL_CONTRACT.json").write_text(json.dumps(contract, indent=2))
    return result


def load_and_fit(profiles):
    assets = {}
    phase_start = time.perf_counter()
    for key in sorted({k for k, _ in timeline()} | {"pip_hop", "pip_offer"}):
        p = BASE / "registered" / key
        meta = json.loads((p / "meta.json").read_text())
        actor = "second" if key.startswith("pip_") else "main"
        profile = profiles[actor]
        rgba = [np.array(Image.open(f)) for f in sorted(p.glob("f_*.png"))]
        probabilities, confidences, measured, counts = [], [], [], []
        old_rgb = old_p = None
        for im in rgba:
            prob, conf = likelihoods(im, profile["prototypes"])
            prob = propagate_probabilities(old_rgb, im[:, :, :3], old_p, prob)
            stats, n = material_statistics(im, prob, conf, profile["prototypes"])
            probabilities.append(prob.astype(np.float16))
            confidences.append(conf.astype(np.float16))
            measured.append(stats)
            counts.append(n)
            old_rgb, old_p = im[:, :, :3], prob
        estimates = bounded_offsets(np.array(measured), profile["prototypes"], profile["editable"])
        assets[key] = {
            "reg": meta["registration"],
            "frames": meta["frames"],
            "unit": meta["unit"],
            "mode": meta["mode"],
            "rgba": rgba,
            "actor": actor,
            "p": probabilities,
            "confidence": confidences,
            "measured": np.array(measured),
            "counts": counts,
            "offsets": estimates,
        }
        print(f"[P04] fitted {key} {len(rgba)}frames", flush=True)
    return assets, time.perf_counter() - phase_start


def compose(base, rgba, world_m, soften=True):
    cm = (np.vstack([mid_matrix(CAM), [0, 0, 1]]) @ np.vstack([world_m, [0, 0, 1]]))[:2].astype(np.float32)
    if soften:
        premul, a = edge_premultiply(rgba)
    else:
        a = rgba[:, :, 3].astype(np.float32) / 255
        premul = rgba[:, :, :3].astype(np.float32) / 255 * a[:, :, None]
    alpha = cv2.warpAffine(a, cm, (1920, 1080))
    color = cv2.warpAffine(premul, cm, (1920, 1080))
    return color + base * (1 - alpha[:, :, None]), alpha


def material_atlas(rgba, p, names, filename):
    palette = np.array(
        [[100, 180, 100], [190, 120, 60], [245, 207, 148], [235, 90, 55], [70, 70, 100], [245, 245, 245]],
        np.uint8,
    )
    labels = np.argmax(p, axis=2)
    colored = palette[labels]
    a = rgba[:, :, 3].astype(float) / 255
    tile = (colored * a[:, :, None] + 45 * (1 - a[:, :, None])).astype(np.uint8)
    im = Image.fromarray(rgba).convert("RGBA")
    left = Image.new("RGBA", im.size, "#404040")
    left.alpha_composite(im)
    sheet = Image.new("RGB", (rgba.shape[1] * 2, rgba.shape[0] + 60), "#202020")
    sheet.paste(left.convert("RGB"), (0, 40))
    sheet.paste(Image.fromarray(tile), (rgba.shape[1], 40))
    ImageDraw.Draw(sheet).text(
        (4, 4), "Probabilistic material hypotheses: " + ", ".join(names) + " (not ground truth)", fill="white"
    )
    sheet.save(filename, quality=94)


def run():
    start = time.perf_counter()
    candidate = OUT / f"{PREFIX}_30s_1080p16_UNAPPROVED.mp4"
    comparison = OUT / f"{PREFIX}_P03_vs_P04_30s.mp4"
    if candidate.exists() or comparison.exists():
        raise FileExistsError("Preserve output; use a new version")
    OUT.mkdir(parents=True, exist_ok=True)
    rows03 = list(csv.DictReader((BASE / "2026-11-28_LOV_P03_v001_FRAME_AUDIT.csv").open()))
    seq = timeline()
    with RunMonitor() as monitor:
        monitor.stage = "canonical_and_material_fit"
        profiles = references()
        assets, fit_s = load_and_fit(profiles)
        # Offline temporal smoothing of parameters only; no RGB averaging or ghost trails.
        offsets = gaussian_filter1d(
            np.array([assets[k]["offsets"][i] for k, i in seq]), 2.5, axis=0, mode="nearest"
        )
        pipseq = [("pip_hop", n - 388) if n < 445 else ("pip_offer", 3 + n - 445) for n in range(388, 480)]
        pipoffsets = gaussian_filter1d(
            np.array([assets[k]["offsets"][i] for k, i in pipseq]), 2.5, axis=0, mode="nearest"
        )
        mats, feet = [], []
        stage = align_stage(assets["walk"], 0, [-190, 925])
        previous = np.array([-190.0, 925.0])
        old = "walk"
        for key, i in seq:
            if key != old:
                stage = align_stage(assets[key], 0, previous)
            m, pf = pose(assets[key], i, stage)
            mats.append(m)
            feet.append(pf)
            old, previous = key, pf
        floor = np.array(
            Image.open(DATA / "engines_v3/engine2_environment/env_main_1080p.png").convert("RGB")
        )
        background = (
            cv2.warpAffine(floor, mid_matrix(CAM), (1920, 1080), borderMode=cv2.BORDER_REFLECT_101).astype(
                np.float32
            )
            / 255
        )
        lighting = json.loads((DATA / "perf_upgrade_v4/scene_perf_upgrade_v4.json").read_text())[
            "environment"
        ]["lighting"]
        keyxy = np.array(lighting["key_light_xy"]) * [1920, 1080]
        amb_lab = lab(np.array([[lighting["ambient_rgb"]]], np.uint8))[0, 0]
        key_lab = lab(np.array([[lighting["key_light_rgb"]]], np.uint8))[0, 0]
        preprop = prop_only(assets["pickup"]["rgba"][0])
        postprop = prop_only(assets["setdown"]["rgba"][-1], preprop)
        baseline = cv2.VideoCapture(str(BASE / "2026-11-28_LOV_P03_v001_30s_1080p16_UNAPPROVED.mp4"))
        audit = []
        metrics = []
        normalized_for_masks = {}
        comparison_frames = []
        monitor.stage = "normalize_relight_render"
        render_start = time.perf_counter()
        selected = (
            set(range(0, 480, 16))
            | {n + d for n in [57, 86, 143, 200, 249, 298, 331, 388, 445] for d in [-2, -1, 0, 1]}
            | {479}
        )
        (OUT / "frames").mkdir(exist_ok=True)

        def process_actor(a, i, delta, m, frame, role):
            profile = profiles[a["actor"]]
            p = a["p"][i].astype(np.float32)
            conf = a["confidence"][i].astype(np.float32)
            normalized = normalize(a["rgba"][i], p, conf, delta)
            stat, counts = material_statistics(normalized, p, conf, profile["prototypes"])
            before = a["measured"][i]
            for j, name in enumerate(profile["names"]):
                metrics.append(
                    {
                        "frame": frame,
                        "actor": role,
                        "material": name,
                        "trusted_pixels": counts[j],
                        "before_lab": before[j].tolist(),
                        "normalized_lab": stat[j].tolist(),
                        "target_lab": profile["prototypes"][j].tolist(),
                        "offset_lab": delta[j].tolist(),
                        "editable": bool(profile["editable"][j]),
                    }
                )
            response = np.einsum(
                "hwk,k->hw", p, np.array([0.85 if e else 0.35 for e in profile["editable"]], np.float32)
            )
            result = relight(normalized, m, keyxy, amb_lab, key_lab, response)
            if frame in {56, 142, 199, 248, 297, 330, 387, 444, 479} and role == "main":
                material_atlas(a["rgba"][i], p, profile["names"], OUT / f"{PREFIX}_material_f{frame:04}.jpg")
                normalized_for_masks[frame] = normalized
            return result

        def frames():
            for n, (key, i) in enumerate(seq):
                a = assets[key]
                m = mats[n]
                result = background.copy()
                if n < 143 or n >= 331:
                    prop, pm = (preprop, mats[143]) if n < 143 else (postprop, mats[330])
                    result, _ = compose(
                        result,
                        relight(prop, pm, keyxy, amb_lab, key_lab, np.ones(prop.shape[:2], np.float32) * 0.6),
                        pm,
                    )
                shadow = painted_shadow(actor_alpha(a["rgba"][i][:, :, 3]), m, 925, keyxy)
                shadow = cv2.warpAffine(shadow, mid_matrix(CAM), (1920, 1080))
                result *= 1 - shadow[:, :, None]
                actor = process_actor(a, i, offsets[n], m, n, "main")
                result, mask = compose(result, actor, m)
                original_cm = (np.vstack([mid_matrix(CAM), [0, 0, 1]]) @ np.vstack([m, [0, 0, 1]]))[
                    :2
                ].astype(np.float32)
                original_mask = cv2.warpAffine(a["rgba"][i][:, :, 3], original_cm, (1920, 1080))
                audit.append(
                    {
                        "frame": n,
                        "seconds": n / 16,
                        "clip": key,
                        "source_frame": i,
                        "world_foot_x": float(feet[n][0]),
                        "world_foot_y": float(feet[n][1]),
                        "trajectory_delta_vs_p03_px": float(
                            np.linalg.norm(
                                feet[n] - [float(rows03[n]["world_foot_x"]), float(rows03[n]["world_foot_y"])]
                            )
                        ),
                        "silhouette_iou_vs_p03": alpha_iou(
                            original_mask, np.rint(mask * 255).astype(np.uint8)
                        )
                        if np.any(original_mask >= 128)
                        else None,
                        "material_low_confidence_fraction": float(
                            np.mean(a["confidence"][i][a["rgba"][i][:, :, 3] > 220] < 0.6)
                        ),
                        "structural_identity": "UNRESOLVED_HUMAN_FLAGGED",
                        "production_eligible": False,
                    }
                )
                if n >= 388:
                    pk, pi = pipseq[n - 388]
                    pa = assets[pk]
                    pf = np.array(
                        [float(rows03[n]["pip_world_foot_x"]), float(rows03[n]["pip_world_foot_y"])]
                    )
                    pm, _ = pose(pa, pi, align_stage(pa, pi, pf))
                    sh = painted_shadow(actor_alpha(pa["rgba"][pi][:, :, 3]), pm, 925, keyxy)
                    result *= 1 - cv2.warpAffine(sh, mid_matrix(CAM), (1920, 1080))[:, :, None]
                    result, _ = compose(
                        result, process_actor(pa, pi, pipoffsets[n - 388], pm, n, "second"), pm
                    )
                final = np.clip(result * 255, 0, 255).astype(np.uint8)
                ok, bgr = baseline.read()
                if not ok:
                    raise ValueError("P03 baseline frame missing")
                # Matching-time split screen, no staging changes or frame selection.
                pair = Image.new("RGB", (1920, 1080), "#182026")
                pair.paste(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((960, 540)), (0, 220))
                pair.paste(Image.fromarray(final).resize((960, 540)), (960, 220))
                d = ImageDraw.Draw(pair)
                d.text((35, 100), f"P03 baseline / frame{n} {n / 16:.4f}s", fill="white")
                d.text(
                    (995, 100), "P04 material normalization + painted scene light (UNAPPROVED)", fill="white"
                )
                d.text(
                    (35, 810),
                    "Same camera, motion, scale and positions. Existing geometry/prop/gaze defects retained.",
                    fill="white",
                )
                comparison_frames.append(np.array(pair))
                if n in selected:
                    Image.fromarray(final).save(OUT / f"frames/f_{n:04}.jpg", quality=95)
                if n % 64 == 0:
                    print(f"[P04] render {n}/480", flush=True)
                yield final

        write_movie(candidate, frames())
        render_s = time.perf_counter() - render_start
        monitor.stage = "comparison_encode"
        comparison_start = time.perf_counter()
        write_movie(comparison, iter(comparison_frames))
        comparison_s = time.perf_counter() - comparison_start
        baseline.release()
        with (OUT / f"{PREFIX}_FRAME_AUDIT.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(audit[0]))
            w.writeheader()
            w.writerows(audit)
        (OUT / f"{PREFIX}_MATERIAL_METRICS.json").write_text(json.dumps(metrics, indent=2))
        summary = {
            "human_approved": False,
            "production_eligible": False,
            "frames": 480,
            "fps": 16,
            "duration_s": 30,
            "new_motion_frames": 0,
            "new_model_downloads": 0,
            "fit_wall_s": fit_s,
            "render_and_encode_wall_s": render_s,
            "comparison_encode_wall_s": comparison_s,
            "total_pipeline_wall_s": time.perf_counter() - start,
            "max_trajectory_delta_vs_p03_px": max(x["trajectory_delta_vs_p03_px"] for x in audit),
            "min_silhouette_iou_vs_p03": min(
                x["silhouette_iou_vs_p03"] for x in audit if x["silhouette_iou_vs_p03"] is not None
            ),
            "material_model": "canonical-part Lab likelihood; temporal posterior flow; confidence-gated bounded shifts; Gaussian-smoothed correction parameters",
            "structural_identity": "UNRESOLVED; palette processing cannot validate or repair anatomy",
            "lighting": lighting,
        }
        (OUT / f"{PREFIX}_SUMMARY.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    make_sheets()


def make_sheets():
    sheets = []
    for n in [56, 142, 199, 248, 297, 330, 387, 444, 479]:
        sheets.append(Image.open(OUT / f"{PREFIX}_material_f{n:04}.jpg").convert("RGB"))
    sheet = Image.new("RGB", (1600, len(sheets) * 440), "#202020")
    for j, im in enumerate(sheets):
        im.thumbnail((1600, 420))
        sheet.paste(im, (0, j * 440 + 20))
        ImageDraw.Draw(sheet).text(
            (5, j * 440 + 3), f"Frame{[56, 142, 199, 248, 297, 330, 387, 444, 479][j]}", fill="white"
        )
    sheet.save(OUT / f"{PREFIX}_MATERIAL_MASK_AUDIT.jpg", quality=94)
    baseline = cv2.VideoCapture(str(BASE / "2026-11-28_LOV_P03_v001_30s_1080p16_UNAPPROVED.mp4"))
    sheet = Image.new("RGB", (1920, 10 * 300), "#202020")
    for j, n in enumerate([48, 80, 128, 176, 224, 272, 320, 368, 432, 479]):
        baseline.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, bgr = baseline.read()
        assert ok
        after = Image.open(OUT / f"frames/f_{n:04}.jpg")
        r = list(csv.DictReader((BASE / "2026-11-28_LOV_P03_v001_FRAME_AUDIT.csv").open()))[n]
        x, y = float(r["screen_foot_x"]), float(r["screen_foot_y"])
        box = (int(x - 240), int(y - 510), int(x + 240), int(y + 20))
        for col, im in enumerate([Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), after]):
            crop = im.crop(box)
            crop.thumbnail((470, 270))
            sheet.paste(crop, (col * 480, j * 300 + 25))
            sheet.paste(im.resize((480, 270)), (960 + col * 480, j * 300 + 25))
        ImageDraw.Draw(sheet).text(
            (5, j * 300 + 5), f"f{n} {n / 16:.3f}s / P03 | P04 close-ups / P03 | P04 context", fill="white"
        )
    baseline.release()
    sheet.save(OUT / f"{PREFIX}_MATCHED_APPEARANCE_AUDIT.jpg", quality=94)


if __name__ == "__main__":
    run()
