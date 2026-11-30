"""Full-context P05 review media and measurement summaries; no repair/edit of candidate."""

from __future__ import annotations

import csv
import json
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from scripts.experiments.p05_paths import BASE, OUT, P04, PREFIX, ROOT
from scripts.experiments.performance_core import extract_contact_candidates
from scripts.experiments.resource_monitor import ResourceMonitor
from scripts.p05_scene_config import scene
from scripts.render_p03_stress import align_stage, pose, write_movie
from scripts.run_p03_stress_test import actor_alpha


def read(cap, n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, bgr = cap.read()
    if not ok:
        raise ValueError(f"Missing review frame {n}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def panel(frame, label, footer=""):
    canvas = Image.new("RGB", (1920, 1080), "#182026")
    canvas.paste(Image.fromarray(frame).resize((1600, 900)), (160, 80))
    d = ImageDraw.Draw(canvas)
    d.text((160, 30), label, fill="white")
    d.text((160, 1010), footer, fill="white")
    return np.array(canvas)


def baseline_contact():
    rows = list(csv.DictReader((BASE / "2026-11-28_LOV_P03_v001_FRAME_AUDIT.csv").open()))
    values = []
    for key in ["walk", "carry"]:
        directory = BASE / f"registered/{key}"
        meta = json.loads((directory / "meta.json").read_text())
        a = {
            "reg": meta["registration"],
            "frames": meta["frames"],
            "unit": meta["unit"],
            "mode": meta["mode"],
            "rgba": [np.array(Image.open(p)) for p in sorted(directory.glob("f_*.png"))],
        }
        relevant = [r for r in rows if r["clip"] == key]
        previous = None
        for row in relevant:
            i = int(row["source_frame"])
            im = a["rgba"][i]
            target = [float(row["world_foot_x"]), float(row["world_foot_y"])]
            m, _ = pose(a, i, align_stage(a, i, target))
            if previous:
                values += extract_contact_candidates(
                    previous[0][:, :, :3], im[:, :, :3], actor_alpha(im[:, :, 3]), previous[1], m, 925
                )
            previous = (im, m)
    return values


def quantiles(values):
    return {
        "count": len(values),
        "median": float(np.median(values)) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
        "max": float(max(values)) if values else None,
    }


def fit_tile(im, size):
    fitted = ImageOps.contain(im, size)
    canvas = Image.new("RGB", size, "#202830")
    canvas.paste(fitted, ((size[0] - fitted.width) // 2, (size[1] - fitted.height) // 2))
    return canvas


def run(sheets_only=False):
    started = time.perf_counter()
    metrics = json.loads((OUT / f"{PREFIX}_METRICS.json").read_text())
    seams = metrics["seams"]
    rows = list(csv.DictReader((OUT / f"{PREFIX}_FRAME_AUDIT.csv").open()))
    objects = json.loads((OUT / f"{PREFIX}_OBJECT_AUDIT.json").read_text())
    cap = cv2.VideoCapture(str(OUT / f"{PREFIX}_26s_1080p16_UNAPPROVED.mp4"))
    full = []
    for _ in range(416):
        ok, bgr = cap.read()
        if not ok:
            raise ValueError("Missing candidate frame")
        full.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    suffix = "_v002" if sheets_only else ""
    event_frames = [e["frame"] for e in metrics["ownership_events"]] + [273]
    windows = sorted(
        {i for t in event_frames + [s["frame"] for s in seams] for i in range(max(0, t - 8), min(416, t + 9))}
    )
    with ResourceMonitor(
        OUT / ("audit_layout_resources.json" if sheets_only else "audit_resources.json")
    ) as monitor:
        if not sheets_only:
            monitor.stage = "interaction_audit"

            def audit_frames():
                for slow in [False, True]:
                    for n in windows:
                        image = panel(
                            full[n],
                            f"P05 UNAPPROVED / {'0.5x slow' if slow else '1.0x native'} / frame {n} / {n / 16:.4f}s",
                            "Full continuous shot in candidate. Review reel samples every boundary and object event; repeated frames only for uniform slow motion.",
                        )
                        yield image
                        if slow:
                            yield image

            write_movie(OUT / f"{PREFIX}_INTERACTION_NORMAL_THEN_SLOW.mp4", audit_frames())
            monitor.stage = "matched_p04_comparison"
            old = cv2.VideoCapture(str(P04 / "2026-11-28_LOV_P04_v001_30s_1080p16_UNAPPROVED.mp4"))
            # Comparable identical source actions only, not a falsely matched full-scene A/B.
            intervals = [("pickup", 143, 94, 57), ("emotion", 388, 273, 57), ("idle", 445, 330, 35)]

            def matched():
                for key, start04, start05, count in intervals:
                    for i in range(count):
                        canvas = Image.new("RGB", (1920, 1080), "#182026")
                        canvas.paste(Image.fromarray(read(old, start04 + i)).resize((960, 540)), (0, 240))
                        canvas.paste(Image.fromarray(full[start05 + i]).resize((960, 540)), (960, 240))
                        d = ImageDraw.Draw(canvas)
                        d.text(
                            (30, 100), f"P04 accepted appearance baseline / {key} source {i}", fill="white"
                        )
                        d.text((990, 100), f"P05 UNAPPROVED / same {key} source {i}", fill="white")
                        d.text(
                            (30, 830),
                            "Same underlying native action frames; scene staging differs. New travel/release/Pip skills have no matched P04 counterpart.",
                            fill="white",
                        )
                        yield np.array(canvas)

            write_movie(OUT / f"{PREFIX}_MATCHED_P04_vs_P05.mp4", matched())
            old.release()
        monitor.stage = "contact_sheets"
        worst = sorted(seams, key=lambda s: s["screen_silhouette_iou"])[:6]
        sheet = Image.new("RGB", (1920, 6 * 330), "#202830")
        d = ImageDraw.Draw(sheet)
        for r, seam in enumerate(worst):
            t = seam["frame"]
            role = seam["actor"]
            for c, n in enumerate([t - 2, t - 1, t, t + 1]):
                row = next(x for x in rows if x["actor"] == role and int(x["frame"]) == n)
                x = float(row["screen_foot_x"])
                y = float(row["screen_foot_y"])
                crop = Image.fromarray(full[n]).crop((int(x - 230), int(y - 430), int(x + 230), int(y + 20)))
                sheet.paste(fit_tile(crop, (460, 280)), (c * 480, r * 330 + 40))
                d.text((c * 480, r * 330 + 8), f"{role} {seam['from']}->{seam['to']} f{n}", fill="white")
        sheet.save(OUT / f"{PREFIX}_WORST_TRANSITIONS{suffix}.jpg", quality=95)
        # Raw native actor and final composite side-by-side: exposes anatomy as well as palette.
        spec = scene()
        intents = [i for i in spec.intents if i.actor == "main"] + [
            i for i in spec.intents if i.actor == "partner" and i.start_frame in {0, 273}
        ]
        registry = json.loads((ROOT / "docs/ASSET_REGISTRY.json").read_text())
        identity = Image.new("RGB", (2000, (len(intents) + 1) * 260), "#30343b")
        draw = ImageDraw.Draw(identity)
        canon = next(c for c in registry["characters"] if c["char_id"] == "char_b")
        ref = Image.open(canon["canonical_rgba"]).convert("RGBA")
        ref.thumbnail((450, 230))
        identity.paste(ref, (30, 20), ref)
        draw.text(
            (500, 70),
            "Canonical reference. All following rows: raw source vs composed samples; structural identity is UNVERIFIED.",
            fill="white",
        )
        partner_canon = next(c for c in registry["characters"] if c["char_id"] == "char_a")
        pref = Image.open(partner_canon["canonical_rgba"]).convert("RGBA")
        pref.thumbnail((180, 230))
        identity.paste(pref, (300, 20), pref)
        structure = []
        for r, intent in enumerate(intents, 1):
            directory = OUT / f"registered/{intent.skill}"
            count = min(
                intent.frames,
                len(list(directory.glob("f_*.png"))) - (1 if intent.skill == "partner_idle" else 0),
            )
            for j, index in enumerate([0, count // 2, count - 1]):
                raw = np.array(Image.open(directory / f"f_{index:04}.png"))
                yy, xx = np.where(actor_alpha(raw[:, :, 3]) > 128)
                x0, x1 = int(xx.min()), int(xx.max()) + 1
                y0, y1 = int(yy.min()), int(yy.max()) + 1
                actor = Image.fromarray(raw).crop((x0, y0, x1, y1))
                actor.thumbnail((270, 215))
                tile = Image.new("RGBA", (290, 220), "#72665c")
                tile.alpha_composite(actor, ((290 - actor.width) // 2, 220 - actor.height))
                identity.paste(tile.convert("RGB"), (j * 660, r * 260 + 30))
                n = intent.start_frame + index
                row = next(x for x in rows if x["actor"] == intent.actor and int(x["frame"]) == n)
                x, y = float(row["screen_foot_x"]), float(row["screen_foot_y"])
                final = Image.fromarray(full[n]).crop((int(x - 180), int(y - 440), int(x + 180), int(y + 10)))
                identity.paste(fit_tile(final, (290, 220)), (j * 660 + 300, r * 260 + 30))
                draw.text(
                    (j * 660, r * 260 + 6),
                    f"{intent.skill} source{index} / raw left, final right",
                    fill="white",
                )
                gray = cv2.cvtColor(raw[y0:y1, x0:x1, :3], cv2.COLOR_RGB2GRAY)
                edge = cv2.Canny(gray, 70, 140)
                structure.append(
                    {
                        "clip": intent.skill,
                        "source_frame": index,
                        "bbox_aspect": (x1 - x0) / (y1 - y0),
                        "upper_third_edge_fraction": float(np.mean(edge[: max(1, len(edge) // 3)] > 0)),
                        "classification": "pose-confounded silhouette/edge proxies, not validated identity or anatomy scores",
                    }
                )
        identity.save(OUT / f"{PREFIX}_IDENTITY_CONTINUITY{suffix}.jpg", quality=94)
        gaze = Image.new("RGB", (1920, 4 * 400), "#182026")
        gd = ImageDraw.Draw(gaze)
        event_selection = sorted(set(event_frames + [93, 150, 215, 272, 321, 415]))[:12]
        for j, n in enumerate(event_selection):
            r, c = divmod(j, 3)
            tile = Image.fromarray(full[n]).resize((640, 360))
            gaze.paste(tile, (c * 640, r * 400 + 30))
            owner = objects[n]["owner"]
            gd.text(
                (c * 640, r * 400 + 6),
                f"f{n} {n / 16:.3f}s / prop owner:{owner} / gaze intent only",
                fill="white",
            )
        gaze.save(OUT / f"{PREFIX}_OBJECT_GAZE_AUDIT{suffix}.jpg", quality=95)
        # Feet sheet uses actual final frames, no hand-selected repair.
        feet = Image.new("RGB", (1920, 4 * 230), "#202830")
        fd = ImageDraw.Draw(feet)
        for j, n in enumerate([37, 45, 53, 61, 69, 77, 85, 93, 159, 175, 191, 207]):
            row = next(x for x in rows if x["actor"] == "main" and int(x["frame"]) == n)
            x, y = float(row["screen_foot_x"]), float(row["screen_foot_y"])
            tile = Image.fromarray(full[n]).crop((int(x - 160), int(y - 95), int(x + 160), int(y + 45)))
            r, c = divmod(j, 3)
            feet.paste(fit_tile(tile, (620, 190)), (c * 640, r * 230 + 30))
            fd.text(
                (c * 640, r * 230 + 5),
                f"f{n} {row['clip']} / grounding gap {row['ground_gap_world_px']}",
                fill="white",
            )
        feet.save(OUT / f"{PREFIX}_FEET_AUDIT{suffix}.jpg", quality=95)
        candidate_contacts = [
            float(r["contact_LK_median_world_px"])
            for r in rows
            if r["actor"] == "main"
            and r["clip"] in {"approach", "carry_to"}
            and r["contact_LK_median_world_px"]
        ]
        baseline = baseline_contact()
        raw_candidate_contacts = metrics.pop("foot_LK_p05_individual_candidates_world_px_per_frame", [])
        metrics["foot_LK_p05_individual_candidates_world_px_per_frame"] = (
            raw_candidate_contacts
            if isinstance(raw_candidate_contacts, dict)
            else quantiles(raw_candidate_contacts)
        )
        gap = [float(r["ground_gap_world_px"]) for r in rows if r["actor"] == "main"]
        metrics["foot_LK_baseline_p03_individual_candidates_world_px_per_frame"] = quantiles(baseline)
        metrics["foot_LK_p05_per_frame_medians_world_px_per_frame"] = quantiles(candidate_contacts)
        metrics["foot_LK_comparison_caveat"] = (
            "Different action assets, paths and visibility; Individual-corner statistics use the same LK test; additional P05 per-frame medians are separate. Directional diagnosis only; no percentage improvement claim. No verified stance classifier."
        )
        metrics["main_ground_gap_world_px"] = quantiles(gap)
        metrics["max_actor_overlap_screen_pixels"] = max(x["actor_mask_overlap_pixels"] for x in objects)
        metrics["structural_proxies"] = structure
        metrics["layout_audit_wall_s" if sheets_only else "audit_wall_s"] = time.perf_counter() - started
        (OUT / f"{PREFIX}_METRICS.json").write_text(json.dumps(metrics, indent=2))
    cap.release()
    print(json.dumps({"audit_wall_s": time.perf_counter() - started, "seams": len(seams)}), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--sheets-only", action="store_true")
    run(parser.parse_args().sheets_only)
