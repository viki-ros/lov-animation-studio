"""Independent view audit of semantic-seeded LK versus the failed chroma driver."""

from __future__ import annotations

import json
import time

import numpy as np
from PIL import Image, ImageDraw

from scripts.experiments.p051.constraints import (
    GraspController,
    parse_point,
    semantic_hand_mask,
    track_points,
)
from scripts.experiments.p051.monitor import StageMonitor
from scripts.render_p03_stress import write_movie
from scripts.run_p051_isolated import OUT, P05, PREFIX


def point(record, key, extent=1000):
    return parse_point(record["answer"].get(key), record["crop"], extent)


def pair_error(a, b):
    return min(np.mean(np.linalg.norm(a - b, axis=1)), np.mean(np.linalg.norm(a - b[::-1], axis=1)))


def run():
    started = time.perf_counter()
    unit = 374.4 / 285 * 1.05
    original = json.loads((OUT / "semantic_observations.json").read_text())
    alternatives = json.loads((OUT / "observer_alternatives.json").read_text())
    legacy = json.loads((P05 / "PROP_SOURCE_OBSERVATIONS.json").read_text())
    protocol = []
    for r in original:
        if r["kind"] != "landmark":
            continue
        try:
            for key in ["left_hand", "right_hand", "pot_center"]:
                parse_point(r["answer"].get(key), r["crop"], 1)
            valid = True
        except ValueError:
            valid = False
        protocol.append({"id": r["id"], "requested_extent": 1, "valid_contract": valid})
    results = []
    render_data = {}
    for key in ["carry_to", "place"]:
        raw = np.load(P05 / f"segments/{key}.npz")
        rgb = raw["rgb"]
        alpha = raw["alpha"]
        seed = next(r for r in alternatives if r["id"] == f"{key}_driver_color_full_0")
        initial = [point(seed, k) for k in ["left_hand", "right_hand"]]
        if any(p is None for p in initial):
            results.append({"clip": key, "execution": "BLOCKED", "reason": "missing semantic driver hands"})
            continue
        tracks, valid = track_points(rgb, initial)
        observers = [r for r in alternatives if r.get("clip") == key and "observer" in r["view"]]
        audit = []
        for r in observers:
            i = r["frame"]
            hands = [point(r, k) for k in ["left_hand", "right_hand"]]
            pot = point(r, "pot_center")
            complete = all(p is not None for p in hands)
            error = float(pair_error(tracks[i], np.array(hands)) * unit) if complete else None
            avg = tracks[i].mean(0)
            pot_error = float(np.linalg.norm(avg - pot) * unit) if pot is not None else None
            independently_verified = bool(
                complete
                and error <= 5
                and r["answer"].get("both_hands_contact") is True
                and pot_error is not None
                and pot_error <= 5
                and np.all(valid[i])
            )
            audit.append(
                {
                    "frame": i,
                    "driver_hands_source": tracks[i].tolist(),
                    "independent_hands_source": [p.tolist() if p is not None else None for p in hands],
                    "independent_pot_source": pot.tolist() if pot is not None else None,
                    "cross_view_hand_disagreement_world_px": error,
                    "driver_grasp_vs_independent_pot_world_px": pot_error,
                    "independent_contact_statement": r["answer"].get("both_hands_contact"),
                    "independent_contact_verified": independently_verified,
                    "note": "VLM observer is independent of LK driver, not validated ground truth",
                }
            )
        errors = [
            a["cross_view_hand_disagreement_world_px"]
            for a in audit
            if a["cross_view_hand_disagreement_world_px"] is not None
        ]
        controller = GraspController((40, 40), (0, 0))
        first = audit[0]
        try:
            controller.grasp(
                0,
                "actor",
                tracks[0, 0] * unit,
                tracks[0, 1] * unit,
                first["independent_contact_statement"],
                np.array(first["independent_pot_source"]) * unit
                if first["independent_pot_source"] is not None
                else None,
            )
            execution = "PROPOSAL_ONLY"
        except ValueError as exc:
            execution = f"BLOCKED: {exc}"
        results.append(
            {
                "clip": key,
                "audit": audit,
                "execution": execution,
                "verified_observations": sum(a["independent_contact_verified"] for a in audit),
                "observer_frames": len(audit),
                "median_hand_disagreement_world_px": float(np.median(errors)) if errors else None,
                "max_hand_disagreement_world_px": max(errors) if errors else None,
                "LK_valid_point_fraction": float(np.mean(valid)),
                "placement_within5px_independently_validated": False,
                "hand_occlusion_validated": False,
                "grasp_release_validated": False,
            }
        )
        render_data[key] = (rgb, alpha, tracks, audit)
    metrics = {
        "protocol_0_to1": protocol,
        "protocol_invalid_count": sum(not p["valid_contract"] for p in protocol),
        "protocol_total": len(protocol),
        "explicit_0_to1000_results": results,
        "semantic_landmarks_reliable": False,
        "real_object_control_admitted": False,
        "independent_validation_method": "Held-out grayscale fixed-crop VLM observations vs color/full-frame VLM-seeded LK; same VLM model, not independent anatomical ground truth",
        "occlusion_support": "GrabCut semantic-seed mask proposal plus ordered alpha layers; reliable finger segmentation not achieved",
        "shadow_support": "P04 alpha-projected prop contact shadow requires an independently verified floor-contact observation; no such accepted placement in this experiment",
        "wall_s": time.perf_counter() - started,
    }
    (OUT / f"{PREFIX}_GRASP_AUDIT.json").write_text(json.dumps(metrics, indent=2))
    with StageMonitor(OUT / "grasp_render_resources.json") as monitor:
        monitor.stage = "carry_observation_comparison_4s"
        rgb, alpha, tracks, audit = render_data["carry_to"]
        meta = json.loads((P05 / "registered/carry_to/meta.json").read_text())
        ox, oy = meta["union_box"][:2]

        def frames():
            for i, im in enumerate(rgb):
                left = Image.fromarray(im)
                right = Image.fromarray(im)
                dl = ImageDraw.Draw(left)
                dr = ImageDraw.Draw(right)
                old = next(r for r in legacy if r["clip"] == "carry_to" and r["frame"] == i)
                x, y = old["x"] + ox, old["y"] + oy
                dl.ellipse((x - 12, y - 12, x + 12, y + 12), outline="red", width=3)
                for x, y in tracks[i]:
                    dr.ellipse((x - 9, y - 9, x + 9, y + 9), outline="cyan", width=3)
                obs = next((a for a in audit if a["frame"] == i), None)
                if obs:
                    for p in obs["independent_hands_source"]:
                        if p is not None:
                            x, y = p
                            dr.rectangle((x - 7, y - 7, x + 7, y + 7), outline="orange", width=3)
                canvas = Image.new("RGB", (1920, 1080), "#202830")
                draw = ImageDraw.Draw(canvas)
                canvas.paste(left.resize((960, 554)), (0, 200))
                canvas.paste(right.resize((960, 554)), (960, 200))
                draw.text((30, 130), "Legacy chroma observation (red): NOT authoritative", fill="white")
                draw.text(
                    (990, 130), "Semantic-seeded LK (cyan); independent view observer (orange)", fill="white"
                )
                draw.text(
                    (30, 810),
                    f"f{i} / {i / 16:.4f}s. EXECUTION BLOCKED: no independently verified grasp. Raw source prop unchanged; no fake corrected candidate.",
                    fill="white",
                )
                if i in [0, 16, 32, 48, 64]:
                    canvas.save(OUT / f"grasp_observers_f{i:03}.jpg", quality=96)
                yield np.array(canvas)

        write_movie(OUT / f"{PREFIX}_B_CARRY_OBSERVATIONS_4s_UNAPPROVED.mp4", frames())
        # Hand-mask proposals are explicitly unverified; no foreground finger-wrap claim.
        sheet = Image.new("RGB", (1664, 540), "#202830")
        draw = ImageDraw.Draw(sheet)
        for j, i in enumerate([0, 16, 32, 64]):
            mask = np.zeros_like(alpha[i])
            for p in tracks[i]:
                mask = np.maximum(mask, semantic_hand_mask(rgb[i], alpha[i], p, 16))
            overlay = rgb[i].copy()
            sel = mask > 128
            overlay[sel] = (overlay[sel] * 0.4 + np.array([0, 255, 255]) * 0.6).astype(np.uint8)
            tile = Image.fromarray(overlay)
            sheet.paste(tile.resize((416, 240)), (j * 416, 40))
            draw.text((j * 416, 10), f"f{i}: unverified GrabCut hand proposal", fill="white")
        draw.text(
            (15, 330),
            "Colour-independent semantic initialization does not guarantee correct hands. No object attachment/occlusion is accepted from these masks.",
            fill="white",
        )
        sheet.save(OUT / f"{PREFIX}_B_HAND_MASK_PROPOSALS.jpg", quality=96)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    run()
