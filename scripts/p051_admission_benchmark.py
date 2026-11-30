"""Exhaustive cached-frame association comparison and quarantine manifest."""

from __future__ import annotations

import csv
import json
import time

import numpy as np
from PIL import Image, ImageDraw

from scripts.experiments.p051.admission import AdmissionPolicy, associate, components, decide_clip
from scripts.experiments.p051.monitor import StageMonitor
from scripts.render_p03_stress import write_movie
from scripts.run_p051_isolated import OUT, P05, PREFIX, neutral_crop


def semantic_evidence():
    results = {}
    path = OUT / "semantic_observations.json"
    if not path.exists():
        return results
    for r in json.loads(path.read_text()):
        if r["kind"] != "semantic_page":
            continue
        answer = r["answer"]
        items = answer.get("frames", [])
        if not isinstance(items, list):
            continue
        ids = [i.get("frame") for i in items]
        if len(set(ids)) != len(ids) or set(ids) != set(r["frames"]):
            continue
        for item in items:
            flags = ["unauthorized_characters", "unauthorized_objects", "extra_limbs", "severe_anatomy"]
            if not all(isinstance(item.get(k), bool) for k in flags + ["uncertain"]):
                continue
            bad = any(item[k] for k in flags)
            results[(r["clip"], item["frame"])] = {
                "status": "corrupt" if bad else "uncertain" if item["uncertain"] else "clear",
                "reason": item.get("reason", ""),
            }
    return results


def run(render=True):
    started = time.perf_counter()
    policy = AdmissionPolicy()
    z = np.load(OUT / "clip_embeddings.npz")
    emb = dict(zip(z["ids"], z["image"], strict=True))
    full = np.load(OUT / "fullcanvas_embeddings.npz")
    full_emb = dict(zip(full["ids"], full["image"], strict=True))
    text = z["text"]
    records = json.loads((OUT / "frame_components.json").read_text())
    labels = json.loads((OUT / "DATASET_REVIEW_LABELS.json").read_text())
    for record in records:
        record["label"] = labels[record["clip"]]["label"]
    semantic = semantic_evidence()
    rows = []
    summaries = []
    association_masks = {}
    for key in dict.fromkeys(r["clip"] for r in records):
        rr = [r for r in records if r["clip"] == key]
        raw = np.load(rr[0]["source"])
        rgb = raw["rgb"]
        alpha = raw["alpha"]
        previous = None
        selected = []
        for record in rr:
            i = record["frame"]
            masks = {ident: mask for ident, mask, _ in components(alpha[i])}
            candidates = []
            for c in record["components"]:
                e = emb[c["embedding_id"]]
                scores = e @ text.T
                # Only explicitly authorized pot content can be exempted; no colour threshold.
                allowed = bool(
                    record["allowed_objects"]
                    and scores[4] > max(scores[0], scores[1], scores[2], scores[3]) + 0.02
                )
                candidates.append({**c, "embedding": e, "mask": masks[c["id"]], "allowed_prop": allowed})
            chosen, evidence = associate(candidates, emb["ref_" + record["canonical_id"]], previous, policy)
            if chosen is None:
                selected.append(np.zeros_like(alpha[i]))
                chosen_id = None
                largest_id = None
            else:
                selected.append(alpha[i] * chosen["mask"])
                previous = chosen["mask"]
                chosen_id = chosen["id"]
                largest_id = max(candidates, key=lambda c: c["area"])["id"]
            sem = semantic.get((key, i))
            fullscore = full_emb[record["full_embedding_id"]] @ text.T
            rows.append(
                {
                    "clip": key,
                    "frame": i,
                    "label": record["label"],
                    "selected_id": chosen_id,
                    "largest_id": largest_id,
                    "association_differs_from_largest": chosen_id != largest_id,
                    "whole_scene_argmax_class": int(np.argmax(fullscore)),
                    "whole_scene_human_score": float(fullscore[2]),
                    "whole_scene_expected_score": float(
                        fullscore[0 if record["canonical_id"] == "char_a" else 1]
                    ),
                    **evidence,
                    "semantic_corruption": sem["status"] == "corrupt" if sem else False,
                    "semantic_state": sem["status"] if sem else "not_reviewed",
                    "semantic_reason": sem["reason"] if sem else None,
                }
            )
        cliprows = [r for r in rows if r["clip"] == key]
        review = {i: v["status"] for (k, i), v in semantic.items() if k == key}
        decision = decide_clip(cliprows, len(rr), review if review else None)
        # Separate pre-VLM diagnostic screen from actual conservative experimental admission.
        screen_reject = any(r.get("unauthorized_component") for r in cliprows)
        screen_uncertain = any(r.get("uncertain") for r in cliprows)
        decision.update(
            clip=key,
            label=rr[0]["label"],
            frames=len(rr),
            screen_status="REJECTED" if screen_reject else "UNCERTAIN" if screen_uncertain else "CLEAR",
            component_disagreements_with_largest=sum(r["association_differs_from_largest"] for r in cliprows),
            semantic_reviewed_frames=len(review),
        )
        summaries.append(decision)
        association_masks[key] = selected
    with (OUT / f"{PREFIX}_IDENTITY_FRAME_AUDIT.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    positives = [s for s in summaries if s["label"].startswith("agent_reviewed_content_clear")]
    negatives = [s for s in summaries if not s["label"].startswith("agent_reviewed_content_clear")]
    for summary in summaries:
        cliprows = [r for r in rows if r["clip"] == summary["clip"]]
        expected = 0 if summary["clip"] in {"partner_idle", "partner_react", "pip_offer", "pip_hop"} else 1
        summary["global_CLIP_baseline_accepts"] = all(
            r["whole_scene_argmax_class"] == expected for r in cliprows
        )
    metrics = {
        "global_CLIP_baseline_false_accepts": sum(s["global_CLIP_baseline_accepts"] for s in negatives),
        "global_CLIP_baseline_false_rejects": sum(not s["global_CLIP_baseline_accepts"] for s in positives),
        "global_baseline_preprocessing": "entire raw frame letterboxed to378 square, no edge crop; compare expected class against fixed6 text alternatives",
        "policy": policy.__dict__,
        "clips": summaries,
        "frames": len(rows),
        "screen_false_accepts": sum(s["screen_status"] == "CLEAR" for s in negatives),
        "screen_negatives": len(negatives),
        "screen_false_rejects_including_uncertain": sum(s["screen_status"] != "CLEAR" for s in positives),
        "screen_positives": len(positives),
        "screen_hard_false_rejects": sum(s["screen_status"] == "REJECTED" for s in positives),
        "screen_uncertain_deferrals": sum(s["screen_status"] == "UNCERTAIN" for s in positives),
        "positive_label_scope": "Agent-reviewed entire source grids for no unauthorized character/object; not human anatomical ground truth. Initial partner_idle positive assumption corrected after visible clone discovery, without changing policy thresholds.",
        "real_library_admissions": 0,
        "limitations": [
            "CLIP is not a reliable limb-count or anatomy detector",
            "SIFT support can fail legitimate pose changes",
            "only three clips receive exhaustive VLM page review",
            "small components below64pixels and connected extra anatomy can escape component-only evidence",
        ],
        "screen_wall_s": time.perf_counter() - started,
    }
    (OUT / f"{PREFIX}_ADMISSION_METRICS.json").write_text(json.dumps(metrics, indent=2))
    (OUT / "QUARANTINE_MANIFEST.json").write_text(json.dumps(summaries, indent=2))
    if render:
        key = "partner_react"
        raw = np.load(P05 / f"segments/{key}.npz")
        rgb = raw["rgb"]
        alpha = raw["alpha"]
        selected = association_masks[key]
        with StageMonitor(OUT / "association_render_resources.json") as monitor:
            monitor.stage = "association_comparison_3.0625s"

            def frames():
                for i, im in enumerate(rgb):
                    cs = components(alpha[i])
                    largest = max(cs, key=lambda c: c[2])[1]
                    left = neutral_crop(im, largest)
                    right = neutral_crop(im, selected[i] > 128)
                    frame = Image.new("RGB", (1920, 1080), "#202830")
                    draw = ImageDraw.Draw(frame)
                    for j, (tile, label) in enumerate(
                        [
                            (Image.fromarray(im), "Unmodified raw: unauthorized content"),
                            (left, "Largest component: wrong entity"),
                            (right, "Reference + temporal association: Pip"),
                        ]
                    ):
                        from PIL import ImageOps

                        tile = ImageOps.contain(tile, (620, 540))
                        frame.paste(tile, (j * 640 + (640 - tile.width) // 2, 220 + (540 - tile.height) // 2))
                        draw.text((j * 640 + 12, 160), label, fill="white")
                    draw.text(
                        (30, 840),
                        f"Frame{i} / {i / 16:.4f}s. RAW CLIP IS REJECTED; showing an associated mask does not admit or repair contaminated footage.",
                        fill="white",
                    )
                    if i in [0, 12, 24, 36, 48]:
                        frame.save(OUT / f"association_f{i:03}.jpg", quality=95)
                    yield np.array(frame)

            write_movie(OUT / f"{PREFIX}_A_ASSOCIATION_3s_UNAPPROVED.mp4", frames())
        # Store masks as diagnostic outputs, never replace old segmented assets.
        np.savez_compressed(OUT / "partner_react_identity_association.npz", alpha=np.array(selected))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-only", action="store_true")
    run(not parser.parse_args().metrics_only)
