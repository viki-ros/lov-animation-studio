"""Isolated native-cadence performance experiment. No production imports this runner.

Measurements of roots, chroma components and gaze cones are explicitly proxies.
"""

from __future__ import annotations

import csv
import json
import time

import cv2
import numpy as np
from PIL import Image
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
from scripts.experiments.p05_paths import BASE, DATA, OUT, P04, PREFIX
from scripts.experiments.performance_core import (
    OwnershipLedger,
    SkillCapability,
    choose_skill,
    extract_contact_candidates,
    loop_index,
    object_candidate,
    remove_embedded_prop,
    torso_root,
)
from scripts.experiments.resource_monitor import ResourceMonitor
from scripts.extract_motion_assets import _decontaminate_rgba
from scripts.p05_scene_config import scene
from scripts.render_p03_stress import write_movie
from scripts.run_p02_stitch_grounding_test import alpha_iou, mid_matrix, silhouette, temporal_alpha
from scripts.run_p03_stress_test import actor_alpha
from scripts.run_p04_appearance_test import compose

CAM = {"x": 0, "y": 0, "zoom": 1.04}


def profiles():
    contract = json.loads((P04 / "2026-11-28_LOV_P04_v001_CANONICAL_CONTRACT.json").read_text())
    result = {}
    for role, source in [("main", "main"), ("partner", "second")]:
        materials = contract[source]["materials"]
        result[role] = {
            "prototypes": np.array([m["canonical_lab"] for m in materials], np.float32),
            "editable": [m["editable"] for m in materials],
        }
    return result


def canonical_object():
    reference = np.array(Image.open(BASE / "detached_object.png").convert("RGBA"))
    y, x = np.where(reference[:, :, 3] > 8)
    return reference[y.min() : y.max() + 1, x.min() : x.max() + 1], reference


def prepare(spec, prof):
    assets = {}
    prop, reference = canonical_object()
    # Initial pot observation comes from the independent source alpha, not hand sockets.
    py, px = np.where(reference[:, :, 3] > 128)
    original_center = np.array([np.mean(px), np.mean(py)])
    pickup = np.load(BASE / "segments/pickup.npz")
    last_pickup = np.dstack([pickup["rgb"][-1], pickup["alpha"][-1]])
    held, _, _ = object_candidate(last_pickup, prop, original_center)
    # Follow through the pickup once to obtain a source-derived held endpoint seed.
    predicted = original_center.copy()
    for rgb, alpha in zip(pickup["rgb"], pickup["alpha"], strict=True):
        center, confidence, _ = object_candidate(np.dstack([rgb, alpha]), prop, predicted)
        if center is not None and confidence > 0.15:
            predicted = center
    held = predicted
    track_records = []
    for key in sorted({i.skill for i in spec.intents}):
        path = OUT / f"segments/{key}.npz"
        reused = not path.exists()
        if reused:
            path = BASE / f"segments/{key}.npz"
        z = np.load(path)
        rgb, alpha = list(z["rgb"]), list(z["alpha"])
        alpha = temporal_alpha(rgb, alpha)
        role = "partner" if key.startswith("partner") else "main"
        unit = spec.actors[role]["unit"]
        body = [actor_alpha(a) for a in alpha]
        roots = np.array([torso_root(a) for a in body])
        roots[:, 0] = smooth_root(roots[:, 0].tolist(), 16)
        ground = float(np.percentile(roots[:, 1], 85))
        roots[:, 1] = ground
        ys, xs = [], []
        for a in alpha:
            y, x = np.where(a > 8)
            xs.extend([int(x.min()), int(x.max()) + 1])
            ys.extend([int(y.min()), int(y.max()) + 1])
        box = [max(0, min(xs) - 8), max(0, min(ys) - 8), min(832, max(xs) + 8), min(480, max(ys) + 8)]
        x0, y0, x1, y1 = box
        frames = [_decontaminate_rgba(im, a)[y0:y1, x0:x1] for im, a in zip(rgb, alpha, strict=True)]
        roots -= [x0, y0]
        tracks, masks = [], []
        if key in {"pickup", "carry_to", "place"}:
            if key == "pickup":
                predicted = original_center.copy()
            else:
                source_foot = np.array(silhouette(actor_alpha(pickup["alpha"][-1]))["foot"])
                first_x = 210 if key == "carry_to" else 380
                predicted = held + [first_x - source_foot[0], 420 - source_foot[1]]
            predicted -= [x0, y0]
            for i, frame in enumerate(frames):
                center, confidence, mask = object_candidate(frame, prop, predicted)
                observed = center is not None and confidence > 0.15
                if observed:
                    predicted = center
                tracks.append(predicted.copy())
                masks.append(mask if observed else np.zeros_like(mask))
                yy, xx = np.where(mask > 0)
                track_records.append(
                    {
                        "clip": key,
                        "frame": i,
                        "observed": bool(observed),
                        "confidence": float(confidence),
                        "x": float(predicted[0]),
                        "y": float(predicted[1]),
                        "component_width": int(np.ptp(xx) + 1) if len(xx) else None,
                        "component_height": int(np.ptp(yy) + 1) if len(yy) else None,
                    }
                )
        else:
            tracks = [None] * len(frames)
            masks = [None] * len(frames)
        p, c, measured = [], [], []
        old_rgb = old_p = None
        for frame in frames:
            prob, conf = likelihoods(frame, prof[role]["prototypes"])
            prob = propagate_probabilities(old_rgb, frame[:, :, :3], old_p, prob)
            stats, _ = material_statistics(frame, prob, conf, prof[role]["prototypes"])
            p.append(prob.astype(np.float16))
            c.append(conf.astype(np.float16))
            measured.append(stats)
            old_rgb, old_p = frame[:, :, :3], prob
        offsets = bounded_offsets(np.array(measured), prof[role]["prototypes"], prof[role]["editable"])
        a = {
            "rgba": frames,
            "roots": roots,
            "role": role,
            "unit": unit,
            "box": box,
            "p": p,
            "confidence": c,
            "offsets": offsets,
            "tracks": tracks,
            "masks": masks,
            "reused": reused,
            "travel": key in {"approach", "carry_to"},
            "source": str(path),
        }
        assets[key] = a
        folder = OUT / f"registered/{key}"
        folder.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(frames):
            Image.fromarray(frame).save(folder / f"f_{i:04}.png")
        (folder / "meta.json").write_text(
            json.dumps(
                {
                    "fps": 16,
                    "frames": len(frames),
                    "union_box": box,
                    "root_proxy": "smoothed torso-band alpha centroid; fixed ground percentile85",
                    "roots": roots.tolist(),
                    "unit": unit,
                    "source": str(path),
                    "reused": reused,
                },
                indent=2,
            )
        )
        print(f"[P05] prepared {key}: {len(frames)} native frames", flush=True)
    (OUT / "PROP_SOURCE_OBSERVATIONS.json").write_text(json.dumps(track_records, indent=2))
    return assets, prop, original_center


def compile_performance(spec, assets):
    schedules = {}
    goal_metrics = []
    feasibility = []
    events = {i.emit_event: i.start_frame + i.frames for i in spec.intents if i.emit_event}
    for role, actor in spec.actors.items():
        position = np.array(actor["initial_root"], float)
        sequence = []
        for intent in sorted((i for i in spec.intents if i.actor == role), key=lambda i: i.start_frame):
            if intent.after_event and events.get(intent.after_event, 10**9) > intent.start_frame:
                raise ValueError("Reaction precedes causal event")
            a = assets[intent.skill]
            n = len(a["rgba"])
            delta = (a["roots"][-1] - a["roots"][0]) * a["unit"] if a["travel"] else np.zeros(2)
            capability = SkillCapability(
                intent.skill,
                n,
                16,
                None,
                tuple(delta),
                (intent.action,),
                loopable=role == "partner" and intent.skill == "partner_idle",
                mirrorable=role == "partner",
            )
            try:
                choose_skill(intent, {intent.skill: capability}, position, 16)
                feasible = True
                reason = None
            except ValueError as exc:
                # Diagnostic render only: retain observed source trajectory, never snap to destination.
                feasible = False
                reason = str(exc)
            feasibility.append({"intent": intent.id, "feasible": feasible, "failure": reason})
            start = position.copy()
            for local in range(intent.frames):
                i = loop_index(local, n) if intent.frames > n else local
                root = start + (a["roots"][i] - a["roots"][0]) * a["unit"] if a["travel"] else start.copy()
                sign = -1 if actor["mirror"] else 1
                m = np.array(
                    [
                        [sign * a["unit"], 0, root[0] - sign * a["unit"] * a["roots"][i, 0]],
                        [0, a["unit"], root[1] - a["unit"] * a["roots"][i, 1]],
                    ],
                    np.float32,
                )
                sequence.append({"key": intent.skill, "i": i, "m": m, "root": root, "intent": intent})
            position = sequence[-1]["root"].copy()
            if intent.destination:
                goal_metrics.append(
                    {
                        "intent": intent.id,
                        "target": list(intent.destination),
                        "observed_torso_root": position.tolist(),
                        "endpoint_error_world_px": float(np.linalg.norm(position - intent.destination)),
                        "classification": "source-derived silhouette root proxy, not anatomical ground truth",
                    }
                )
        schedules[role] = sequence
    return schedules, goal_metrics, feasibility


def mapped(m, p):
    return m[:, :2] @ np.asarray(p) + m[:, 2]


def run():
    started = time.perf_counter()
    spec = scene()
    candidate = OUT / f"{PREFIX}_26s_1080p16_UNAPPROVED.mp4"
    if candidate.exists():
        raise FileExistsError("Preserve candidate; use new version")
    prof = profiles()
    audit = []
    contact_observations = []
    seams = []
    object_rows = []
    selected = set(range(0, 416, 16)) | {415}
    (OUT / "frames").mkdir(exist_ok=True)
    with ResourceMonitor(OUT / "render_resources.json") as monitor:
        monitor.stage = "register_material_fit"
        assets, prop, _ = prepare(spec, prof)
        schedules, goals, feasible = compile_performance(spec, assets)
        fit_s = time.perf_counter() - started
        deltas = {
            role: gaussian_filter1d(
                np.array([assets[s["key"]]["offsets"][s["i"]] for s in seq]), 2.5, axis=0, mode="nearest"
            )
            for role, seq in schedules.items()
        }
        lighting = json.loads((DATA / "perf_upgrade_v4/scene_perf_upgrade_v4.json").read_text())[
            "environment"
        ]["lighting"]
        keyxy = np.array(lighting["key_light_xy"]) * [1920, 1080]
        amb = lab(np.array([[lighting["ambient_rgb"]]], np.uint8))[0, 0]
        keylab = lab(np.array([[lighting["key_light_rgb"]]], np.uint8))[0, 0]
        bg = np.array(Image.open(DATA / "engines_v3/engine2_environment/env_main_1080p.png").convert("RGB"))
        bg = (
            cv2.warpAffine(bg, mid_matrix(CAM), (1920, 1080), borderMode=cv2.BORDER_REFLECT_101).astype(
                np.float32
            )
            / 255
        )
        unit = spec.actors["main"]["unit"]
        prop = cv2.resize(prop, None, fx=unit, fy=unit, interpolation=cv2.INTER_CUBIC)
        # Floor placement derives from incoming pickup observation, not a socket coordinate.
        pickstart = next(s for s in schedules["main"] if s["key"] == "pickup")
        floor_center = mapped(pickstart["m"], assets["pickup"]["tracks"][0])
        floor_center[1] = 925 - prop.shape[0] / 2
        ledger = OwnershipLedger("world")
        held = False
        released = False
        previous = {}
        last_prop = floor_center.copy()
        render_start = time.perf_counter()
        monitor.stage = "render_native_16"
        for seq in schedules.values():
            for n, s in enumerate(seq):
                if n and (s["key"] != seq[n - 1]["key"] or s["i"] < seq[n - 1]["i"]):
                    selected.update(range(max(0, n - 2), min(416, n + 2)))

        def frames():
            nonlocal held, released, last_prop, floor_center
            for n in range(416):
                result = bg.copy()
                rendered = {}
                worldfeet = {}
                main = schedules["main"][n]
                ma = assets[main["key"]]
                track = ma["tracks"][main["i"]]
                observed_center = mapped(main["m"], track) if track is not None else None
                if main["key"] == "pickup" and not held and observed_center[1] < floor_center[1] - 8:
                    ledger.transfer(n, "world", "main", "observed_lift_proxy")
                    held = True
                if (
                    main["key"] == "place"
                    and held
                    and not released
                    and observed_center[1] + prop.shape[0] / 2 >= 921
                ):
                    ledger.transfer(n, "main", "world", "observed_floor_contact_proxy")
                    released = True
                    floor_center = observed_center.copy()
                    floor_center[1] = 925 - prop.shape[0] / 2
                prop_center = (
                    observed_center if held and not released and observed_center is not None else floor_center
                )
                if held and not released and observed_center is None:
                    prop_center = last_prop.copy()
                last_prop = np.array(prop_center)
                for role in ["partner", "main"]:
                    s = schedules[role][n]
                    a = assets[s["key"]]
                    i = s["i"]
                    m = s["m"]
                    raw = a["rgba"][i]
                    body = actor_alpha(raw[:, :, 3])
                    mask = a["masks"][i]
                    clean = remove_embedded_prop(raw, mask) if mask is not None else raw.copy()
                    # Disconnected native floor props are removed; independent prop owns their identity.
                    clean[:, :, 3] = np.minimum(clean[:, :, 3], actor_alpha(clean[:, :, 3]))
                    p = a["p"][i].astype(np.float32)
                    conf = a["confidence"][i].astype(np.float32)
                    normalized = normalize(clean, p, conf, deltas[role][n])
                    response = np.einsum(
                        "hwk,k->hw",
                        p,
                        np.array([0.85 if e else 0.35 for e in prof[role]["editable"]], np.float32),
                    )
                    final = relight(normalized, m, keyxy, amb, keylab, response)
                    shadow = painted_shadow(body, m, 925, keyxy)
                    result *= 1 - cv2.warpAffine(shadow, mid_matrix(CAM), (1920, 1080))[:, :, None]
                    result, screenmask = compose(result, final, m)
                    rendered[role] = screenmask
                    foot = mapped(m, silhouette(body)["foot"])
                    screenfoot = mapped(mid_matrix(CAM), foot)
                    worldfeet[role] = foot
                    yy, _xx = np.where(screenmask > 0.5)
                    height = int(np.ptp(yy) + 1) if len(yy) else 0
                    drift = []
                    velocity = np.zeros(2)
                    boundary = False
                    if role in previous:
                        old = previous[role]
                        velocity = screenfoot - old["foot"]
                        drift = (
                            extract_contact_candidates(old["rgb"], raw[:, :, :3], body, old["m"], m, 925)
                            if old["rgb"].shape == raw[:, :, :3].shape
                            else []
                        )
                        boundary = s["key"] != old["key"] or i < old["i"]
                        if boundary:
                            seams.append(
                                {
                                    "frame": n,
                                    "actor": role,
                                    "from": old["key"],
                                    "to": s["key"],
                                    "source_frame": i,
                                    "foot_jump_screen_px": float(np.linalg.norm(velocity)),
                                    "height_jump_screen_px": height - old["height"],
                                    "height_jump_percent": 100
                                    * (height - old["height"])
                                    / max(old["height"], 1),
                                    "velocity_jump_screen_px_per_frame": float(
                                        np.linalg.norm(velocity - old["velocity"])
                                    ),
                                    "screen_silhouette_iou": alpha_iou(
                                        np.rint(screenmask * 255).astype(np.uint8), old["mask"]
                                    ),
                                }
                            )
                    if role == "main" and s["key"] in {"approach", "carry_to"}:
                        contact_observations.extend(drift)
                    previous[role] = {
                        "rgb": raw[:, :, :3],
                        "m": m,
                        "foot": screenfoot,
                        "height": height,
                        "key": s["key"],
                        "i": i,
                        "mask": np.rint(screenmask * 255).astype(np.uint8),
                        "velocity": velocity,
                    }
                    target = spec.targets.get(s["intent"].gaze_target)
                    if s["intent"].gaze_target in schedules:
                        target = schedules[s["intent"].gaze_target][n]["root"].copy()
                        target[1] -= 220
                    elif s["intent"].gaze_target == "pot":
                        target = prop_center
                    forward = -1 if spec.actors[role]["mirror"] else 1
                    gaze_dx = float(target[0] - s["root"][0]) if target is not None else None
                    audit.append(
                        {
                            "frame": n,
                            "actor": role,
                            "seconds": n / 16,
                            "clip": s["key"],
                            "source_frame": i,
                            "world_root_x": float(s["root"][0]),
                            "world_root_y": float(s["root"][1]),
                            "screen_foot_x": float(screenfoot[0]),
                            "screen_foot_y": float(screenfoot[1]),
                            "ground_gap_world_px": float(925 - foot[1]),
                            "height_screen_px": height,
                            "contact_LK_candidate_count": len(drift),
                            "contact_LK_median_world_px": float(np.median(drift)) if drift else None,
                            "contact_LK_max_world_px": max(drift) if drift else None,
                            "gaze_target": s["intent"].gaze_target,
                            "target_in_commanded_forward_halfplane": gaze_dx * forward >= 0
                            if gaze_dx is not None
                            else None,
                            "actual_eye_gaze_error_deg": None,
                            "actual_orientation_error_deg": None,
                            "boundary": boundary,
                            "emotion_intent": s["intent"].emotion,
                        }
                    )
                pm = np.array(
                    [[1, 0, prop_center[0] - prop.shape[1] / 2], [0, 1, prop_center[1] - prop.shape[0] / 2]],
                    np.float32,
                )
                # Same restrained P04 light math, independent immutable geometry.
                litprop = relight(prop, pm, keyxy, amb, keylab, np.full(prop.shape[:2], 0.6, np.float32))
                result, _ = compose(result, litprop, pm)
                object_rows.append(
                    {
                        "frame": n,
                        "owner": ledger.owner,
                        "world_center": np.asarray(prop_center).tolist(),
                        "constant_width_world_px": prop.shape[1],
                        "constant_height_world_px": prop.shape[0],
                        "observed_source_center_world": observed_center.tolist()
                        if observed_center is not None
                        else None,
                        "attachment_error_to_chroma_observation_world_px": float(
                            np.linalg.norm(prop_center - observed_center)
                        )
                        if observed_center is not None and ledger.owner == "main"
                        else None,
                        "actor_mask_overlap_pixels": int(
                            np.count_nonzero((rendered["main"] > 0.5) & (rendered["partner"] > 0.5))
                        ),
                    }
                )
                final = np.clip(result * 255, 0, 255).astype(np.uint8)
                if n in selected:
                    Image.fromarray(final).save(OUT / f"frames/f_{n:04}.jpg", quality=95)
                if n % 64 == 0:
                    print(f"[P05] rendered {n}/416", flush=True)
                yield final

        write_movie(candidate, frames())
        render_s = time.perf_counter() - render_start
        with (OUT / f"{PREFIX}_FRAME_AUDIT.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(audit[0]))
            writer.writeheader()
            writer.writerows(audit)
        metrics = {
            "human_approved": False,
            "foot_LK_p05_individual_candidates_world_px_per_frame": contact_observations,
            "production_eligible": False,
            "frames": 416,
            "fps": 16,
            "duration_s": 26,
            "fit_wall_s": fit_s,
            "render_encode_wall_s": render_s,
            "total_wall_s": time.perf_counter() - started,
            "goal_measurements": goals,
            "capability_feasibility": feasible,
            "seams": seams,
            "ownership_events": ledger.events,
            "final_owner": ledger.owner,
            "final_object_destination_error_world_px": float(
                np.linalg.norm(
                    np.array([last_prop[0], last_prop[1] + prop.shape[0] / 2])
                    - spec.targets["pot_destination"]
                )
            ),
            "release_observed": released,
            "floor_transform_separation_world_px": 0,
            "floor_separation_class": "single-plane construction constraint",
            "actual_orientation_accuracy": "not measured",
            "actual_pupil_gaze_accuracy": "not measured",
            "actor_frame_reuse_percent": 100
            * sum(assets[s["key"]]["reused"] for seq in schedules.values() for s in seq)
            / (416 * 2),
            "main_actor_frame_reuse_percent": 100
            * sum(assets[s["key"]]["reused"] for s in schedules["main"])
            / 416,
            "new_model_downloads": 0,
            "appearance_contract": "unchanged P04 math and canonical material contract",
            "object_geometry": "constant source reference by construction, not an independent observation of correct grasp",
            "deembedding": "automatic chroma components + Telea fill; hand occlusion NOT solved",
        }
        (OUT / f"{PREFIX}_METRICS.json").write_text(json.dumps(metrics, indent=2))
        (OUT / f"{PREFIX}_OBJECT_AUDIT.json").write_text(json.dumps(object_rows, indent=2))
        (OUT / "performance_spec.json").write_text(spec.model_dump_json(indent=2))
    print(json.dumps({"candidate": str(candidate), "render_s": render_s, "goals": goals}), flush=True)


if __name__ == "__main__":
    run()
