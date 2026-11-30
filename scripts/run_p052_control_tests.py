"""Isolated control-first painted performance tests. Never imported by production."""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
from PIL import Image

from scripts.experiments.p051.monitor import StageMonitor
from scripts.experiments.p052.rig import (
    deform,
    over,
    polygon_mask,
    render_mesh,
    spring_track,
    two_bone,
)
from scripts.p052_asset_annotations import OUT, PREFIX
from scripts.p052_compile_assets import compile_asset
from scripts.render_p03_stress import write_movie
from scripts.render_p05_performance import canonical_object

FPS = 16
FRAMES = 72


def ease(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * u * (10 + u * (-15 + 6 * u))


def rotate(points, center, angle):
    co, si = np.cos(angle), np.sin(angle)
    r = np.array([[co, -si], [si, co]])
    return (points - center) @ r.T + center


def eye_control(image, spec, gaze, blink):
    result = image.copy()
    observations = []
    for eye in spec["eyes"]:
        x0, y0, x1, y1 = np.rint(np.array(eye["box"]) / 2).astype(int)
        roi = result[y0:y1, x0:x1].copy()
        h, w = roi.shape[:2]
        pupil = np.array(eye["pupil_box"]) / 2 - [x0, y0, x0, y0]
        mask = polygon_mask(
            (h, w), [[pupil[0], pupil[1]], [pupil[2], pupil[1]], [pupil[2], pupil[3]], [pupil[0], pupil[3]]]
        )
        # Annotated pupil texture, background proposal from existing sclera. Not a generic drawn eyeball.
        clean = cv2.inpaint(roi[:, :, :3], mask, 3, cv2.INPAINT_TELEA)
        distance = np.asarray(gaze) * np.array([w, h]) * 0.12
        matrix = np.float32([[1, 0, distance[0]], [0, 1, distance[1]]])
        moved = cv2.warpAffine(roi[:, :, :3], matrix, (w, h))
        ma = cv2.warpAffine(mask, matrix, (w, h))
        clean = np.where(ma[:, :, None] > 0, moved, clean)
        if blink > 0.01:
            # Textured lid sampled from skin above this eye. Eyelid anatomy remains unvalidated.
            a, b, c, d = np.rint(np.array(eye["lid_sample"]) / 2).astype(int)
            skin = cv2.resize(result[b:d, a:c, :3], (w, h))
            yy = np.arange(h)[:, None]
            openhalf = (1 - blink) * h / 2
            lid = abs(yy - h / 2) > openhalf
            clean = np.where(lid[:, :, None], skin, clean)
        result[y0:y1, x0:x1, :3] = clean
        # Held-out image-based dark-region centroid; not the position used by the driver.
        gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
        yy, xx = np.where(gray < 80)
        observations.append(
            {
                "dark_centroid": ([float(xx.mean() + x0), float(yy.mean() + y0)] if len(xx) else None),
                "dark_pixels": len(xx),
                "commanded_pupil_displacement_source_px": (distance * 2).tolist(),
            }
        )
    return result, observations


def pose_layers(parts, spec, t, kind, secondary):
    body = parts["body"]["controls"].copy()
    phase = np.sin(np.pi * ease(t, 0.1, 3.9))
    if kind == "A":
        bend = ease(t, 0.2, 1.1) - ease(t, 3.6, 4.4)
        body[3:] += np.array([-23, 51]) * bend
        body[2] += [-5, 12 * bend]
    elif kind == "B":
        body[3:] += np.array([-4, -4]) * phase
        body[2] += [1, -2 * phase]
    else:
        anticipation = -np.exp(-(((t - 0.7) / 0.28) ** 2)) * 0.5
        gesture = np.exp(-(((t - 1.8) / 0.60) ** 2))
        body[3:] += np.array([-9, 9]) * (gesture + anticipation)
        body[2] += [-3 * gesture, 3 * gesture]
    targets = {"body": body}
    socket = None
    unreachable = False
    for key, part in parts.items():
        if key == "body":
            continue
        rest = part["controls"]
        meta = part["metadata"]
        role = meta["role"]
        shift = body[3] - parts["body"]["controls"][3]
        if role == "head":
            angle = (
                0.15 * phase
                if kind == "B"
                else -0.10 * secondary
                if kind == "C"
                else -0.08 * np.sin(t * np.pi / 4)
            )
            targets[key] = rotate(rest, rest[0], angle) + shift
        elif role == "secondary":
            angle = secondary * 0.10 * (1 if rest[0, 0] < 256 else -1)
            targets[key] = rotate(rest, rest[0], angle) + shift * 0.3
        elif role == "reach":
            root = rest[0] + shift
            if kind == "A":
                # Independent pot bottom and grip are specified in reference coordinates.
                reach = ease(t, 0.25, 1.25)
                lift = ease(t, 1.35, 2.05) - ease(t, 2.65, 3.35)
                travel = ease(t, 2.0, 2.8)
                pot = np.array([112 + 44 * travel, 437 - 82 * lift])
                grip = pot + np.array([29, -25])
                target = (rest[-1] + shift) * (1 - reach) + grip * reach
                target += (rest[-1] + shift - grip) * ease(t, 3.55, 4.45)
            else:
                energy = np.exp(-(((t - 1.8) / 0.65) ** 2))
                target = rest[-1] + shift + np.array([-46, -30]) * energy
            lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
            v, u = rest[1] - rest[0], rest[2] - rest[0]
            direction = 1 if v[0] * u[1] - v[1] * u[0] < 0 else -1
            try:
                chain = two_bone(root, target, lengths, bend=direction)
            except ValueError:
                chain = rest + shift
                unreachable = True
            targets[key] = chain
            socket = chain[-1]
    return targets, socket, unreachable


def run_test(kind, asset):
    begin = time.perf_counter()
    _rgba, parts, spec = compile_asset(asset)
    bg = np.array(
        Image.open(
            "/home/viki/.gemini/antigravity/scratch/output/engines_v3/engine2_environment/env_main_1080p.png"
        ).convert("RGB")
    )
    prop, _ = canonical_object()
    prop = cv2.resize(prop, (78, 92), interpolation=cv2.INTER_AREA)
    # Fixed reference-coordinate dimensions, no colour observation driving placement.
    pot = cv2.resize(prop, (70, 75), interpolation=cv2.INTER_CUBIC)
    rows = []
    rendered = []
    scale = 1.44
    offset = np.array([600, 242.44])
    forcing = np.array(
        [
            np.exp(-(((i / FPS - 1.7) / 0.45) ** 2)) - 0.3 * np.exp(-(((i / FPS - 0.7) / 0.22) ** 2))
            for i in range(FRAMES)
        ]
    )
    secondary = spring_track(forcing, FPS)
    with StageMonitor(OUT / f"{kind}_resources.json") as monitor:
        monitor.stage = f"control_first_{kind}_render"

        def frames():
            for i in range(FRAMES):
                t = i / FPS
                targets, socket, unreachable = pose_layers(parts, spec, t, kind, secondary[i])
                layers = {}
                metrics = {}
                for key, part in parts.items():
                    working = part
                    if key == "head" and spec["eyes"]:
                        blink = np.exp(-(((t - 1.15) / 0.09) ** 2))
                        gaze_target = np.array([120.0, 160.0])
                        eye_center = np.array([300.0, 195.0])
                        gaze = (
                            (gaze_target - eye_center)
                            / np.linalg.norm(gaze_target - eye_center)
                            * ease(t, 0.2, 0.65)
                        )
                        texture, eyes = eye_control(part["rgba"], spec, gaze, blink)
                        working = {**part, "rgba": texture}
                    layers[key], metrics[key] = render_mesh(working, deform(part, targets[key]), (512, 512))
                canvas = np.zeros((512, 512, 4), np.uint8)
                # Straight-alpha layer assembly retains separate part passes for audit/occlusion.
                order = (
                    [k for k in parts if parts[k].get("metadata", {}).get("role") == "secondary"]
                    + ["body"]
                    + [
                        k
                        for k in parts
                        if k != "body" and parts[k].get("metadata", {}).get("role") != "secondary"
                    ]
                )
                for key in order:
                    layer = layers[key]
                    aa = layer[:, :, 3:4] / 255.0
                    ba = canvas[:, :, 3:4] / 255.0
                    oa = aa + ba * (1 - aa)
                    rgb = (layer[:, :, :3] * aa + canvas[:, :, :3] * ba * (1 - aa)) / np.maximum(oa, 1e-6)
                    canvas = np.dstack([rgb, oa * 255]).clip(0, 255).astype(np.uint8)
                pot_center = None
                held = False
                if kind == "A":
                    ease(t, 1.35, 2.05) - ease(t, 2.65, 3.35)
                    ease(t, 2.0, 2.8)
                    # Grasp/carry/release events follow explicit timeline, not an observation tracker.
                    held = 1.25 <= t < 3.5
                    pot_center = (
                        socket - np.array([29, -25]) if held else np.array([112 + 44 * (t >= 3.5), 437])
                    )
                    x, y = np.rint(pot_center - [35, 37.5]).astype(int)
                    prop_layer = np.zeros_like(canvas)
                    prop_layer[y : y + 75, x : x + 70] = pot
                    # Whole hand-front proposal follows same mesh; a separate mask supplies local occlusion.
                    arm = parts["reach_arm"]
                    mask = polygon_mask((512, 512), np.array(arm["metadata"]["front_polygon"]) / 2)
                    front = {**arm, "rgba": arm["rgba"].copy()}
                    front["rgba"][:, :, 3] = np.minimum(front["rgba"][:, :, 3], mask)
                    hand, _ = render_mesh(front, deform(arm, targets["reach_arm"]), (512, 512))
                    # Add prop then front hand, preserving the original painted fingers.
                    for layer in [prop_layer, hand]:
                        aa = layer[:, :, 3:4] / 255.0
                        ba = canvas[:, :, 3:4] / 255.0
                        oa = aa + ba * (1 - aa)
                        rgb = (layer[:, :, :3] * aa + canvas[:, :, :3] * ba * (1 - aa)) / np.maximum(oa, 1e-6)
                        canvas = np.dstack([rgb, oa * 255]).clip(0, 255).astype(np.uint8)
                result = bg.copy()
                matrix = np.float32([[scale, 0, offset[0]], [0, scale, offset[1]]])
                # Ground shadow from the lowest alpha in actual deformed rendered silhouette.
                alpha = canvas[:, :, 3]
                yy, xx = np.where(alpha > 128)
                contact = xx[yy >= yy.max() - 3]
                shadow = np.zeros(bg.shape[:2], np.float32)
                for xfoot in np.linspace(np.percentile(contact, 15), np.percentile(contact, 85), 8):
                    center = np.rint(offset + [xfoot * scale, yy.max() * scale + 2]).astype(int)
                    cv2.ellipse(shadow, tuple(center), (10, 3), 0, 0, 360, 0.035, -1)
                shadow = cv2.GaussianBlur(shadow, (0, 0), 2)
                result = (result * (1 - shadow[:, :, None])).astype(np.uint8)
                screen = cv2.warpAffine(canvas, matrix, (1920, 1080))
                result = over(result, screen)
                # Independent image observations use separately rendered alpha, not rig position values.
                foot_y = []
                for pin in parts["body"]["controls"][:2]:
                    x0 = int(pin[0] - 28)
                    x1 = int(pin[0] + 28)
                    local = alpha[425:500, x0:x1]
                    ly, _lx = np.where(local > 128)
                    foot_y.append(float(ly.max() + 425) if len(ly) else None)
                visible_prop = None
                contact_gap = None
                if kind == "A":
                    pa = prop_layer[:, :, 3]
                    py, px = np.where(pa > 128)
                    visible_prop = [float(px.mean()), float(py.max())]
                    # Pixel-distance between grasped object mask and rendered front-hand mask; never used by driver.
                    distance = cv2.distanceTransform((pa < 128).astype(np.uint8), cv2.DIST_L2, 5)
                    contact_gap = (
                        float(distance[hand[:, :, 3] > 128].min() * scale)
                        if np.any(hand[:, :, 3] > 128)
                        else None
                    )
                row = {
                    "frame": i,
                    "time_s": t,
                    "unreachable": unreachable,
                    "socket_reference_px": socket.tolist(),
                    "feet_alpha_bottom_working_px": foot_y,
                    "mesh": metrics,
                    "object_owner": "actor" if held else "world",
                    "object_center_working_px": pot_center.tolist() if pot_center is not None else None,
                    "independent_prop_centroid_bottom_working_px": visible_prop,
                    "rendered_hand_prop_mask_gap_screen_px": contact_gap,
                }
                if spec["eyes"]:
                    row["eye_image_observations"] = eyes
                    row["gaze_target_working_px"] = gaze_target.tolist()
                rows.append(row)
                if i in [0, 12, 20, 24, 32, 44, 55, 64, 71]:
                    Image.fromarray(result).save(OUT / f"{kind}_scene_f{i:03}.jpg", quality=95)
                    Image.fromarray(canvas).save(OUT / f"{kind}_rgba_f{i:03}.png")
                rendered.append(result)
                yield result

        write_movie(OUT / f"{PREFIX}_{kind}_4p5s_1080p16_UNAPPROVED.mp4", frames())
    (OUT / f"{kind}_FRAME_AUDIT.json").write_text(json.dumps(rows, indent=2))
    (OUT / f"{kind}_TIMING.json").write_text(
        json.dumps(
            {
                "render_encode_wall_s": time.perf_counter() - begin,
                "frames": FRAMES,
                "fps": FPS,
                "body_motion_source": "canonical painted reference; no diffusion",
                "human_approved": False,
                "secondary_signal": secondary.tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--test", choices=["A", "B", "C"], required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run_test(args.test, "pip" if args.test == "B" else "barnaby")
