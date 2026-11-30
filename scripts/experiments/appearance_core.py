"""Experimental material-aware painted appearance processing; no scene/character IDs.

Color likelihoods are not semantic ground truth. No geometry edits or RGB flow warp.
"""

from __future__ import annotations

import cv2
import numpy as np


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def rgb_from_lab(value):
    return np.clip(cv2.cvtColor(value.astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)


def robust_prototype(rgba, selection="middle"):
    values = lab(rgba[:, :, :3])[rgba[:, :, 3] > 220]
    if len(values) < 16:
        raise ValueError("Reference material has insufficient opaque pixels")
    if selection == "light":
        values = values[(values[:, 0] >= np.percentile(values[:, 0], 65)) & (values[:, 0] < 94)]
    elif selection == "dark":
        values = values[values[:, 0] <= np.percentile(values[:, 0], 9)]
    elif selection == "warm":
        values = values[values[:, 1] >= np.percentile(values[:, 1], 96)]
    elif selection != "middle":
        raise ValueError(selection)
    if len(values) < 8:
        raise ValueError("Reference selection has insufficient material evidence")
    return np.median(values, axis=0).astype(np.float32)


def likelihoods(rgba, prototypes):
    # Reduced L weighting preserves shade variation in one material family.
    low = cv2.GaussianBlur(lab(rgba[:, :, :3]), (0, 0), 1.0)
    d = (low[:, :, None, :] - prototypes) * np.array([0.42, 1, 1], np.float32)
    dist = np.sum(d * d, axis=3)
    logp = -dist / (2 * 7.5**2)
    logp -= logp.max(axis=2, keepdims=True)
    p = np.exp(logp)
    p /= p.sum(axis=2, keepdims=True)
    foreground = (rgba[:, :, 3] >= 128).astype(np.float32)
    # Don't confidently edit colors outside the reference gamut.
    confidence = np.exp(-np.maximum(np.sqrt(dist.min(axis=2)) - 16, 0) / 15)
    return p * foreground[:, :, None], confidence


def propagate_probabilities(previous_rgb, rgb, previous_p, current_p):
    if previous_rgb is None or previous_rgb.shape != rgb.shape:
        return current_p
    g0 = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(g1, g0, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    yy, xx = np.indices(g1.shape, dtype=np.float32)
    warped = cv2.remap(previous_p, xx + flow[:, :, 0], yy + flow[:, :, 1], cv2.INTER_LINEAR)
    warped_g = cv2.remap(g0, xx + flow[:, :, 0], yy + flow[:, :, 1], cv2.INTER_LINEAR)
    valid = (np.abs(g1.astype(float) - warped_g) < 16) & (current_p.sum(axis=2) > 0.5)
    out = np.where(valid[:, :, None], current_p * 0.70 + warped * 0.30, current_p)
    out /= np.maximum(out.sum(axis=2, keepdims=True), 1)
    return out.astype(np.float32)


def material_statistics(rgba, probabilities, confidence, prototypes):
    value = lab(rgba[:, :, :3])
    measured, counts = [], []
    for j in range(len(prototypes)):
        good = (probabilities[:, :, j] >= 0.58) & (confidence > 0.60) & (rgba[:, :, 3] > 220)
        counts.append(int(np.count_nonzero(good)))
        measured.append(np.median(value[good], axis=0) if counts[-1] >= 24 else prototypes[j])
    return np.array(measured), counts


def bounded_offsets(measured, canonical, editable):
    # Preserve local contrast: additive shifts only, never variance flattening.
    delta = (canonical - measured) * np.array([0.65, 0.82, 0.82], np.float32)
    delta = np.clip(delta, [-9, -10, -10], [9, 10, 10])
    return delta * np.asarray(editable)[:, None]


def normalize(rgba, probabilities, confidence, offsets):
    value = lab(rgba[:, :, :3])
    field = np.einsum("hwk,kc->hwc", probabilities, offsets)
    field *= confidence[:, :, None]
    # Only smooth the correction field. Keep the original painted RGB detail.
    field = cv2.GaussianBlur(field.astype(np.float32), (0, 0), 2.0)
    out = rgba.copy()
    out[:, :, :3] = rgb_from_lab(value + field)
    out[rgba[:, :, 3] == 0, :3] = rgba[rgba[:, :, 3] == 0, :3]
    return out


def relight(rgba, world_m, key_xy, ambient_lab, key_lab, responsiveness):
    """Restrained 2D painted light field, NOT recovered normals or physical relighting."""
    h, w = rgba.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    wx = xx * world_m[0, 0] + world_m[0, 2]
    wy = yy * world_m[1, 1] + world_m[1, 2]
    center = np.array([np.mean(wx), np.mean(wy)])
    direction = np.asarray(key_xy) - center
    direction /= max(float(np.linalg.norm(direction)), 1)
    # Smooth directional paint response plus weak warm floor bounce.
    nx = (xx - w / 2) / max(w / 2, 1)
    ny = (yy - h / 2) / max(h / 2, 1)
    directional = np.clip(0.5 + 0.30 * (nx * direction[0] + ny * direction[1]), 0, 1)
    distance = np.sqrt((wx - key_xy[0]) ** 2 + (wy - key_xy[1]) ** 2)
    exposure = np.exp(-distance / 1150)
    field = np.zeros((h, w, 3), np.float32)
    field[:, :, 0] = -4.0 + 6 * directional * exposure
    field[:, :, 1:] = (
        0.035 * np.asarray(ambient_lab)[1:]
        + directional[:, :, None] * exposure[:, :, None] * np.asarray(key_lab)[1:] * 0.13
    )
    field *= responsiveness[:, :, None]
    out = rgba.copy()
    out[:, :, :3] = rgb_from_lab(lab(rgba[:, :, :3]) + field)
    return out


def edge_premultiply(rgba, sigma=0.45):
    alpha = rgba[:, :, 3].astype(np.float32) / 255
    premul = rgba[:, :, :3].astype(np.float32) / 255 * alpha[:, :, None]
    band = cv2.dilate((alpha > 0.01).astype(np.uint8), np.ones((3, 3), np.uint8)) - cv2.erode(
        (alpha > 0.99).astype(np.uint8), np.ones((3, 3), np.uint8)
    )
    a = cv2.GaussianBlur(alpha, (0, 0), sigma)
    p = cv2.GaussianBlur(premul, (0, 0), sigma)
    return np.where(band[:, :, None] > 0, p, premul), np.where(band > 0, a, alpha)


def painted_shadow(alpha, matrix, ground, key_xy, size=(1920, 1080)):
    yy, _ = np.where(alpha >= 128)
    if not len(yy):
        return np.zeros(size[::-1], np.float32)
    bottom = int(yy.max())
    lift = max(0, ground - (matrix[1, 1] * bottom + matrix[1, 2]))
    fade = float(np.exp(-lift / 12))
    if fade < 0.002:
        return np.zeros(size[::-1], np.float32)
    contact = np.max(alpha[max(0, bottom - 4) : bottom + 1], axis=0).astype(np.float32) / 255
    local = np.zeros((11, len(contact)), np.float32)
    local[5] = contact * 0.68 * fade
    shift = np.clip((matrix[0, 2] - key_xy[0]) / 180, -4, 4)
    m = np.array([[matrix[0, 0], 0, matrix[0, 2] + shift], [0, 1, ground - 5]], np.float32)
    screen = cv2.warpAffine(local, m, size)
    return np.clip(
        cv2.GaussianBlur(screen, (13, 9), 1.3) + 0.25 * cv2.GaussianBlur(screen, (25, 15), 3), 0, 0.65
    )
