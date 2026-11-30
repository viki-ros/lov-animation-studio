"""Experimental arbitrary-topology painted layers, joint constraints and textured meshes.

Consumes explicit asset metadata; never discovers anatomy or certifies contact.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay


def polygon_mask(shape, points):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
    return mask


def two_bone(root, target, lengths, bend=1):
    root, target = np.asarray(root, float), np.asarray(target, float)
    delta = target - root
    distance = np.linalg.norm(delta)
    a, b = lengths
    if not abs(a - b) + 1e-6 < distance < a + b - 1e-6:
        raise ValueError("Target outside articulated reach; no silent bone stretching")
    direction = delta / distance
    along = (a * a - b * b + distance * distance) / (2 * distance)
    elbow = (
        root
        + along * direction
        + bend * np.sqrt(max(0, a * a - along * along)) * np.array([-direction[1], direction[0]])
    )
    return np.array([root, elbow, target])


def segment_matrix(rest, target):
    a, b = np.asarray(rest)
    c, d = np.asarray(target)
    v, u = b - a, d - c
    angle = np.arctan2(u[1], u[0]) - np.arctan2(v[1], v[0])
    co, si = np.cos(angle), np.sin(angle)
    rotation = np.array([[co, -si], [si, co]])
    return np.column_stack([rotation, c - rotation @ a])


def skin_weights(vertices, chain):
    # Ordered path parameter from nearest segment supports any number of bones.
    distances = []
    parameters = []
    for a, b in itertools.pairwise(chain):
        v = b - a
        t = np.clip((vertices - a) @ v / (v @ v), 0, 1)
        distances.append(np.linalg.norm(vertices - a - t[:, None] * v, axis=1))
        parameters.append(t)
    distance = np.array(distances).T
    index = np.argmin(distance, axis=1)
    weights = np.zeros((len(vertices), len(chain) - 1))
    weights[np.arange(len(vertices)), index] = 1
    for j in range(1, len(chain) - 1):
        radius = min(np.linalg.norm(chain[j] - chain[j - 1]), np.linalg.norm(chain[j + 1] - chain[j])) * 0.22
        near = np.linalg.norm(vertices - chain[j], axis=1) < radius
        axis = chain[j + 1] - chain[j - 1]
        axis = axis / np.linalg.norm(axis)
        t = np.clip(0.5 + (vertices - chain[j]) @ axis / (2 * radius), 0, 1)
        weights[near] = 0
        weights[near, j - 1] = 1 - t[near]
        weights[near, j] = t[near]
    return weights


def compile_layer(rgba, mask, controls, chain=False, step=18):
    y, x = np.where(mask > 0)
    if not len(x):
        raise ValueError("Empty annotated layer")
    xs = np.linspace(x.min(), x.max(), max(3, int((x.max() - x.min()) / step) + 2))
    ys = np.linspace(y.min(), y.max(), max(3, int((y.max() - y.min()) / step) + 2))
    xx, yy = np.meshgrid(xs, ys)
    vertices = np.column_stack([xx.ravel(), yy.ravel()])
    texture = rgba.copy()
    texture[:, :, 3] = np.rint(texture[:, :, 3].astype(float) * mask / 255).astype(np.uint8)
    return {
        "rgba": texture,
        "vertices": vertices,
        "triangles": Delaunay(vertices).simplices,
        "controls": np.asarray(controls, float),
        "weights": skin_weights(vertices, np.asarray(controls)) if chain else None,
    }


def deform(layer, targets):
    rest = layer["controls"]
    targets = np.asarray(targets)
    vertices = layer["vertices"]
    weights = layer["weights"]
    if weights is None:
        moved = vertices + RBFInterpolator(rest, targets - rest, kernel="thin_plate_spline", smoothing=0)(
            vertices
        )
    else:
        matrices = [segment_matrix(rest[j : j + 2], targets[j : j + 2]) for j in range(len(rest) - 1)]
        moved = sum(weights[:, j, None] * (vertices @ m[:, :2].T + m[:, 2]) for j, m in enumerate(matrices))
    return moved


def triangle_area(v):
    return (v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1]) - (v[:, 1, 1] - v[:, 0, 1]) * (
        v[:, 2, 0] - v[:, 0, 0]
    )


def render_mesh(layer, moved, shape):
    h, w = shape
    out = np.zeros((h, w, 4), np.float32)
    texture = layer["rgba"].astype(np.float32) / 255
    texture[:, :, :3] *= texture[:, :, 3, None]
    vertices = layer["vertices"]
    for tri in layer["triangles"]:
        src = vertices[tri].astype(np.float32)
        dst = moved[tri].astype(np.float32)
        _sx, _sy, _sw, _sh = cv2.boundingRect(src)
        dx, dy, dw, dh = cv2.boundingRect(dst)
        if dx < 0 or dy < 0 or dx + dw > w or dy + dh > h:
            continue
        source = texture
        matrix = cv2.getAffineTransform(src, dst - np.float32([dx, dy]))
        warped = cv2.warpAffine(source, matrix, (dw, dh), flags=cv2.INTER_LINEAR)
        mask = np.zeros((dh, dw), np.uint8)
        cv2.fillConvexPoly(mask, np.rint(dst - [dx, dy]).astype(np.int32), 1)
        roi = out[dy : dy + dh, dx : dx + dw]
        roi[mask > 0] = warped[mask > 0]
    a = out[:, :, 3]
    out[:, :, :3] /= np.maximum(a[:, :, None], 1e-6)
    before = triangle_area(vertices[layer["triangles"]])
    after = triangle_area(moved[layer["triangles"]])
    ratio = after / before
    return np.rint(np.clip(out, 0, 1) * 255).astype(np.uint8), {
        "flipped_triangles": int(np.count_nonzero(ratio <= 0)),
        "min_area_ratio": float(ratio.min()),
        "max_area_ratio": float(ratio.max()),
    }


def over(base, rgba):
    a = rgba[:, :, 3, None].astype(np.float32) / 255
    return np.rint(base * (1 - a) + rgba[:, :, :3] * a).astype(np.uint8)


def spring_track(forcing, fps, frequency=3, damping=0.65):
    x = 0.0
    v = 0.0
    result = []
    dt = 1 / fps
    omega = 2 * np.pi * frequency
    for target in forcing:
        for _ in range(4):
            v += (omega * omega * (target - x) - 2 * damping * omega * v) * dt / 4
            x += v * dt / 4
        result.append(x)
    return np.array(result)
