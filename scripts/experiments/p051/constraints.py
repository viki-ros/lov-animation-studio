"""Generic experimental grasp constraints, texture tracking and independent audit math."""

from __future__ import annotations

import itertools

import cv2
import numpy as np


def track_points(frames, points, fb_tolerance=1.5):
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    tracks = [points[:, 0].copy()]
    validity = [np.ones(len(points), bool)]
    for previous, current in itertools.pairwise(frames):
        a = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
        b = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
        nextp, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(21, 21), maxLevel=3)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, nextp, None, winSize=(21, 21), maxLevel=3)
        valid = (
            (ok[:, 0] > 0)
            & (rev[:, 0] > 0)
            & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < fb_tolerance)
            & validity[-1]
        )
        points = np.where(valid[:, None, None], nextp, points)
        tracks.append(points[:, 0].copy())
        validity.append(valid)
    return np.array(tracks), np.array(validity)


def grasp_transform(left, right, size, maximum_span, minimum_confidence, confidence):
    if confidence < minimum_confidence:
        raise ValueError("Uncertain semantic hand observation: do not attach")
    if np.linalg.norm(np.asarray(left) - right) > maximum_span:
        raise ValueError("Hands do not support a shared grasp")
    center = (np.asarray(left) + right) / 2
    w, h = size
    return np.array([[1, 0, center[0] - w / 2], [0, 1, center[1] - h / 2]], np.float32)


def independent_contact_error(driving_point, observer_point):
    if observer_point is None:
        return None
    return float(np.linalg.norm(np.asarray(driving_point) - observer_point))


def semantic_hand_mask(rgb, alpha, point, radius):
    """GrabCut proposal around a semantic seed; no claim of finger segmentation accuracy."""
    h, w = alpha.shape
    x, y = np.rint(point).astype(int)
    r = max(4, int(radius))
    x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(w, x + r + 1), min(h, y + r + 1)
    out = np.zeros_like(alpha)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return out
    roi = rgb[y0:y1, x0:x1]
    labels = np.full(roi.shape[:2], cv2.GC_PR_BGD, np.uint8)
    yy, xx = np.indices(labels.shape)
    distance = np.hypot(xx - (x - x0), yy - (y - y0))
    labels[distance < r * 0.65] = cv2.GC_PR_FGD
    labels[distance < 2] = cv2.GC_FGD
    labels[(alpha[y0:y1, x0:x1] < 128) | (distance > r * 0.95)] = cv2.GC_BGD
    cv2.grabCut(roi, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    out[y0:y1, x0:x1] = np.where((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), alpha[y0:y1, x0:x1], 0)
    return out


def local_face_control(rgb, eyes, eye_radius, head_center, gaze, blink, nod):
    """Bounded 2D resampling of existing painted face; no new pixels/models or lip sync."""
    h, w = rgb.shape[:2]
    yy, xx = np.indices((h, w), dtype=np.float32)
    mx = xx.copy()
    my = yy.copy()
    for cx, cy in eyes:
        weight = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * eye_radius**2))
        mx -= gaze * eye_radius * 0.18 * weight
        my += (yy - cy) * blink * 0.7 * weight
    cx, cy = head_center
    weight = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (eye_radius * 5) ** 2))
    my -= nod * eye_radius * 0.20 * weight
    return cv2.remap(rgb, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def parse_point(value, crop, extent):
    """Strict declared coordinate contract; never guess units or clamp a bad observation."""
    if value is None:
        return None
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.all(np.isfinite(point)) or np.any(point < 0) or np.any(point > extent):
        raise ValueError("Coordinate observation violates declared extent")
    x0, y0, x1, y1 = crop
    return np.array([x0, y0]) + point / extent * np.array([x1 - x0, y1 - y0])


class GraspController:
    """Explicit independent-contact preconditions; never attach to an unverified socket."""

    def __init__(self, size, world_position, tolerance=5):
        self.size = tuple(size)
        self.position = np.array(world_position, float)
        self.owner = "world"
        self.tolerance = tolerance
        self.events = []

    def grasp(self, frame, actor, left, right, observer_contact, observer_center, confidence=1):
        matrix = grasp_transform(left, right, self.size, max(self.size) * 2, 0.8, confidence)
        proposed = matrix[:, 2] + np.array(self.size) / 2
        if (
            observer_contact is not True
            or observer_center is None
            or independent_contact_error(proposed, observer_center) > self.tolerance
        ):
            raise ValueError("Independent grasp/contact validation failed")
        if self.owner != "world":
            raise ValueError("Object already has an owner")
        self.owner = actor
        self.position = proposed
        self.events.append({"frame": frame, "owner": actor, "event": "grasp"})

    def carry(self, left, right, observer_contact, observer_center, confidence=1):
        if self.owner == "world":
            raise ValueError("Cannot carry without grasp")
        matrix = grasp_transform(left, right, self.size, max(self.size) * 2, 0.8, confidence)
        proposed = matrix[:, 2] + np.array(self.size) / 2
        if (
            observer_contact is not True
            or observer_center is None
            or independent_contact_error(proposed, observer_center) > self.tolerance
        ):
            raise ValueError("Lost independent contact; hold execution for review")
        self.position = proposed
        return matrix

    def release(self, frame, destination, observed_bottom, independent_floor_contact):
        if self.owner == "world":
            raise ValueError("Release requires character ownership")
        if (
            independent_floor_contact is not True
            or observed_bottom is None
            or independent_contact_error(destination, observed_bottom) > self.tolerance
        ):
            raise ValueError("Independent placement/contact validation failed")
        self.owner = "world"
        self.position = np.asarray(observed_bottom) - [0, self.size[1] / 2]
        self.events.append({"frame": frame, "owner": "world", "event": "release"})


def prop_contact_shadow(alpha, matrix, ground_y, key_xy, independent_contact_verified):
    from scripts.experiments.appearance_core import painted_shadow

    if independent_contact_verified is not True:
        return np.zeros((1080, 1920), np.float32)
    return painted_shadow(alpha, matrix, ground_y, key_xy)


def compose_grasp_layers(background, prop_rgba, prop_matrix, hand_back_rgba, hand_front_rgba):
    """Ordered 2D alpha layers. Reliable anatomical occlusion masks must come from outside."""
    h, w = background.shape[:2]

    def over(base, rgba, matrix=None):
        a = rgba[:, :, 3].astype(np.float32) / 255
        color = rgba[:, :, :3].astype(np.float32) / 255 * a[:, :, None]
        if matrix is not None:
            a = cv2.warpAffine(a, matrix, (w, h))
            color = cv2.warpAffine(color, matrix, (w, h))
        return color + base * (1 - a[:, :, None])

    result = background.astype(np.float32) / 255
    result = over(result, hand_back_rgba)
    result = over(result, prop_rgba, prop_matrix)
    result = over(result, hand_front_rgba)
    return np.rint(np.clip(result * 255, 0, 255)).astype(np.uint8)
