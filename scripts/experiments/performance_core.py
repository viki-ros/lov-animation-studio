"""Experimental actor-independent intent contracts and deterministic performance math.

Not imported by production. Constraints are not evidence of visual correctness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, model_validator


class PerformanceIntent(BaseModel):
    id: str
    actor: str
    action: Literal["notice", "locomote", "pickup", "carry", "release", "react", "idle"]
    start_frame: int = Field(ge=0)
    frames: int = Field(gt=0)
    skill: str | None = None
    destination: tuple[float, float] | None = None
    orientation_deg: float | None = None
    gaze_target: str | None = None
    object_id: str | None = None
    emotion: str = "neutral"
    after_event: str | None = None
    emit_event: str | None = None


class PerformanceSpec(BaseModel):
    schema_version: str = "P05-experimental-1"
    fps: int = Field(default=16, gt=0)
    frames: int = Field(gt=0)
    actors: dict
    objects: dict
    targets: dict
    intents: list[PerformanceIntent]

    @model_validator(mode="after")
    def validate_schedule(self):
        ids = set()
        events = {}
        for intent in self.intents:
            if intent.emit_event:
                if intent.emit_event in events:
                    raise ValueError("Event producers must be unique")
                events[intent.emit_event] = intent.start_frame + intent.frames
        for intent in self.intents:
            if intent.object_id is not None and intent.object_id not in self.objects:
                raise ValueError("Unknown interaction object")
            if intent.after_event and events.get(intent.after_event, self.frames + 1) > intent.start_frame:
                raise ValueError("Reaction requires an earlier causal event")
        for actor in self.actors:
            occupied = set()
            for step in (i for i in self.intents if i.actor == actor):
                if step.id in ids:
                    raise ValueError("Intent IDs must be unique")
                ids.add(step.id)
                times = set(range(step.start_frame, step.start_frame + step.frames))
                if max(times) >= self.frames or times & occupied:
                    raise ValueError("Actor schedule overlaps or exceeds scene")
                occupied |= times
                if (
                    step.gaze_target is not None
                    and step.gaze_target not in self.targets
                    and step.gaze_target not in self.actors
                    and step.gaze_target not in self.objects
                ):
                    raise ValueError("Unknown gaze target")
            if occupied != set(range(self.frames)):
                raise ValueError("Each actor needs an explicit continuous schedule")
        if any(i.actor not in self.actors for i in self.intents):
            raise ValueError("Unknown actor")
        return self


@dataclass
class SkillCapability:
    id: str
    frames: int
    fps: int
    orientation_deg: float | None
    root_delta: tuple[float, float]
    compatible_actions: tuple[str, ...]
    loopable: bool = False
    mirrorable: bool = False

    def require(self, intent, fps):
        if fps != self.fps:
            raise ValueError("Prepare a native-cadence asset; fractional frame stepping is forbidden")
        if intent.action not in self.compatible_actions:
            raise ValueError("Skill cannot execute action")
        if intent.frames > self.frames and not self.loopable:
            raise ValueError("Skill is too short; no arbitrary hold/loop")


class OwnershipLedger:
    def __init__(self, initial):
        self.owner = initial
        self.events = []

    def transfer(self, frame, expected_owner, new_owner, event):
        if expected_owner != self.owner:
            raise ValueError("Object ownership precondition failed")
        if self.events and frame <= self.events[-1]["frame"]:
            raise ValueError("Ownership events must be strictly ordered")
        self.events.append({"frame": frame, "from": self.owner, "to": new_owner, "event": event})
        self.owner = new_owner


def minimum_jerk(start, end, count):
    if count < 2:
        raise ValueError("Trajectory needs at least two frames")
    u = np.linspace(0, 1, count)
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    return np.asarray(start) + (np.asarray(end) - start) * s[:, None]


def loop_index(frame, native_frames):
    # Closed first/last endpoint: exclude repeated endpoint, not uneven holds.
    if native_frames < 3:
        raise ValueError("Loop needs a nonempty native cycle")
    return frame % (native_frames - 1)


def observed_goal_error(observed, target):
    return float(np.linalg.norm(np.asarray(observed) - target))


def immutable_prop_transform(center, size):
    w, h = size
    return np.array([[1, 0, center[0] - w / 2], [0, 1, center[1] - h / 2]], np.float32)


def object_candidate(rgba, reference, predicted=None, expected_extent=None):
    """Reference-chroma component tracker. Returns observation/confidence, never a fake socket."""
    mask = reference[:, :, 3] > 200
    ref = cv2.cvtColor(reference[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    center = np.median(ref[mask, 1:], axis=0)
    lab = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    distance = np.linalg.norm(lab[:, :, 1:] - center, axis=2)
    candidates = ((distance < 13) & (rgba[:, :, 3] > 90)).astype(np.uint8)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(candidates, 8)
    options = []
    area_ref = max(np.count_nonzero(mask), 1)
    for i in range(1, n):
        _x, _y, _w, _h, area = stats[i]
        if area < 12 or area > area_ref * 4:
            continue
        c = centers[i]
        proximity = 0 if predicted is None else np.linalg.norm(c - predicted)
        if predicted is not None and proximity > max(60, (expected_extent or 30) * 2):
            continue
        score = proximity + 15 * abs(np.log(max(area, 1) / area_ref))
        options.append((score, i))
    if not options:
        return None, 0.0, np.zeros_like(candidates)
    score, i = min(options)
    return centers[i], float(np.exp(-score / 60)), (labels == i).astype(np.uint8)


def extract_contact_candidates(previous_rgb, rgb, alpha, previous_matrix, matrix, ground, tolerance=8):
    gray0 = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    gray1 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    yy, _ = np.where(alpha > 200)
    if not len(yy):
        return []
    region = np.zeros_like(alpha)
    bottom = int(yy.max())
    region[max(0, bottom - 18) :] = (alpha[max(0, bottom - 18) :] > 200) * 255
    p = cv2.goodFeaturesToTrack(gray0, 24, 0.03, 3, mask=region)
    if p is None:
        return []
    q, ok, err = cv2.calcOpticalFlowPyrLK(gray0, gray1, p, None, winSize=(15, 15), maxLevel=2)
    if q is None:
        return []
    values = []
    for p0, p1, valid, e in zip(p[:, 0], q[:, 0], ok[:, 0], err[:, 0], strict=True):
        w0 = previous_matrix[:, :2] @ p0 + previous_matrix[:, 2]
        w1 = matrix[:, :2] @ p1 + matrix[:, 2]
        if valid and e < 15 and abs(p1[1] - p0[1]) <= 0.9 and abs(w0[1] - ground) < tolerance:
            values.append(float(np.linalg.norm(w1 - w0)))
    return values


def torso_root(alpha):
    """Alpha centroid in the torso band; a root proxy, not an anatomical landmark."""
    yy, _xx = np.where(alpha > 128)
    if not len(yy):
        raise ValueError("Empty actor")
    y0, y1 = int(yy.min()), int(yy.max())
    band = (
        (alpha > 128)
        & (np.indices(alpha.shape)[0] >= y0 + 0.42 * (y1 - y0))
        & (np.indices(alpha.shape)[0] <= y0 + 0.76 * (y1 - y0))
    )
    _y, x = np.where(band)
    return np.array([float(np.mean(x)), float(y1)])


def choose_skill(intent, catalog, start, fps, tolerance=12):
    options = []
    for skill in catalog.values():
        if intent.skill and intent.skill != skill.id:
            continue
        try:
            skill.require(intent, fps)
        except ValueError:
            continue
        error = (
            0
            if intent.destination is None
            else observed_goal_error(np.asarray(start) + skill.root_delta, intent.destination)
        )
        if error > tolerance:
            continue
        options.append((error, skill.id))
    if not options:
        raise ValueError(
            f"No feasible native skill for intent {intent.id}; request a capability, do not glide or hold"
        )
    return catalog[min(options)[1]]


def remove_embedded_prop(rgba, observed_mask):
    """Automatic source-prop de-embedding; immutable prop is rendered independently.

    RGB+alpha Telea fill is a local approximation. Source hand/object occlusion can fail.
    """
    mask = cv2.dilate(observed_mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    clean = rgba.copy()
    if np.any(mask):
        clean[:, :, :3] = cv2.inpaint(rgba[:, :, :3], mask, 3, cv2.INPAINT_TELEA)
        clean[:, :, 3] = cv2.inpaint(rgba[:, :, 3], mask, 3, cv2.INPAINT_TELEA)
    return clean
