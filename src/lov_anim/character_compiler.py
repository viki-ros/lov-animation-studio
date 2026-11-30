"""Experimental character-asset compiler. Outputs proposals, never approved rigs.

The director proposes semantic regions; deterministic tools expose uncertainty.
No human topology is assumed and no hidden surface is silently invented.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from lov_anim.asset_readiness import assess_asset

NAME = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
CAPABILITIES = {"gaze", "grasp", "locomotion", "turn"}


def _point(value):
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(
            isinstance(n, (int, float)) and not isinstance(n, bool) and math.isfinite(n) and 0 <= n <= 1
            for n in value
        )
    )


def validate_proposal(proposal):
    """Validate untrusted director data before allowing file or geometry operations."""
    if not isinstance(proposal, dict):
        raise TypeError("Proposal must be an object")
    regions, joints = proposal.get("regions"), proposal.get("joints")
    if not isinstance(regions, list) or not 1 <= len(regions) <= 24:
        raise ValueError("regions must contain 1–24 parts")
    if not isinstance(joints, list) or not 1 <= len(joints) <= 48:
        raise ValueError("joints must contain 1–48 named joints")
    ids = set()
    for part in regions:
        if (
            not isinstance(part, dict)
            or not isinstance(part.get("id"), str)
            or not NAME.fullmatch(part["id"])
        ):
            raise ValueError("Each region needs a safe lowercase identifier")
        if part["id"] in ids:
            raise ValueError(f"Duplicate region: {part['id']}")
        ids.add(part["id"])
        poly = part.get("polygon")
        if not isinstance(poly, list) or not 3 <= len(poly) <= 32 or not all(_point(p) for p in poly):
            raise ValueError(f"Invalid normalized polygon: {part['id']}")
        if abs(cv2.contourArea(np.array(poly, dtype=np.float32))) < 0.0005:
            raise ValueError(f"Degenerate region: {part['id']}")
    graph = {}
    for joint in joints:
        if (
            not isinstance(joint, dict)
            or not isinstance(joint.get("id"), str)
            or not NAME.fullmatch(joint["id"])
        ):
            raise ValueError("Each joint needs a safe lowercase identifier")
        if joint["id"] in graph or not _point(joint.get("point")):
            raise ValueError(f"Duplicate joint or invalid point: {joint['id']}")
        parent = joint.get("parent")
        if parent is not None and (not isinstance(parent, str) or not NAME.fullmatch(parent)):
            raise ValueError("Invalid parent joint")
        graph[joint["id"]] = parent
    for name, first_parent in graph.items():
        seen, parent = {name}, first_parent
        while parent is not None:
            if parent not in graph or parent in seen:
                raise ValueError(f"Joint graph has missing parent or cycle at {name}")
            seen.add(parent)
            parent = graph[parent]
    return proposal


def propose_feedback(proposal, image):
    """Geometry diagnostics, not an anatomy or identity detector."""
    validate_proposal(proposal)
    arr = np.array(image.convert("RGBA"))
    h, w = arr.shape[:2]
    foreground = arr[:, :, 3] > 128
    coverage = np.zeros((h, w), np.uint8)
    warnings = []
    for part in proposal["regions"]:
        mask = np.zeros((h, w), np.uint8)
        poly = np.rint(np.array(part["polygon"]) * [w - 1, h - 1]).astype(np.int32)
        cv2.fillPoly(mask, [poly], 1)
        selected = mask > 0
        count = int(selected.sum())
        intersection = int((selected & foreground).sum())
        if not intersection:
            warnings.append(f"Region {part['id']} covers no visible foreground; inspect its polygon.")
        elif intersection / max(1, count) < 0.3:
            warnings.append(f"Region {part['id']} is mostly outside the visible silhouette; refine it.")
        coverage |= mask
    uncovered = int((foreground & (coverage == 0)).sum())
    total = int(foreground.sum())
    if not total:
        warnings.append("Source has no visible alpha; provide an isolated transparent character.")
    elif uncovered / total > 0.1:
        warnings.append(f"Regions omit {uncovered / total:.1%} of visible foreground; inspect coverage.")
    for joint in proposal["joints"]:
        x = min(w - 1, round(joint["point"][0] * (w - 1)))
        y = min(h - 1, round(joint["point"][1] * (h - 1)))
        if not foreground[y, x]:
            warnings.append(f"Joint {joint['id']} lies outside visible alpha; verify or correct it.")
    return {"foreground_pixels": total, "uncovered_pixels": uncovered, "warnings": warnings}


def compile_pack(source: Path, output: Path, asset_id: str, proposal: dict, capabilities: list[str]):
    """Save reviewable proposed layers, provenance and capability gaps without overwrite."""
    validate_proposal(proposal)
    if not NAME.fullmatch(asset_id) or not set(capabilities) <= CAPABILITIES:
        raise ValueError("Invalid asset id or requested capability")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    image = Image.open(source).convert("RGBA")
    feedback = propose_feedback(proposal, image)
    output.mkdir(parents=True)
    shutil.copyfile(source, output / "canonical.png")
    (output / "layers").mkdir()
    arr = np.array(image)
    h, w = arr.shape[:2]
    overlay = Image.new("RGBA", image.size, (239, 231, 212, 255))
    overlay.alpha_composite(image)
    draw = ImageDraw.Draw(overlay)
    parts = []
    for index, part in enumerate(proposal["regions"]):
        poly = np.rint(np.array(part["polygon"]) * [w - 1, h - 1]).astype(np.int32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        layer = arr.copy()
        layer[:, :, 3] = (layer[:, :, 3].astype(np.uint16) * mask // 255).astype(np.uint8)
        name = f"layers/{part['id']}.png"
        Image.fromarray(layer).save(output / name)
        points = [tuple(p) for p in poly]
        color = [(240, 125, 30), (0, 180, 230), (215, 40, 140), (80, 180, 40)][index % 4]
        draw.line(points + [points[0]], fill=(*color, 255), width=max(1, w // 300))
        draw.text(points[0], part["id"], fill=(*color, 255))
        parts.append(
            {
                "id": part["id"],
                "path": name,
                "provenance": "visible_pixels_proposed_region",
                "sha256": hashlib.sha256((output / name).read_bytes()).hexdigest(),
            }
        )
    for joint in proposal["joints"]:
        x, y = joint["point"][0] * (w - 1), joint["point"][1] * (h - 1)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="red")
        draw.text((x + 4, y), joint["id"], fill="red")
    overlay.convert("RGB").save(output / "annotation_review.jpg", quality=94)
    (output / "proposal.json").write_text(json.dumps(proposal, indent=2))
    (output / "feedback.json").write_text(json.dumps(feedback, indent=2))
    manifest = {
        "schema_version": 1,
        "asset_id": asset_id,
        "joints": {j["id"]: j.get("parent") for j in proposal["joints"]},
        "joint_proposals": proposal["joints"],
        "parts": parts,
        "evidence": {
            "canonical_art": {
                "path": "canonical.png",
                "sha256": hashlib.sha256((output / "canonical.png").read_bytes()).hexdigest(),
                "provenance": "provided_reference",
            }
        },
        "requested_capabilities": capabilities,
        "limitations": [
            "Unreviewed vision proposal, not semantic ground truth",
            "Region crops overlap and are not production-ready layered art",
            "No reconstructed hidden surfaces, rig meshes, facial variants or contact assets",
            "Human approval absent",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    readiness = assess_asset(manifest, output, capabilities)
    (output / "readiness.json").write_text(json.dumps(readiness, indent=2))
    return readiness
