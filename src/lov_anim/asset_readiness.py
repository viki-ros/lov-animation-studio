"""Capability-specific admission for reviewed painted assets, independent of any story.

Checks artifact integrity and explicit preparation evidence. This is not an artistic
quality detector; human review records remain human-authored input.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

CAPABILITY_REQUIREMENTS = {
    "locomotion": {"ground_contacts", "stance_poses"},
    "grasp": {"grasp_contacts", "open_grasp", "closed_grasp", "front_occlusion", "rear_occlusion"},
    "gaze": {"eye_regions", "closed_eyelids"},
    "turn": {"view_coverage", "hidden_surfaces"},
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assess_asset(manifest: dict[str, Any], root: Path, capabilities: list[str]) -> dict[str, Any]:
    """Fail closed on missing, changed, inferred or unreviewed capability evidence.

    Roles belong to the asset (paws/wings/tentacles are all possible), not a fixed
    human skeleton. An approval must refer to the exact file hash under review.
    """
    defects, pending = [], []
    if manifest.get("schema_version") != 1:
        defects.append("Unsupported or missing asset schema_version")
    if not manifest.get("asset_id"):
        defects.append("Missing asset_id")
    joints = manifest.get("joints", {})
    if not isinstance(joints, dict) or not joints:
        defects.append("Missing semantic joint graph")
        joints = {}
    for name, parent in joints.items():
        visited = {name}
        while parent is not None:
            if not isinstance(parent, str) or parent not in joints:
                defects.append(f"Unknown parent in joint path {name}")
                break
            if parent in visited:
                defects.append(f"Cycle in joint path {name}")
                break
            visited.add(parent)
            parent = joints[parent]
    required = {"canonical_art", "layered_art", "pose_validation"}
    for capability in capabilities:
        if capability not in CAPABILITY_REQUIREMENTS:
            defects.append(f"Unsupported capability: {capability}")
        else:
            required.update(CAPABILITY_REQUIREMENTS[capability])
    evidence = manifest.get("evidence", {})
    if not isinstance(evidence, dict):
        evidence = {}
    verified = []
    for role in sorted(required):
        record = evidence.get(role)
        if not isinstance(record, dict):
            defects.append(f"Missing evidence: {role}")
            continue
        rel = record.get("path")
        if not isinstance(rel, str) or not rel:
            defects.append(f"Missing artifact path: {role}")
            continue
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            defects.append(f"Unavailable artifact: {role}")
            continue
        digest = sha256(path)
        if record.get("sha256") != digest:
            defects.append(f"Changed or unhashed artifact: {role}")
            continue
        review = record.get("human_review", {})
        if not isinstance(review, dict) or not (
            review.get("decision") == "approved"
            and review.get("reviewer")
            and review.get("reviewed_at")
            and review.get("sha256") == digest
        ):
            pending.append(f"Human review required: {role}")
        if record.get("provenance") == "inferred_unreviewed":
            defects.append(f"Unreviewed inferred artwork: {role}")
        verified.append({"role": role, "path": str(path), "sha256": digest})
    return {
        "asset_id": manifest.get("asset_id"),
        "requested_capabilities": capabilities,
        "technical_ready": not defects,
        "human_review_complete": not defects and not pending,
        "eligible": not defects and not pending,
        "defects": defects,
        "pending_human_review": pending,
        "verified_artifacts": verified,
        "quality_status": "No artistic quality inferred from these checks",
    }
