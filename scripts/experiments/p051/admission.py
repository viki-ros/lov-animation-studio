"""Experimental reference/temporal association and fail-closed motion admission.

Descriptors and geometry are evidence, not a universal semantic/anatomy certificate.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AdmissionPolicy:
    minimum_reference_similarity: float = 0.65
    minimum_reference_matches: int = 6
    unexplained_area_ratio: float = 0.08
    minimum_component_pixels: int = 64


def components(alpha, minimum=64):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 128).astype(np.uint8), 8)
    return [
        (i, labels == i, int(stats[i, cv2.CC_STAT_AREA]))
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= minimum
    ]


def reference_features(rgb, mask):
    return cv2.SIFT_create(nfeatures=1200).detectAndCompute(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mask.astype(np.uint8) * 255
    )


def reference_match(reference, image, mask):
    rk, rd = reference
    qk, qd = reference_features(image, mask)
    if rd is None or qd is None or len(qd) < 2:
        return 0, None
    pairs = cv2.BFMatcher().knnMatch(rd, qd, k=2)
    good = [a for a, b in pairs if a.distance < 0.72 * b.distance]
    if len(good) < 4:
        return len(good), None
    src = np.float32([rk[m.queryIdx].pt for m in good])
    dst = np.float32([qk[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
    return int(inliers.sum()) if inliers is not None else 0, matrix


def overlap(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def associate(candidates, reference_embedding, previous_mask=None, policy=AdmissionPolicy()):
    """Select by reference evidence plus temporal support, never by area rank."""
    scored = []
    for c in candidates:
        similarity = float(np.dot(c["embedding"], reference_embedding))
        continuity = overlap(c["mask"], previous_mask) if previous_mask is not None else 0.0
        score = 0.8 * similarity + 0.2 * continuity
        scored.append((score, c, similarity, continuity))
    if not scored:
        return None, {"uncertain": True, "reason": "no foreground component"}
    _, chosen, similarity, continuity = max(scored, key=lambda item: item[0])
    reference_supported = (
        similarity >= policy.minimum_reference_similarity
        and chosen["matches"] >= policy.minimum_reference_matches
    )
    foreign = [c for c in candidates if c["id"] != chosen["id"] and not c.get("allowed_prop", False)]
    foreign_pixels = sum(c["area"] for c in foreign)
    unknown_ratio = foreign_pixels / max(chosen["area"], 1)
    return chosen, {
        "reference_similarity": similarity,
        "reference_matches": chosen["matches"],
        "temporal_iou": continuity,
        "unexplained_area_ratio": unknown_ratio,
        "unauthorized_component": unknown_ratio > policy.unexplained_area_ratio,
        "uncertain": not reference_supported,
        "reason": None if reference_supported else "insufficient independent reference support",
    }


def decide_clip(frame_evidence, expected_frames, semantic_reviews=None):
    indices = [r["frame"] for r in frame_evidence]
    complete = indices == list(range(expected_frames))
    failures = [
        r["frame"] for r in frame_evidence if r.get("unauthorized_component") or r.get("semantic_corruption")
    ]
    uncertain = [r["frame"] for r in frame_evidence if r.get("uncertain", True)]
    semantics_complete = semantic_reviews is not None and set(semantic_reviews) == set(range(expected_frames))
    if failures:
        status = "REJECTED"
    elif (
        not complete
        or uncertain
        or not semantics_complete
        or any(semantic_reviews[i] != "clear" for i in range(expected_frames))
    ):
        status = "QUARANTINED"
    else:
        status = "DIAGNOSTIC_CLEAR"
    return {
        "status": status,
        "complete_frame_coverage": complete,
        "semantic_coverage_complete": semantics_complete,
        "failed_frames": failures,
        "uncertain_frames": uncertain,
        "library_admitted": False,
        "note": "Experimental result; semantic reliability and human visual approval not established. No production library write.",
    }
