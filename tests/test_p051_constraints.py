"""Hard failure regressions and observation contracts, not artistic acceptance tests."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.experiments.p051.admission import associate, decide_clip
from scripts.experiments.p051.constraints import GraspController, local_face_control, parse_point


def test_reference_association_is_not_largest_component():
    mask = np.ones((4, 4), bool)
    candidates = [
        {"id": 1, "area": 1000, "embedding": np.array([0.0, 1.0]), "mask": mask, "matches": 16},
        {"id": 2, "area": 20, "embedding": np.array([1.0, 0.0]), "mask": mask, "matches": 12},
    ]
    selected, evidence = associate(candidates, np.array([1.0, 0.0]))
    assert selected["id"] == 2
    assert evidence["unauthorized_component"]


def test_incomplete_or_uncertain_motion_is_not_admitted():
    rows = [{"frame": 0, "uncertain": False}, {"frame": 1, "uncertain": False}]
    assert decide_clip(rows, 3)["status"] == "QUARANTINED"
    assert decide_clip(rows, 2)["status"] == "QUARANTINED"
    assert decide_clip(rows, 2, {0: "clear", 1: "uncertain"})["status"] == "QUARANTINED"
    rows[1]["semantic_corruption"] = True
    assert decide_clip(rows, 2, {0: "clear", 1: "clear"})["status"] == "REJECTED"


def test_coordinates_never_silently_change_units():
    with pytest.raises(ValueError, match="declared extent"):
        parse_point([354, 526], [0, 0, 832, 480], 1)
    np.testing.assert_allclose(parse_point([500, 500], [100, 200, 300, 400], 1000), [200, 300])
    assert parse_point(None, [0, 0, 100, 100], 1000) is None


def test_object_requires_independent_grasp_and_release():
    c = GraspController((20, 20), (0, 0))
    with pytest.raises(ValueError, match="Independent grasp"):
        c.grasp(0, "actor", (90, 100), (110, 100), None, None)
    c.grasp(0, "actor", (90, 100), (110, 100), True, (101, 100))
    with pytest.raises(ValueError, match="Lost independent"):
        c.carry((90, 100), (110, 100), True, (200, 100))
    with pytest.raises(ValueError, match="placement"):
        c.release(5, (100, 120), (111, 120), True)
    c.release(5, (100, 120), (102, 120), True)
    assert c.owner == "world" and c.size == (20, 20)
    np.testing.assert_allclose(c.position, [102, 110])


def test_face_control_is_identity_for_zero_intentions():
    rgb = np.random.default_rng(10).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    result = local_face_control(rgb, [(30, 30), (60, 30)], 5, (45, 35), 0, 0, 0)
    np.testing.assert_array_equal(result, rgb)


def test_real_failed_pip_clip_and_strap_regressions_are_retained():
    root = Path(__file__).resolve().parents[1]
    path = root / "benchmarks/2026-11-28_P051_v001/QUARANTINE_MANIFEST.json"
    assert path.exists(), "Run exhaustive real-asset benchmark before regression suite"
    rows = json.loads(path.read_text())
    failed = next(r for r in rows if r["clip"] == "partner_react")
    assert failed["status"] == "REJECTED" and 24 in failed["failed_frames"]
    assert not failed["library_admitted"]
    legacy = json.loads((root / "benchmarks/2026-11-28_P05_v001/PROP_SOURCE_OBSERVATIONS.json").read_text())
    strap = next(r for r in legacy if r["clip"] == "carry_to" and r["frame"] == 64)
    assert strap["observed"] and strap["confidence"] > 0.15
    independent = json.loads(
        (root / "benchmarks/2026-11-28_P051_v001/2026-11-28_LOV_P051_v001_GRASP_AUDIT.json").read_text()
    )
    carry = next(r for r in independent["explicit_0_to1000_results"] if r["clip"] == "carry_to")
    assert carry["execution"].startswith("BLOCKED") and carry["verified_observations"] == 0
    assert carry["max_hand_disagreement_world_px"] > 5
    # Chroma-based strap placement is not accepted as a semantic/independent contact.
    c = GraspController((40, 40), (0, 0))
    with pytest.raises(ValueError, match="Independent grasp"):
        c.grasp(0, "actor", (100, 100), (120, 100), False, (110, 65))


def test_occlusion_layer_order_requires_correct_masks_not_a_socket():
    from scripts.experiments.p051.constraints import compose_grasp_layers

    bg = np.full((3, 3, 3), 255, np.uint8)
    prop = np.zeros((3, 3, 4), np.uint8)
    prop[:] = [200, 20, 10, 255]
    back = np.zeros_like(prop)
    back[1, 1] = [0, 255, 0, 255]
    front = np.zeros_like(prop)
    front[0, 0] = [0, 0, 255, 255]
    result = compose_grasp_layers(bg, prop, np.array([[1, 0, 0], [0, 1, 0]], np.float32), back, front)
    np.testing.assert_array_equal(result[0, 0], [0, 0, 255])
    np.testing.assert_array_equal(result[1, 1], [200, 20, 10])
