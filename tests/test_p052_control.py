"""Control geometry and explicit experiment failures; never artistic acceptance."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.experiments.p052.rig import deform, skin_weights, spring_track, two_bone


def test_articulated_reach_preserves_lengths_and_rejects_unreachable():
    p = two_bone((0, 0), (6, 4), (5, 4))
    np.testing.assert_allclose(np.linalg.norm(np.diff(p, axis=0), axis=1), [5, 4])
    np.testing.assert_allclose(p[-1], [6, 4])
    with pytest.raises(ValueError, match="outside articulated reach"):
        two_bone((0, 0), (20, 0), (5, 4))


def test_nonhuman_multi_segment_weights_and_identity_pose():
    chain = np.array([[0, 0], [3, 4], [7, 4], [9, 8]], float)
    vertices = np.array([[1, 1], [4, 4], [8, 7]], float)
    weights = skin_weights(vertices, chain)
    assert weights.shape == (3, 3)
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    layer = {"controls": chain, "vertices": vertices, "weights": weights}
    np.testing.assert_allclose(deform(layer, chain), vertices, atol=1e-10)


def test_cage_exact_contact_constraints():
    rest = np.array([[0, 0], [10, 0], [5, 7], [4, 3]], float)
    targets = rest.copy()
    targets[2] += [3, 2]
    layer = {"controls": rest, "vertices": rest.copy(), "weights": None}
    np.testing.assert_allclose(deform(layer, targets), targets, atol=1e-10)
    # Exact control vertices are not evidence of a plausible painted foot or grasp.


def test_secondary_motion_is_delayed_and_settles():
    forcing = np.r_[np.zeros(10), np.ones(20), np.zeros(70)]
    track = spring_track(forcing, 16)
    assert 0 < track[10] < 1
    assert abs(track[-1]) < 1e-6


def test_real_p052_failures_not_hidden_by_exact_sockets():
    root = Path(__file__).resolve().parents[1] / "benchmarks/2026-11-28_P052_v001"
    a = json.loads((root / "A_FRAME_AUDIT.json").read_text())
    assert len(a) == 72
    assert any(r["unreachable"] for r in a)
    assert any(any(m["flipped_triangles"] for m in r["mesh"].values()) for r in a)
    assert json.loads((root / "A_TIMING.json").read_text())["human_approved"] is False
