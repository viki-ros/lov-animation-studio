"""Regression checks for the isolated P0.2 experiment, not artistic quality assertions."""

import copy
from itertools import pairwise

import numpy as np

from scripts.run_p02_stitch_grounding_test import (
    aligned_stage,
    contact_shadow,
    frame_pose,
    select_sequence,
    silhouette,
    temporal_alpha,
)


def asset():
    rgba = np.zeros((60, 80, 4), np.uint8)
    rgba[10:51, 22:38] = [90, 80, 70, 255]
    return {
        "registration": {"anchor_px": [30, 50]},
        "frames": [{"root_x_px": x} for x in [30, 35, 40]],
        "unit": 1.3,
        "mode": "walk",
        "rgba": [rgba.copy() for _ in range(3)],
    }


def test_native_sequence_includes_exact_walk_and_bridge_endpoints_without_overlap():
    sequence = select_sequence()
    assert len(sequence) == 84
    assert sequence[0] == ("walk", 26)
    assert sequence[30:32] == [("walk", 56), ("bridge", 0)]
    assert sequence[59:61] == [("bridge", 28), ("emotion", 0)]
    assert sequence[-1] == ("emotion", 23)
    assert all(b[1] == a[1] + 1 for a, b in pairwise(sequence) if a[0] == b[0])


def test_contact_alignment_preserves_measured_world_foot_without_rescaling():
    a = asset()
    target = np.array([1023.75, 919.5])
    stage = aligned_stage(a, 0, target)
    _, world = frame_pose(a, 0, stage, 0)
    np.testing.assert_allclose(world, target, atol=1e-4)
    assert a["unit"] == 1.3


def test_walk_root_estimator_cancels_without_changing_source_foot_trajectory():
    a = asset()
    b = copy.deepcopy(a)
    b["frames"][1]["root_x_px"] = 75
    stage = np.array([1100, 920])
    ma, wa = frame_pose(a, 1, stage, 0)
    mb, wb = frame_pose(b, 1, stage, 0)
    np.testing.assert_allclose(ma, mb)
    np.testing.assert_allclose(wa, wb)


def test_temporal_alpha_keeps_endpoints_and_does_not_create_exterior_ghost():
    rgb = [np.full((40, 50, 3), 120, np.uint8) for _ in range(3)]
    alphas = [np.zeros((40, 50), np.uint8) for _ in range(3)]
    for i, alpha in enumerate(alphas):
        alpha[8:32, 10 + i : 30 + i] = 255
        alpha[8:32, 30 + i] = 120 + i * 10
    result = temporal_alpha(rgb, alphas)
    np.testing.assert_array_equal(result[0], alphas[0])
    np.testing.assert_array_equal(result[-1], alphas[-1])
    assert np.max(np.abs(result[1].astype(float) - alphas[1])) <= 16
    assert not np.any(result[1][alphas[1] == 0])


def test_contact_shadow_stays_under_lowest_paw_and_fades_with_lift():
    a = asset()["rgba"][0][:, :, 3]
    cam = {"x": 0, "y": 0, "zoom": 1}
    planted = np.array([[1, 0, 100], [0, 1, 150]], np.float32)
    raised = planted.copy()
    raised[1, 2] -= 24
    on_ground = contact_shadow(a, planted, 200, cam)
    airborne = contact_shadow(a, raised, 200, cam)
    assert airborne.sum() < on_ground.sum() * 0.03
    yy, xx = np.where(on_ground > 0.01)
    assert xx.min() >= 118 and xx.max() <= 142
    assert yy.min() >= 196 and yy.max() <= 206
    assert silhouette(a)["foot"][1] == 50
