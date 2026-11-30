"""Appearance math invariants; independent of any character-specific source art."""

import numpy as np

from scripts.experiments.appearance_core import (
    bounded_offsets,
    edge_premultiply,
    lab,
    likelihoods,
    normalize,
    painted_shadow,
    propagate_probabilities,
)


def test_material_likelihoods_keep_separate_reference_colors():
    im = np.zeros((40, 80, 4), np.uint8)
    im[:, :40] = [70, 100, 60, 255]
    im[:, 40:] = [145, 95, 60, 255]
    prototypes = np.array([lab(im[:, :, :3])[10, 10], lab(im[:, :, :3])[10, 70]])
    p, _ = likelihoods(im, prototypes)
    assert p[20, 15, 0] > 0.9
    assert p[20, 65, 1] > 0.9


def test_correction_limits_and_protected_material_are_enforced():
    delta = bounded_offsets(
        np.array([[90, -70, 80], [10, 80, -70]]), np.array([[10, 70, -80], [90, -80, 70]]), [1, 0]
    )
    np.testing.assert_allclose(delta[1], [0, 0, 0])
    assert np.all(np.abs(delta[0]) <= [9, 10, 10])


def test_additive_lab_correction_preserves_shading_and_alpha():
    im = np.full((64, 64, 4), [100, 125, 85, 255], np.uint8)
    im[:32, :, :3] -= 15
    im[0, :, 3] = 0
    p = np.ones((64, 64, 1), np.float32)
    result = normalize(im, p, np.ones((64, 64), np.float32), np.array([[3, -2, 1]], np.float32))
    np.testing.assert_array_equal(result[:, :, 3], im[:, :, 3])
    np.testing.assert_array_equal(result[0], im[0])
    before = lab(im[:, :, :3])[45, 30, 0] - lab(im[:, :, :3])[15, 30, 0]
    after = lab(result[:, :, :3])[45, 30, 0] - lab(result[:, :, :3])[15, 30, 0]
    assert abs(before - after) < 1


def test_edge_filter_does_not_mix_transparent_background_rgb_into_sprite():
    rgba = np.full((40, 40, 4), [255, 245, 220, 0], np.uint8)
    rgba[10:30, 10:30] = [40, 70, 35, 255]
    p, a = edge_premultiply(rgba)
    valid = a > 1e-4
    recovered = p[valid] / a[valid, None]
    np.testing.assert_allclose(
        recovered, np.tile(np.array([40, 70, 35]) / 255, (len(recovered), 1)), atol=1e-5
    )


def test_temporal_material_flow_handles_changed_canvas_without_rgb_edits():
    old = np.zeros((30, 40, 3), np.uint8)
    now = np.zeros((35, 45, 3), np.uint8)
    p = np.ones((35, 45, 2), np.float32) * 0.5
    result = propagate_probabilities(old, now, np.ones((30, 40, 2), np.float32) * 0.5, p)
    np.testing.assert_array_equal(result, p)


def test_contact_shadow_decays_with_lift():
    alpha = np.zeros((50, 60), np.uint8)
    alpha[10:40, 20:40] = 255
    m = np.array([[1, 0, 100], [0, 1, 260]], np.float32)
    ground = painted_shadow(alpha, m, 300, [500, 100])
    m[1, 2] -= 50
    airborne = painted_shadow(alpha, m, 300, [500, 100])
    assert ground.sum() > airborne.sum() * 30
