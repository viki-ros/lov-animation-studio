"""P0.3 experiment invariants; no claim about artistic motion quality."""

import numpy as np
import pytest

from scripts.render_p03_stress import align_stage, pose, prop_only, timeline
from scripts.run_p03_stress_test import recover_small_props


def test_p03_native_timeline_is_exactly30s_and_reuses_full_old_endpoints():
    seq = timeline()
    assert len(seq) == 30 * 16
    assert seq[56:58] == [("walk", 56), ("bridge", 0)]
    assert seq[85:87] == [("bridge", 28), ("turn", 0)]
    assert seq[199:201] == [("pickup", 56), ("carry", 0)]
    assert seq[-1] == ("idle", 34)
    assert sum(k in {"carry", "pivot", "setdown", "idle"} for k, _ in seq) == 166


def test_detached_small_prop_recovery_has_no_hand_entered_object_coordinate():
    rgb = np.full((120, 180, 3), [235, 228, 216], np.uint8)
    alpha = np.zeros((120, 180), np.uint8)
    rgb[20:100, 30:70] = [80, 110, 60]
    alpha[20:100, 30:70] = 255
    # A small chromatic foreground object at an arbitrary near-ground location.
    rgb[87:100, 118:130] = [190, 80, 40]
    result = recover_small_props(rgb, alpha)
    assert result[91, 123] > 200
    assert result[45, 150] == 0
    np.testing.assert_array_equal(result[30:90, 35:65], alpha[30:90, 35:65])


def test_release_prop_extraction_keeps_detached_object_without_character():
    rgba = np.zeros((120, 180, 4), np.uint8)
    rgba[20:100, 30:70] = [80, 110, 60, 255]
    rgba[88:100, 118:130] = [190, 80, 40, 255]
    prop = prop_only(rgba)
    assert prop[91, 123, 3] > 128
    assert prop[50, 50, 3] == 0
    with pytest.raises(ValueError, match="Released object"):
        prop_only(rgba[:, :90])


def test_contact_chaining_uses_measured_foot_not_fixed_character_offset():
    rgba = np.zeros((60, 80, 4), np.uint8)
    rgba[10:51, 22:38] = [90, 80, 70, 255]
    a = {
        "reg": {"anchor_px": [25, 50]},
        "frames": [{"root_x_px": 25}],
        "unit": 1.31,
        "mode": "stationary",
        "rgba": [rgba],
    }
    target = np.array([615.2, 921.1])
    stage = align_stage(a, 0, target)
    _, foot = pose(a, 0, stage)
    np.testing.assert_allclose(foot, target, atol=1e-4)


def test_release_color_reference_separates_prop_touching_body():
    reference = np.zeros((30, 30, 4), np.uint8)
    reference[5:25, 8:20] = [190, 80, 40, 255]
    rgba = np.zeros((120, 180, 4), np.uint8)
    rgba[20:100, 30:70] = [50, 75, 45, 255]
    rgba[88:100, 68:82] = [190, 80, 40, 255]
    prop = prop_only(rgba, reference)
    assert prop[94, 77, 3] > 128
    assert prop[50, 50, 3] == 0
