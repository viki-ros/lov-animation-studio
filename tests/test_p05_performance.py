"""Intent failure modes and invariant contracts; no artistic acceptance scores."""

import numpy as np
import pytest

from scripts.experiments.performance_core import (
    OwnershipLedger,
    PerformanceIntent,
    SkillCapability,
    choose_skill,
    immutable_prop_transform,
    loop_index,
    minimum_jerk,
    torso_root,
)
from scripts.p05_scene_config import scene


def test_native_skill_refuses_missing_travel_and_fractional_cadence():
    intent = PerformanceIntent(
        id="move", actor="actor", action="locomote", start_frame=0, frames=17, destination=(100, 0)
    )
    skill = SkillCapability("stationary", 17, 16, 0, (0, 0), ("locomote",))
    with pytest.raises(ValueError, match="No feasible"):
        choose_skill(intent, {skill.id: skill}, (0, 0), 16)
    skill.root_delta = (100, 0)
    assert choose_skill(intent, {skill.id: skill}, (0, 0), 16) is skill
    with pytest.raises(ValueError, match="fractional"):
        skill.require(intent, 24)


def test_ownership_rejects_double_owner_and_retroactive_transfer():
    ledger = OwnershipLedger("world")
    ledger.transfer(10, "world", "actor", "grasp")
    with pytest.raises(ValueError, match="precondition"):
        ledger.transfer(11, "world", "other", "grasp")
    with pytest.raises(ValueError, match="ordered"):
        ledger.transfer(9, "actor", "world", "release")
    ledger.transfer(20, "actor", "world", "release")
    assert ledger.owner == "world"


def test_scene_is_continuous_and_unknown_target_is_rejected():
    specification = scene()
    assert specification.frames / specification.fps == 26
    data = specification.model_dump()
    data["intents"][0]["gaze_target"] = "absent"
    with pytest.raises(ValueError, match="Unknown gaze"):
        type(specification).model_validate(data)


def test_reaction_cannot_anticipate_missing_or_future_event():
    specification = scene()
    data = specification.model_dump()
    data["intents"][0]["after_event"] = "pot_placed"
    with pytest.raises(ValueError, match="earlier causal"):
        type(specification).model_validate(data)
    data["intents"][0]["after_event"] = "nonexistent"
    with pytest.raises(ValueError, match="earlier causal"):
        type(specification).model_validate(data)


def test_loop_excludes_closed_endpoint_and_prop_does_not_rescale():
    assert [loop_index(i, 5) for i in range(9)] == [0, 1, 2, 3, 0, 1, 2, 3, 0]
    for center in [(0, 0), (150, 220)]:
        np.testing.assert_array_equal(immutable_prop_transform(center, (30, 40))[:, :2], np.eye(2))


def test_torso_root_does_not_follow_swinging_bottom_limb():
    a = np.zeros((100, 150), np.uint8)
    a[10:90, 50:90] = 255
    b = a.copy()
    b[85:90, 90:120] = 255
    assert torso_root(a)[0] == torso_root(b)[0]
    path = minimum_jerk(np.array([0, 0]), np.array([100, 0]), 65)
    np.testing.assert_allclose(path[[0, -1]], [[0, 0], [100, 0]])
    assert np.linalg.norm(path[1] - path[0]) < np.linalg.norm(path[32] - path[31])
