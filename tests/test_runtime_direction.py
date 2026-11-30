"""Director output cannot invent controls or send unsafe rig values."""

import pytest

from scripts.experiments.direct_runtime_parameters import validate_plan


def plan(parameter="Look", middle=0.5):
    return {
        "tracks": [
            {"parameter": parameter, "keys": [{"t": 0, "v": 0}, {"t": 1, "v": middle}, {"t": 2, "v": 0}]}
        ]
    }


def test_valid_bounded_performance():
    assert len(validate_plan(plan(), {"Look": [-1, 1]}, 2)) == 1


@pytest.mark.parametrize("value", [2, float("nan"), float("inf"), True])
def test_rejects_unsafe_parameter_values(value):
    with pytest.raises(ValueError):
        validate_plan(plan(middle=value), {"Look": [-1, 1]}, 2)


def test_rejects_invented_control():
    with pytest.raises(ValueError, match="Unsupported"):
        validate_plan(plan("Teleport"), {"Look": [-1, 1]}, 2)


def test_rejects_reversed_time_and_truncated_timeline():
    value = plan()
    value["tracks"][0]["keys"][1]["t"] = 2.5
    with pytest.raises(ValueError):
        validate_plan(value, {"Look": [-1, 1]}, 2)
    with pytest.raises(ValueError):
        validate_plan(plan(), {"Look": [-1, 1]}, 3)
