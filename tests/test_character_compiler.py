"""Character compiler fails closed on malformed or unreviewed inputs."""

import json

import pytest
from PIL import Image

from lov_anim.character_compiler import compile_pack, propose_feedback, validate_proposal


@pytest.fixture
def winged():
    return {
        "regions": [{"id": "wing", "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]}],
        "joints": [
            {"id": "body", "parent": None, "point": [0.5, 0.5]},
            {"id": "wing_root", "parent": "body", "point": [0.4, 0.5]},
        ],
    }


def test_nonhuman_pack_never_self_approves(tmp_path, winged):
    source = tmp_path / "original.png"
    Image.new("RGBA", (60, 60), (90, 100, 130, 255)).save(source)
    result = compile_pack(source, tmp_path / "pack", "winged", winged, ["gaze", "grasp"])
    assert not result["eligible"]
    assert any("closed_eyelids" in x for x in result["defects"])
    assert (tmp_path / "pack" / "layers" / "wing.png").is_file()
    assert (
        json.loads((tmp_path / "pack" / "manifest.json").read_text())["parts"][0]["provenance"]
        == "visible_pixels_proposed_region"
    )
    with pytest.raises(FileExistsError):
        compile_pack(source, tmp_path / "pack", "winged", winged, ["gaze"])


def test_rejects_cyclic_graph_and_path_traversal(winged):
    winged["joints"][0]["parent"] = "wing_root"
    with pytest.raises(ValueError, match="cycle"):
        validate_proposal(winged)
    winged["regions"][0]["id"] = "../escape"
    with pytest.raises(ValueError, match="identifier"):
        validate_proposal(winged)


def test_reports_region_outside_foreground(winged):
    image = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    assert any("no visible foreground" in x for x in propose_feedback(winged, image)["warnings"])
