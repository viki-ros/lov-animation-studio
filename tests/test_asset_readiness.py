from pathlib import Path

from lov_anim.asset_readiness import CAPABILITY_REQUIREMENTS, assess_asset, sha256


def asset(tmp_path):
    p = tmp_path / "reference.txt"
    p.write_text("A synthetic integrity fixture, not character art")
    digest = sha256(p)
    roles = {"canonical_art", "layered_art", "pose_validation"} | set().union(
        *CAPABILITY_REQUIREMENTS.values()
    )
    return {
        "schema_version": 1,
        "asset_id": "arbitrary_many_limbed_character",
        "joints": {"root": None, "wing": "root", "tentacle": "root", "tip": "tentacle"},
        "evidence": {
            role: {
                "path": p.name,
                "sha256": digest,
                "human_review": {
                    "decision": "approved",
                    "reviewer": "fixture_only",
                    "reviewed_at": "2026-11-30",
                    "sha256": digest,
                },
            }
            for role in roles
        },
    }


def test_arbitrary_topology_and_capability_subset(tmp_path):
    manifest = asset(tmp_path)
    del manifest["evidence"]["eye_regions"]
    assert assess_asset(manifest, tmp_path, ["locomotion"])["eligible"]
    assert not assess_asset(manifest, tmp_path, ["gaze"])["eligible"]


def test_approval_cannot_survive_art_change(tmp_path):
    manifest = asset(tmp_path)
    (tmp_path / "reference.txt").write_text("changed")
    result = assess_asset(manifest, tmp_path, ["grasp"])
    assert not result["eligible"]
    assert any("Changed" in x for x in result["defects"])


def test_numeric_geometry_or_agent_status_is_not_human_approval(tmp_path):
    manifest = asset(tmp_path)
    for record in manifest["evidence"].values():
        record["human_review"] = {"decision": "approved", "automated_score": 10}
    result = assess_asset(manifest, tmp_path, ["grasp"])
    assert result["technical_ready"] and not result["eligible"]
    assert result["pending_human_review"]


def test_cycle_missing_parts_and_unreviewed_reconstruction_block(tmp_path):
    manifest = asset(tmp_path)
    manifest["joints"]["root"] = "tip"
    manifest["evidence"]["layered_art"]["provenance"] = "inferred_unreviewed"
    del manifest["evidence"]["closed_grasp"]
    result = assess_asset(manifest, tmp_path, ["grasp"])
    assert not result["eligible"]
    assert any("Cycle" in x for x in result["defects"])
    assert any("closed_grasp" in x for x in result["defects"])


def test_external_paths_and_unknown_capabilities_rejected(tmp_path):
    manifest = asset(tmp_path)
    manifest["evidence"]["canonical_art"]["path"] = str(Path(__file__).resolve())
    result = assess_asset(manifest, tmp_path, ["invented"])
    assert not result["eligible"]
