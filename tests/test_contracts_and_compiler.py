"""Unit tests for the 5 Core Data Contracts, Autonomous RigCompiler, and SQLite Store."""

from __future__ import annotations

from pathlib import Path

import pytest

from lov_anim.rig_compiler import compile_asset_to_rig
from lov_anim.schemas import AssetSpec, CameraKeyframe, PartGeometry, ShotSpec, WorldSpec
from lov_anim.store import StudioStore


def _sample_character(asset_id: str, world_id: str) -> AssetSpec:
    return AssetSpec(
        asset_id=asset_id,
        asset_type="character",
        world_id=world_id,
        description="Test multi-genre character",
        parts=[
            PartGeometry(
                part_id="torso",
                parent_part_id=None,
                z_order=5,
                pivot=(0, 0),
                svg_path="M -40 -50 C -50 10 -40 60 0 65 C 40 60 50 10 40 -50 Z",
                fill="#28625E",
                bounds=(-50, -55, 100, 125),
            ),
            PartGeometry(
                part_id="head",
                parent_part_id="torso",
                z_order=8,
                pivot=(0, -90),
                svg_path="M -38 -38 C -38 -70 38 -70 38 -38 C 38 12 -38 12 -38 -38 Z",
                fill="#FFD58B",
                bounds=(-42, -72, 84, 86),
            ),
            PartGeometry(
                part_id="cape",
                parent_part_id="torso",
                z_order=2,
                pivot=(0, -40),
                svg_path="M -36 0 C -60 65 -55 120 0 135 C 55 120 60 65 36 0 Z",
                fill="#C9628B",
                deformable=True,
                secondary_sway=0.65,
                bounds=(-60, 0, 120, 135),
            ),
        ],
    )


def test_autonomous_rig_compiler_builds_hierarchy_meshes_and_visemes() -> None:
    asset = _sample_character("hero_01", "world_scifi")
    rig = compile_asset_to_rig(asset)
    assert rig.root_bone == "root"
    bone_by_id = {b.bone_id: b for b in rig.bones}
    assert bone_by_id["head"].parent_id == "torso"
    assert bone_by_id["head"].y == -90.0
    assert bone_by_id["cape"].secondary_sway == 0.65
    assert len(rig.mesh_bindings) == 1
    assert rig.mesh_bindings[0].part_id == "cape"
    assert len(rig.mesh_bindings[0].vertices) == 10
    assert set(rig.viseme_mouths.keys()) == {"A", "B", "C", "D", "E", "F", "G", "H", "X"}


def test_shot_spec_rejects_out_of_bounds_camera_keyframe() -> None:
    with pytest.raises(ValueError, match="exceeds shot duration"):
        ShotSpec(
            episode_id="ep1",
            shot_id="s01",
            world_id="w1",
            environment_id="env1",
            duration_s=5.0,
            camera_track=[CameraKeyframe(t=0.0), CameraKeyframe(t=7.5)],
        )


def test_store_roundtrip_worlds_rigs_and_checkpoints(tmp_path: Path) -> None:
    store = StudioStore(tmp_path / "studio.db")
    world = WorldSpec(world_id="w_test", title="Test World", genre="sci-fi", art_direction="clean")
    asset = _sample_character("bot_1", "w_test")
    rig = compile_asset_to_rig(asset)
    shot = ShotSpec(episode_id="ep1", shot_id="s01", world_id="w_test", environment_id="e1", duration_s=5.0)

    store.save_world(world)
    store.save_asset(asset)
    store.save_rig(rig)
    store.save_shot(shot)
    store.record_shot_result("ep1", "s01", "done", mp4_path="/tmp/s01.mp4", render_fps=24.5, wall_s=6.1)

    assert store.get_world("w_test").genre == "sci-fi"
    assert store.get_rig(rig.rig_id).asset_id == "bot_1"
    shots = store.list_episode_shots("ep1")
    assert len(shots) == 1 and shots[0]["status"] == "done" and shots[0]["render_fps"] == 24.5
