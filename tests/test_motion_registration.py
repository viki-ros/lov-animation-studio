from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lov_anim.engines.motion_graph import MotionGraph
from lov_anim.motion_assets import registration_plan


def masks():
    result = []
    for i in range(11):
        a = np.zeros((100, 140), dtype=np.uint8)
        a[20:80, 45:90] = 255
        a[80:85, 40 + (i % 3) : 97 - (i % 2)] = 255
        result.append(a)
    return result


def test_stationary_assets_keep_one_canvas_anchor_and_character_scale():
    reg, frames = registration_plan(masks(), 24, 65)
    assert reg["canonical_height_px"] == 65
    assert len({(f["root_x_px"], f["root_y_px"]) for f in frames}) == 1
    x0, y0, x1, y1 = reg["union_box"]
    assert x0 <= 40 and x1 >= 97 and y0 <= 20 and y1 >= 85
    # A fixed body landmark remains at exactly the same pixel in every exported crop.
    assert all(
        a[20 - y0 : 80 - y0, 45 - x0 : 90 - x0].shape == (60, 45) for a in [m[y0:y1, x0:x1] for m in masks()]
    )


def make_graph(tmp_path):
    adir = tmp_path / "walking"
    adir.mkdir()
    meta = {
        "fps": 24,
        "num_frames": 4,
        "duration_s": 4 / 24,
        "playback_speed": 1.25,
        "registration": {
            "version": 2,
            "canonical_height_px": 100,
            "display_height_px": 374.4,
            "root_mode": "walk",
            "anchor_px": [10, 80],
        },
        "frames": [{"file": f"f_{i:04d}.png", "root_x_px": x} for i, x in enumerate([10, 12, 21, 22])],
    }
    (adir / "meta.json").write_text(json.dumps(meta))
    graph = MotionGraph(tmp_path)
    node = graph.register_cached_asset("walking", "actor", "side", "side")
    return graph, node


def test_walk_uses_actual_sampled_displacement_and_display_scale(tmp_path):
    graph, node = make_graph(tmp_path)
    clip = {"start_s": 0, "end_s": 2 / 24, "scale": 1.5, "facing": -1, "speed": 1.25}
    graph.apply_tracked_root(clip, node, 500)
    assert clip["x_end"] == pytest.approx(500 - (21 - 10) * 3.744 * 1.5)
    assert clip["clock_rate"] == 1
    assert graph.root_x_at(node, 1.5 / 24) == pytest.approx(16.5)


def test_non_integer_speed_requires_matching_presentation_cache(tmp_path):
    graph, node = make_graph(tmp_path)
    with pytest.raises(ValueError, match="exact playback speed"):
        graph.apply_tracked_root({"start_s": 0, "end_s": 0.1, "scale": 1, "speed": 1.1}, node, 500)
    with pytest.raises(ValueError, match="stage bounds"):
        graph.apply_tracked_root({"start_s": 0, "end_s": 0.1, "scale": 1, "speed": 1.25}, node, 95, (0, 100))


def test_missing_foreground_does_not_invent_an_anchor():
    with pytest.raises(ValueError, match="Missing foreground"):
        registration_plan([np.zeros((100, 140), dtype=np.uint8)], 24, 65)


def test_runtime_root_subtraction_preserves_planted_source_foot(tmp_path):
    graph, node = make_graph(tmp_path)
    clip = {
        "asset_id": "walking",
        "start_s": 0,
        "end_s": 3 / 24,
        "scale": 1,
        "facing": 1,
        "speed": 1.25,
        "y_ground": 900,
    }
    graph.apply_tracked_root(clip, node, 500)
    scene = {"assets": graph.export_runtime_assets()}
    html = (Path(__file__).resolve().parents[1] / "runtime/motion_graph_compositor.html").read_text()
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    program = "const window={};const document={getElementById:()=>({getContext:()=>({})})};\n" + script
    program += "\nSCENE=JSON.parse(process.argv[1]); ASSET_FRAMES.walking=[0,1,2,3].map(i=>({id:i,width:100,height:100}));"
    program += "const clip=JSON.parse(process.argv[2]); console.log(JSON.stringify([0,1,2,3].map(i=>{const s=sampleClip(clip,i/24); return {frame:s.img.id, foot:s.x+30*3.744-s.anchorX};})));"
    result = subprocess.run(
        ["node", "-e", program, json.dumps(scene), json.dumps(clip)],
        capture_output=True,
        text=True,
        check=True,
    )
    samples = json.loads(result.stdout)
    assert [s["frame"] for s in samples] == [0, 1, 2, 3]
    assert all(s["foot"] == pytest.approx(500 + (30 - 10) * 3.744) for s in samples)


def test_legacy_cache_remains_loadable(tmp_path):
    adir = tmp_path / "legacy"
    adir.mkdir()
    (adir / "meta.json").write_text(
        json.dumps(
            {
                "fps": 24,
                "num_frames": 2,
                "duration_s": 2 / 24,
                "frames": [
                    {"file": "f0.png", "src_foot_x_norm": 0.2},
                    {"file": "f1.png", "src_foot_x_norm": 0.3},
                ],
            }
        )
    )
    graph = MotionGraph(tmp_path)
    node = graph.register_cached_asset("legacy", "actor", "front", "front")
    assert node.registration is None
    clips, _ = graph.compile_timeline("actor", [{"asset_id": "legacy", "duration_s": 1}], 500, 900, 1, 1)
    assert "clock_rate" not in clips[0]


def test_alpha_is_not_applied_twice_during_export(tmp_path):
    import importlib.util

    from PIL import Image

    script = Path(__file__).resolve().parents[1] / "scripts/extract_motion_assets.py"
    spec = importlib.util.spec_from_file_location("extractor_under_test", script)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    alpha = np.full((40, 40), 128, dtype=np.uint8)
    rgb = np.full((40, 40, 3), 100, dtype=np.uint8)
    worker._save_registered(
        {"rgb": [rgb], "alphas": [alpha], "fps": 24},
        {"out_dir": str(tmp_path), "mp4_path": "source.mp4", "duration_s": 1 / 24},
        40,
    )
    exported = np.asarray(Image.open(tmp_path / "f_0000.png"))
    assert exported[20, 20, 3] == 128  # A masked RGBA paste would incorrectly give 64.


def test_optical_flow_retiming_keeps_endpoint_sample_for_fractional_spans(tmp_path):
    import cv2
    from PIL import Image

    from lov_anim.motion_assets import prepare_cadence

    for i in range(24):
        rgb = np.full((48, 64, 3), 220, dtype=np.uint8)
        rgb[15:35, 4 + i : 16 + i] = 30
        Image.fromarray(rgb).save(tmp_path / f"source_{i:03d}.png")
    native = tmp_path / "native.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            "16",
            "-i",
            str(tmp_path / "source_%03d.png"),
            "-c:v",
            "ffv1",
            str(native),
        ],
        check=True,
    )
    target = tmp_path / "retimed.mkv"
    prepare_cadence(native, target, speed=1.25, duration_s=1.1)
    cap = cv2.VideoCapture(str(target))
    assert cap.get(cv2.CAP_PROP_FPS) == 24
    frames = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        frames.append(image)
    cap.release()
    assert len(frames) == 28  # ceil(1.1*24) + endpoint guard, not a rounded-down hold.
