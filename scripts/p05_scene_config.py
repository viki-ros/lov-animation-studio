"""Benchmark directing choices, not reusable engine rules."""

from scripts.experiments.performance_core import PerformanceSpec


def scene():
    intents = []
    t = 0
    for key, count, action, gaze, emotion, dest, event in [
        ("bridge", 29, "notice", "partner", "curious", None, None),
        ("approach", 65, "locomote", "pot", "attentive", (740, 925), "arrived_at_pot"),
        ("pickup", 57, "pickup", "pot", "careful", None, "pot_grasped"),
        ("carry_to", 65, "carry", "partner", "pleased", (1060, 925), "arrived_at_partner"),
        ("place", 57, "release", "pot_destination", "careful", None, "pot_placed"),
        ("emotion", 57, "react", "partner", "warm_joy", None, "acknowledged"),
        ("idle", 37, "idle", "partner", "content", None, None),
        ("shared_idle", 49, "idle", "partner", "content", None, None),
    ]:
        intents.append(
            {
                "id": f"main_{key}",
                "actor": "main",
                "action": action,
                "start_frame": t,
                "frames": count,
                "skill": key,
                "destination": dest,
                "orientation_deg": 0,
                "gaze_target": gaze,
                "object_id": "pot" if action in ["pickup", "carry", "release"] else None,
                "emotion": emotion,
                "emit_event": event,
            }
        )
        t += count
    for key, start, count, event in [
        ("partner_idle", 0, 273, None),
        ("partner_react", 273, 49, "pot_placed"),
        ("partner_idle", 322, 94, None),
    ]:
        intents.append(
            {
                "id": f"partner_{key}_{start}",
                "actor": "partner",
                "action": "react" if "react" in key else "idle",
                "start_frame": start,
                "frames": count,
                "skill": key,
                "orientation_deg": 180,
                "gaze_target": "main",
                "emotion": "welcoming" if "react" in key else "attentive",
                "after_event": event,
            }
        )
    return PerformanceSpec(
        fps=16,
        frames=416,
        actors={
            "main": {
                "reference_id": "char_b",
                "initial_root": [350, 925],
                "unit": 374.4 / 285 * 1.05,
                "mirror": False,
            },
            "partner": {
                "reference_id": "char_a",
                "initial_root": [1370, 925],
                "unit": 374.4 / 255 * 0.86,
                "mirror": True,
                "mirror_permission": "Explicit whole-performance screen-direction variant; symmetry not proven; visual review required",
            },
        },
        objects={
            "pot": {
                "reference": "benchmarks/2026-11-28_P03_v001/detached_object.png",
                "owner": "world",
                "geometry": "immutable_2d_rgba",
                "world_scale": 374.4 / 285 * 1.05,
            }
        },
        targets={"pot_destination": [1167.64, 925]},
        intents=intents,
    )


if __name__ == "__main__":
    import json

    from scripts.experiments.p05_paths import OUT

    (OUT / "performance_spec.json").write_text(json.dumps(scene().model_dump(), indent=2))
