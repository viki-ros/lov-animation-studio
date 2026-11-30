"""Ask the local director for bounded parameter animation in an isolated avatar project."""

import argparse
import json
import math
import time
from pathlib import Path


def validate_plan(plan, allowed, duration):
    tracks = plan.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise ValueError("Director must return nonempty tracks")
    seen = set()
    for track in tracks:
        name = track["parameter"]
        if name not in allowed or name in seen:
            raise ValueError(f"Unsupported or duplicate parameter: {name}")
        seen.add(name)
        last = -1.0
        keys = track["keys"]
        if not keys or keys[0]["t"] != 0 or keys[-1]["t"] != duration:
            raise ValueError("Tracks must cover the exact animation duration")
        for key in keys:
            t, value = key["t"], key["v"]
            if not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                for x in (t, value)
            ):
                raise ValueError("Non-finite or non-numeric key")
            if not last < t <= duration:
                raise ValueError("Keys must be strictly ordered and inside duration")
            if not allowed[name][0] <= value <= allowed[name][1]:
                raise ValueError(f"Value outside permitted range: {name}")
            if key.get("ease", "inOutSine") not in ("linear", "inOutSine", "inOutCubic"):
                raise ValueError("Unsupported ease")
            last = t
    return tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--reuse-plan", action="store_true")
    args = parser.parse_args()
    from lov_anim.director import DIRECTOR_MODEL, call_gemma_json, unload_gemma
    from scripts.experiments.resource_monitor import ResourceMonitor

    config = json.loads((args.project / "direction.json").read_text())
    plan_path = args.project / "director_plan.json"
    started = time.perf_counter()
    with ResourceMonitor(args.project / "director_resource_samples.json"):
        if args.reuse_plan:
            plan = json.loads(plan_path.read_text())
        else:
            prompt = (
                f"Create a {config['duration_s']} second silent painted-character performance. "
                f"Direction: {config['intent']}. Supported parameter ranges: {json.dumps(config['ranges'])}. "
                "Positive head X and gaze X mean screen right. Positive head Y and gaze Y mean up. "
                "EyeOpen=0 closed, 1 open. Breath=0 exhale, 1 inhale. "
                "Use anticipation: eyes lead head; short blink with quick closure/opening; subtle body settling. "
                "Do not move feet, add props, speak, invent controls or claim physical gaze angles. "
                "Each track starts at t=0 and ends at exact duration. All times strictly increase. "
                "Return {intent:string,tracks:[{parameter:string,keys:[{t:number,v:number,ease:'inOutSine'|'linear'}]}]}. "
                "Use 4-10 keys per track, up to 9 tracks. Return only JSON."
            )
            (args.project / "director_prompt.txt").write_text(prompt)
            try:
                plan = call_gemma_json(
                    "You direct a deterministic painted 2D rig through a restricted parameter API.",
                    prompt,
                    temperature=0.25,
                    num_predict=2600,
                )
                plan_path.write_text(json.dumps(plan, indent=2))
            finally:
                unload_gemma()
    tracks = validate_plan(plan, config["ranges"], config["duration_s"])
    animation = {
        "id": "directed_performance",
        "duration": config["duration_s"],
        "loop": False,
        "tracks": [
            {
                "target": "param:" + track["parameter"],
                "keys": [dict(key, ease=key.get("ease", "inOutSine")) for key in track["keys"]],
            }
            for track in tracks
        ],
    }
    avatar = args.project / "avatar.json"
    spec = json.loads(avatar.read_text())
    spec["post"] = [{"op": "add", "kind": "animation", "value": animation}]
    avatar.write_text(json.dumps(spec, indent=2))
    (args.project / "director_metrics.json").write_text(
        json.dumps(
            {
                "model": DIRECTOR_MODEL,
                "wall_s": time.perf_counter() - started,
                "reused": args.reuse_plan,
                "tracks": len(tracks),
            },
            indent=2,
        )
    )
    print(f"Validated {len(tracks)} locally directed parameter tracks")


if __name__ == "__main__":
    main()
