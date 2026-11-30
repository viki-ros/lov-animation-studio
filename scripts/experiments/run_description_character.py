"""Create one review-only painted character from a director-authored description."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from lov_anim.director import call_gemma_json, unload_gemma
from scripts.experiments.resource_monitor import ResourceMonitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--brief", required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    start = time.perf_counter()
    with ResourceMonitor(args.output / "resource_samples.json") as monitor:
        monitor.stage = "gemma_design"
        prompt = (
            "Design an original character for a hand-painted 2D animated story. "
            "Return JSON with name, personality, visual_description, image_prompt, rigging_notes. "
            "The image_prompt must describe one appealing, fully clothed, full-body character; "
            "unobscured limbs, open hands, feet apart, slight three-quarter view, no props, "
            "plain light background, no text or multiple views. Keep costume simple enough to animate. "
            f"Creative brief: {args.brief}"
        )
        (args.output / "director_prompt.txt").write_text(prompt)
        try:
            spec = call_gemma_json(
                "You are a 2D animation character designer. Return only JSON.",
                prompt,
                temperature=0.35,
                num_predict=1000,
            )
        finally:
            unload_gemma()
        if not all(
            isinstance(spec.get(key), str) and spec[key].strip()
            for key in ("name", "visual_description", "image_prompt")
        ):
            raise ValueError("Gemma did not provide a complete character description")
        (args.output / "character_description.json").write_text(json.dumps(spec, indent=2))
        text = (
            spec["image_prompt"]
            + ", hand-painted 2D gouache animation character, complete body, plain light cream background, no lettering, no watermark"
        )
        jobs = [
            {
                "out_path": str(args.output / "character_raw.png"),
                "cutout_path": str(args.output / "character_rgba.png"),
                "prompt": text,
                "width": 1024,
                "height": 1024,
                "steps": 9,
                "seed": 128,
            }
        ]
        (args.output / "paint_job.json").write_text(json.dumps(jobs, indent=2))
        for phase in ("paint", "cutout"):
            monitor.stage = phase
            unload_gemma()
            free = int(
                subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
                ).splitlines()[0]
            )
            if free < 10000:
                raise RuntimeError(f"GPU busy before {phase}: {free} MiB free")
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    phase,
                    str(args.output / "paint_job.json"),
                ],
                check=True,
            )
    (args.output / "timing.json").write_text(
        json.dumps(
            {
                "wall_s": time.perf_counter() - start,
                "status": "unapproved concept art; not an animation rig",
                "model_downloads": 0,
            },
            indent=2,
        )
    )


def worker():
    # A fresh process releases each GPU model before the next starts.
    from scripts.painted_factory_worker import _run_birefnet, _run_zimage

    jobs = json.loads(Path(sys.argv[3]).read_text())
    if sys.argv[2] == "paint":
        _run_zimage(jobs)
    elif sys.argv[2] == "cutout":
        _run_birefnet(jobs)
    else:
        raise ValueError("Unknown worker")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker()
    else:
        main()
