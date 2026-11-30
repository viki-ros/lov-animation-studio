"""One offline image-to-image feasibility probe; never certifies generated artwork."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from lov_anim.director import unload_gemma
from scripts.experiments.resource_monitor import ResourceMonitor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    jobs = [
        {
            "init_image": str(args.source.resolve()),
            "out_path": str((args.output / "candidate.png").resolve()),
            "prompt": "Hand-painted 2D character design reference. Preserve this exact character identity, hair, face, shirt and trousers. Show the character's left hand clearly open with palm visible. Plain neutral backdrop, complete figure, no text.",
            "width": 512,
            "height": 512,
            "strength": 0.35,
            "steps": 9,
            "i2i_steps": 12,
            "seed": 42,
        }
    ]
    (args.output / "job.json").write_text(json.dumps(jobs, indent=2))
    started = time.perf_counter()
    with ResourceMonitor(args.output / "resources.json") as monitor:
        unload_gemma()
        free = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
            ).splitlines()[0]
        )
        if free < 10000:
            raise RuntimeError(f"GPU busy: {free} MiB free; probe skipped")
        monitor.stage = "single_img2img"
        from scripts.painted_factory_worker import _run_zimage

        _run_zimage(jobs)
    (args.output / "timing.json").write_text(
        json.dumps(
            {
                "wall_s": time.perf_counter() - started,
                "model_downloads_allowed": False,
                "candidate_status": "unreviewed full-frame generation; not an approved isolated hand",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
