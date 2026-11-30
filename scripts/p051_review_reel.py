"""Unabridged isolated tests, normal then uniform half speed, with measured review render cost."""

import json
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.experiments.p051.monitor import StageMonitor
from scripts.render_p03_stress import write_movie
from scripts.run_p051_isolated import OUT, PREFIX


def main():
    started = time.perf_counter()
    clips = []
    for suffix, label in [
        (
            "A_ASSOCIATION_3s_UNAPPROVED",
            "A: raw corruption versus identity association; corrupted clip remains REJECTED",
        ),
        ("B_CARRY_OBSERVATIONS_4s_UNAPPROVED", "B: independent contact fails; execution BLOCKED"),
        (
            "C_HYBRID_COMPARISON_3s_UNAPPROVED",
            "C: existing body versus bounded local face control; gaze NOT validated",
        ),
        ("C_REACTION_3s_1080p16_UNAPPROVED", "C: isolated forest reaction trial only; not the26s benchmark"),
    ]:
        cap = cv2.VideoCapture(str(OUT / f"{PREFIX}_{suffix}.mp4"))
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        clips.append((label, frames))
    with StageMonitor(OUT / "review_reel_resources.json") as monitor:
        monitor.stage = "encode_unabridged_isolated_normal_then_slow"

        def sequence():
            for repeat in [1, 2]:
                for label, frames in clips:
                    for i, rgb in enumerate(frames):
                        im = Image.fromarray(rgb)
                        draw = ImageDraw.Draw(im)
                        draw.rectangle((0, 0, 1920, 35), fill="#151b22")
                        draw.text(
                            (12, 10),
                            f"{'1.0x' if repeat == 1 else '0.5x'} / {label} / native f{i}",
                            fill="white",
                        )
                        for _ in range(repeat):
                            yield np.array(im)

        write_movie(OUT / f"{PREFIX}_ISOLATED_REVIEW_NORMAL_THEN_SLOW.mp4", sequence())
    (OUT / "review_reel_timing.json").write_text(
        json.dumps(
            {
                "wall_s": time.perf_counter() - started,
                "native_frames": sum(len(c[1]) for c in clips),
                "encoded_frames": sum(len(c[1]) for c in clips) * 3,
                "fps": 16,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
