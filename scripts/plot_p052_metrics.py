"""Measured P052 control/visual defects without a fabricated quality score."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "benchmarks/2026-11-28_P052_v001"
P = "2026-11-28_LOV_P052_v001"
m = json.loads((OUT / f"{P}_CONTROL_METRICS.json").read_text())
p = json.loads((OUT / f"{P}_INDEPENDENT_PIXEL_AUDIT.json").read_text())
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes[0, 0].bar(
    list("ABC"),
    [len(m[k]["frames_with_flipped_mesh"]) for k in "ABC"],
    color=["#a84e4e", "#5d91ad", "#bb9256"],
)
axes[0, 0].set_title(
    "Frames with inverted UV mesh triangles /72\nIncludes transparent mesh padding; not an anatomy count"
)
axes[0, 0].set_ylabel("Native frames")
axes[0, 1].bar(list("ABC"), [p["tests"][k]["rest_gradient_magnitude_ratio_vs_reference"] for k in "ABC"])
axes[0, 1].set_title(
    "First-frame painted gradient preservation proxy\nNot full-clip identity or texture quality"
)
axes[0, 1].set_ylim(0, 1.1)
for k in "ABC":
    rows = json.loads((OUT / f"{k}_FRAME_AUDIT.json").read_text())
    axes[1, 0].plot(
        [x["time_s"] for x in rows],
        [sum(v["flipped_triangles"] for v in x["mesh"].values()) for x in rows],
        label=k,
    )
axes[1, 0].set_title("All UV mesh inverted triangle occurrences")
axes[1, 0].set_xlabel("Seconds")
axes[1, 0].legend()
obs = m["A"]["encoded_final_placement_observations"]
axes[1, 1].plot(
    [o["frame"] / 16 for o in obs],
    [o["error_world_px"] for o in obs],
    "o-",
    label="Independent template match (occlusion outliers)",
)
axes[1, 1].axhline(5, ls="--", color="black", label="5px")
axes[1, 1].set_ylabel("Screen/world px")
axes[1, 1].set_xlabel("Seconds")
axes[1, 1].set_title("Placement observation is unreliable while hand occludes pot")
axes[1, 1].legend(fontsize=8)
for ax in axes.flat:
    ax.grid(axis="y", alpha=0.2)
fig.suptitle("P052 UNAPPROVED — exact socket offset does not establish convincing contact")
fig.tight_layout()
fig.savefig(OUT / f"{P}_DIAGNOSTICS.png", dpi=150)
