"""Measured feasibility diagnostics; no aesthetic quality score."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "benchmarks/2026-11-28_P051_v001"
PREFIX = "2026-11-28_LOV_P051_v001"
a = json.loads((OUT / f"{PREFIX}_ADMISSION_METRICS.json").read_text())
b = json.loads((OUT / f"{PREFIX}_GRASP_AUDIT.json").read_text())
c = json.loads((OUT / f"{PREFIX}_REACTION_METRICS.json").read_text())
rows = list(csv.DictReader((OUT / f"{PREFIX}_IDENTITY_FRAME_AUDIT.csv").open()))
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
ax = axes[0, 0]
ax.bar(
    [
        "Global CLIP\nfalse accept",
        "Component+temporal\nfalse accept",
        "Positive hard\nfalse reject",
        "Positive uncertain\ndeferral",
    ],
    [
        a["global_CLIP_baseline_false_accepts"],
        a["screen_false_accepts"],
        a["screen_hard_false_rejects"],
        a["screen_uncertain_deferrals"],
    ],
    color=["#b54a4a", "#55a58b", "#5d86c3", "#b08b49"],
)
ax.set_title("Small development set:2 bad /5 provisional content-clear clips")
ax.set_ylabel("Clip count")
ax.set_ylim(0, 5)
ax = axes[0, 1]
for key in ["partner_react", "partner_idle", "pip_offer"]:
    r = [x for x in rows if x["clip"] == key]
    ax.plot([int(x["frame"]) / 16 for x in r], [float(x["unexplained_area_ratio"]) for x in r], label=key)
ax.axhline(0.08, color="black", ls="--", label="unexplained component threshold")
ax.set_xlabel("Native source seconds")
ax.set_ylabel("Unexplained/selected foreground area")
ax.legend()
ax.set_title("Reference association retains raw-content rejection")
ax = axes[1, 0]
for clip in b["explicit_0_to1000_results"]:
    r = [x for x in clip["audit"] if x["cross_view_hand_disagreement_world_px"] is not None]
    ax.scatter(
        [x["frame"] / 16 for x in r],
        [x["cross_view_hand_disagreement_world_px"] for x in r],
        label=clip["clip"],
        s=65,
    )
ax.axhline(5, color="black", ls="--", label="5 world px requirement")
ax.set_xlabel("Native source seconds")
ax.set_ylabel("LK vs held-out-view hand disagreement (world px)")
ax.legend()
ax.set_title("Repeatability error, not independently validated anatomical accuracy")
ax = axes[1, 1]
ax.bar(["Eye1", "Eye2"], c["head_eye_cross_view_error_world_px"], color=["#7296c7", "#b75c5c"])
ax.axhline(5, color="black", ls="--")
ax.set_ylabel("Reflected-view disagreement (world px)")
ax.set_title("C gaze ground truth absent; body reuse does not prove facial control")
for ax in axes.flat:
    ax.grid(axis="y", alpha=0.2)
fig.suptitle("P051 isolated feasibility — UNAPPROVED; object execution blocked, full26s scene not rebuilt")
fig.tight_layout()
fig.savefig(OUT / f"{PREFIX}_DIAGNOSTICS.png", dpi=155)
