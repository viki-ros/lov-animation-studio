# P0.5 experimental performance contract

Status: experimental, human UNAPPROVED; no production imports or P0.6 authorization.

`PerformanceSpec` is an explicit frame-domain director contract. Each actor has a continuous nonoverlapping schedule, action capability, optional destination, orientation intent, gaze target, emotion, interaction object and causal event. Unknown targets/objects, premature reactions, unsupported native cadence and insufficient non-looping skills are rejected. Story names, positions and the Barnaby/Pip benchmark belong in `scripts/p05_scene_config.py`, not reusable modules.

`SkillCapability` advertises observed native length, cadence and source-derived root displacement. `choose_skill` refuses a destination outside tolerance. The diagnostic renderer still visualizes an infeasible request with its actual source motion and records the failure; it does not snap, stretch the trajectory, retime, or quietly claim execution succeeded. The minimum-jerk utility is a planning reference, not proof of natural acceleration or a reason to translate planted feet.

Root registration uses a smoothed torso-band alpha centroid and one clip ground level. This is a silhouette proxy, not an anatomical landmark or verified foot lock. Native source displacement supplies locomotion; stationary actions stabilize the root proxy. Foot/optical corner measurements remain independent of the constrained root.

Object identity is an immutable existing 2D RGBA reference with a strictly ordered ownership ledger. A reference-chroma component tracker observes the source prop; missing observations retain the previous estimate and are flagged. Automatic Telea de-embedding is an approximation, not solved finger occlusion. Zero distance to the same tracking observation used to place a prop is circular and cannot validate hand attachment. True hand contact and object orientation remain unmeasured.

P0.4 canonical material prototypes and normalization/light/shadow/edge math are read unchanged. New motion material parameters are fitted separately. No RGB motion interpolation, cross-dissolve, dynamic per-frame crop, per-action scale adjustment, new model download, lip sync or production-engine change.

A whole-performance mirrored partner is an explicitly declared experiment variant. Commanded facing/forward half-plane agreement does not measure actual facial orientation or pupil gaze. No structural-identity validator has been established; raw/composed/canonical visual sheets expose the unresolved geometry.

Reproduction (main venv, repository root):

```bash
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/build_p05_assets.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/render_p05_performance.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/audit_p05_performance.py
PYTHONNOUSERSITE=1 /usr/bin/python3 scripts/plot_p05_metrics.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/pytest" -q
```

Generation resumes cached native assets; candidate and audit encoders refuse existing output files. Use a new version/archive to rerun renders, preserving existing outputs. GPU driver unloads Gemma, runs isolated Comfy8198 with existing read-only shared model paths and offline flags, frees diffusion before BiRefNet, and records costs/resources. It does not modify YTA. Final report, local archive, verified Drive links and development index are required before completion. STOP after P0.5 for human/ChatGPT review.

## P05 v001 local diagnostic outcome

The performance fails multi-character interaction: `partner_react` native24 adds a human/gift; largest-component extraction selects the human rather than Pip at final frame297. Numeric endpoint/length/cadence feasibility did not catch interior semantic corruption. The immutable pot also follows a red strap before the carry/place boundary. These are preserved failures, not accepted capabilities. Use the full unabridged normal/slow reel and corrected aspect-preserving `_v002` sheets. Initial distorted sheets and boundary-only reel remain historical local evidence. STOP for human/ChatGPT review before any P05 revision or P06; no production admission.
