# P0.5.1 isolated constrained-performance contract

Human rejected P0.5 interaction quality. P0.4 remains the accepted experimental appearance baseline. This is experimental code, not production integration, a library migration or P0.6.

## Motion admission

1. Read every native frame of the unmodified source, including edges. Do not pre-crop away unauthorized content.
2. Extract components from existing cached alpha and compare each with canonical visual identity: installed CLIP reference embeddings, SIFT support and previous-frame mask continuity. Selection must not use largest component area as identity.
3. Independently account for unexplained components. A correctly associated character does not repair or admit a contaminated raw clip. Clones of the intended character remain unauthorized extra instances.
4. Track frame coverage and semantic-review coverage explicitly. Reject detected corruption; quarantine uncertainty or incomplete coverage. Current CLIP/SIFT evidence is not a general anatomy validator. VLM page review has resolution/semantic limitations. No production-library admission occurs in this experiment.
5. Label development data from actual full-source review, not filenames or aggregate scores. Report hard false rejections separately from uncertain deferrals and library non-admission. Initial mistaken positive label for `partner_idle` is preserved and corrected by visible duplicate-character evidence. Fixed thresholds were not retuned to improve scores.

## Independent grasp/contact

A semantic hand seed proposes a texture track; it does not prove a grasp. Declare coordinate extent explicitly and reject violations; never silently clamp/rescale guessed units. Independent held-out-view observations must validate hand/prop contact and placement. A null observation is not zero error. A small LK forward/backward residual is texture consistency, not semantic hand correctness.

`GraspController` requires independent contact and positional agreement before grasp/carry/release. It preserves geometry and uses observed release placement rather than snapping it to a commanded destination. Ordered back-hand/prop/front-hand alpha layering and projected contact shadows have explicit mask/contact inputs; reliable masks and contact are not established by this experiment. Production execution remains blocked when observations fail.

## Isolated hybrid reaction

Reuse existing single-character generated body motion. A generic bounded local RGB resampling can express gaze/blink/nod intentions around semantic facial anchors. Do not redraw frames, replace body motion with a cutout puppet, develop lip sync, or assume one success proves general control. Skip uncertain tracks and report them. New facial features must be independently validated before admission. Here eye localization is not precise enough to validate gaze, and additional control is visually subtle.

## Reproduction

Main CPU venv: `/home/viki/Projects/youtube content/.venv/bin/`. GPU venv: `/home/viki/.gemini/antigravity/scratch/yt_autopilot/.studio_ai_venv/bin/python`. No installations/downloads. Existing complete CLIP weights are used offline; DINO cache is config-only and not used. Gemma4:26b is the local semantic observer. GPU model stages are sequential; call unload_gemma before CLIP and before any future diffusion/TTS/BiRefNet. No diffusion or new segmentation was run here.

```bash
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_p051_isolated.py
PYTHONPATH=.:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "/home/viki/.gemini/antigravity/scratch/yt_autopilot/.studio_ai_venv/bin/python" scripts/p051_clip_worker.py
PYTHONPATH=.:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "/home/viki/.gemini/antigravity/scratch/yt_autopilot/.studio_ai_venv/bin/python" scripts/p051_fullcanvas_worker.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/p051_semantic_observer.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/p051_observer_alternatives.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/p051_admission_benchmark.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/p051_grasp_benchmark.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/p051_reaction_benchmark.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/p051_review_reel.py
PYTHONNOUSERSITE=1 /usr/bin/python3 scripts/plot_p051_metrics.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/pytest" -q
```

Native16fps, speed1.0, no interpolation; review slow motion holds every frame uniformly twice. Encoders refuse existing videos. Use a new benchmark version/directory for rerenders; cached semantic observations are resumable. `--metrics-only` recalculates admission diagnostics without replacing video evidence. P051 local model resources are measured separately from daemon RSS. Relevant old baselines/source hashes are verified unchanged.

## Current feasibility gate

Full26s reconstruction is **not feasible under the demonstrated reliability criteria**. Failed human/gift and duplicate-Pip clips are rejected, but four of five content-clear development clips are deferred for reference uncertainty. Hand observations disagree by16–51worldpx, independent contact is verified at0/10 audit observations, and placement/finger occlusion remain unvalidated. The isolated reaction is a diagnostic trial with unmeasured gaze accuracy. No library admission or production-quality claim.

STOP after verified report/artifact upload for human and ChatGPT review. Proposed reference-annotation or dedicated semantic-model evaluation paths require approval; no model download, full-scene retry, production integration, lip sync or P0.6 begins automatically.
