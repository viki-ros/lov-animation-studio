# LOV — Viki / agent-operated 2D runtime feasibility test v001

Date: 2026-11-30. **UNAPPROVED — stop for human owner and ChatGPT review.** No production integration, P0.6, lip-sync, 3D or new model downloads. P0.4 remains the accepted experimental appearance baseline for earlier LOV assets; this new character has no animation approval.

## Objective and hypothesis

Test whether an existing agent-accessible 2D runtime can animate the owner's supplied Viki painting through bounded instructions from local Gemma. Hypothesis: Rev2D can preserve source texture and execute gaze/head/blink/breath controls without diffusion, while exposing how much preparation and performance control is still missing. This is a six-second stationary avatar/control test, not the P0.5 interaction benchmark or proof of studio readiness.

The owner authorized the runtime experiment with the attached character sheet. Earlier P052 failures remain preserved. New hypothesis differs from the failed custom rig: use a separate, pinned runtime with a built-in avatar compiler, incremental physics, parameter validation, fold diagnostics and independent rendered-pixel measurements. No existing fallback or asset was replaced.

## Scope and architecture actually exercised

Original sheet → annotated front-view crop → existing offline BiRefNet → agent-authored facial/body landmarks → Rev2D avatar compiler → local Gemma parameter plan → strict range/time/control validation → deterministic Rev2D PNG frames → FFmpeg review delivery.

The local model is `gemma4:26b`. It generated nine parameter tracks in one call sequence, covering six seconds: eyes, head rotation, body sway and breath. Raw prompt and model response are retained. No cloud animation model or generative video was used. Hair uses the runtime's secondary-motion physics. Gemma was unloaded before BiRefNet and again after direction. A free-VRAM check refuses extraction below8000MiB; no unrelated processes were terminated.

**Important distinction:** the local LLM did not autonomously segment or rig this character. Codex supplied experimental crop and landmark annotations, and the runtime compiled them. Those annotations have NOT been reviewed by a human. No new painted hands, eyelids, body views or hidden anatomy were produced.

Rev2D revision: `f144581cdf1f12d781379c4df90d262b8c2dfa3d` (MIT). https://github.com/RevStudio/Rev2D
OpenBone revision `5e3424da6e721c21644acf56d7261d778d57b41b` was cloned and inspected as source only. It was NOT installed, rendered or benchmarked. No cross-runtime winner is established.

Only ordinary software dependencies were installed for Rev2D (`npm ci --ignore-scripts`); no pretrained weights were downloaded. The runtime/vendor clones remain isolated in the chat's work/vendor directory. A source snapshot excluding third-party example media is included in the evidence archive. Third-party source is not merged into LOV core.

## Implementation and affected files

New isolated scripts:
- `scripts/experiments/prepare_runtime_reference.py`: retained original/crop, cached BiRefNet extraction, offline flags, unload/check and resource sampling.
- `scripts/experiments/direct_runtime_parameters.py`: local director call, saved raw plan, permitted controls/ranges, strictly ordered finite keys, exact duration and reusable Rev2D post-op.
- `scripts/experiments/render_runtime_review.py`: build/validate/render/analyze, exact24fps sample times, static-reference comparison, pixel observations and resource measurements.
- `tests/test_runtime_direction.py`: rejects invented controls, out-of-range/nonfinite/bool values and bad/truncated timelines.

Asset-specific numbers live in `rev2d/avatar.json` and `direction.json`, not production engine modules. No LOV/YTA core module was modified by this experiment. Existing unrelated working-tree changes were left intact. Documentation/index/session-state changes record this experiment and its review gate. No commit was created.

## Input and fidelity

Original1280x714 sheet hash: `a144b8aaf96f10681627bcde0f232190f3509604c1d4e25e62976a0d480e6072`. A byte-identical copy is archived. Crop xyxy: `[140,60,405,705]`, yielding265x645. Face detail remains low resolution; a1080p export does not create1080p character detail. Labels, palette and other poses are excluded through foreground extraction. Model:21parts,7warps,12parameters, one hair physics group. The compiled character is still primarily a continuous image mesh, not an articulated full-body performance rig.

Before placing landmarks, the runtime's visual coordinate test passed:12/12 answered, mean0.17px, max1px. This assesses annotation coordinate reading only, not anatomical correctness. Landmark overlay and default pose are retained.

## Deliverables and before/after

- `VIKI_REV2D_6s_1080p_UNAPPROVED.mp4`:1920x1080,24fps,144frames,6.000s, silent diagnostic.
- `VIKI_SOURCE_vs_REV2D_NORMAL_THEN_SLOW.mp4`: left static extracted reference, right animated candidate;6s at1.0x then12s at0.5x;1920x1080,48fps,864frames,18.000s. Intentional uniform holds in review do not imply48 unique animation frames/second.
- `VIKI_FACE_CONTACT_SHEET.png`: sampled performance at0–5s; not sufficient by itself to inspect the short blink.
- `VIKI_BLINK_TIMING_AUDIT.png`: consecutive native frames108–113 around4.5–4.708s.
- `VIKI_BLINK_EXTREMES.png`: open/closed-eye and constrained pseudo-turn sweep.
- Engineering evidence archive: source/configuration, model/layers, resource samples, per-frame pixels, validation, upstream/LOV tests, exact encoding metadata and original artwork.

The before image is the original extracted reference, NOT an earlier animated performance. No Wan comparison was generated for this new character. No arm gesture, walk, grasp or prop test was rendered. The initial broad intention to explore a small arm gesture was narrowed because the avatar compiler does not supply an articulated arm capability; moving the whole arm cutout would not establish that capability.

## Measurements (diagnostic, not artistic acceptance)

- Extraction wall time2.509s; Torch CUDA peak allocated1606.64MiB. Sampled whole-device peak3564MiB; sampled worker-tree RSS1704.81MiB.
- Local director wall time32.619s. Sampled whole-device peak15505MiB includes the Ollama server. Python-tree RSS38.62MiB EXCLUDES the separate Ollama process; director/server RAM was not measured.
- Build0.524s; model validation0.243s;144sprite frames9.809s; runtime analysis0.606s; composition/two encodes8.550s; slow comparison encode1.669s. Total rendering/audit22.092s.
- Render-stage sampled process-tree peak1501.36MiB RSS. Whole-device peak2166MiB is existing device/background residency; CPU renderer loads no GPU animation model. Sampling interval0.5s; these are sampled maxima, not guaranteed instantaneous peaks.
- Approximate summed measured extraction+direction+render stages57.22s. Excludes annotation, investigation, software install, tests, packaging and uploads. Full task/asset preparation labor time was not instrumented; do not use57s as end-to-end preparation cost.
- Boot-region image LK displacement from first frame: maximum0source pixels; boot RGB/alpha MAD0. These independent pixel observations support stationary boots only. They say nothing about walking, weight transfer, floor interaction or no-slip locomotion.
- Gaze target angular accuracy, emotion readability, anatomical consistency score and identity acceptance: NOT independently measured. Source reuse is100% for painted input content, but not a verified100% pixel identity: eyes/hidden regions are reconstructed by the compiler.
- Exact24fps sample times0..143/24; no source16→24 conversion and no optical-flow interpolation. Secondary physics uses the runtime's internal fixed stepping.

## Local visual inspection and failures

Inspected the rest pose, eye/turn sweep, sampled face performance and consecutive blink frames. These observations are from local still/frame audits, not a claim of human continuous-playback review.

1. Overall hair, face, shirt and trousers remain recognizable; no extra character or prop was introduced in inspected frames. Full-clip semantic identity admission is NOT established by this limited observation.
2. Acting is too subdued to count as expressive character performance. Gemma chose headX only−3..4 of the allowed−18..18 and tilt0..4; body0..1. The runtime's headX is a pseudo-turn control, not physical yaw degrees. The eyes and head start changing together; the requested eye-leading anticipation is weak. Plan validation verifies safe values, not acting intent.
3. Closed-eye reconstruction is visibly rough/dotted, with mismatched-looking lid shapes and asymmetric intermediate closure. The source has no painted closed-eye drawing. More runtime mathematics does not replace missing eyelid art.
4. Gaze shift is subtle and does not establish a convincing spatial target. The face is slightly soft even at rest because of limited source resolution and reconstructed eye layers.
5. Feet remaining perfectly still is expected for this restricted test. The arms remain in the source pose. This resembles a lightly animated illustration; it does not solve the previously rejected sliding/sticker acting problem.
6. Runtime analyze reports the base image RECTANGLE outside the canvas in171/361 diagnostic samples, up to3.1px. All actual rendered sprite-border alpha pixels are0, so the overflow is transparent mesh extent in the delivered samples, not observed character clipping. Retain the warning and use explicit render bounds for future wider motions.
7. No object control, hidden surfaces, alternate body views, articulated limbs or environmental integration were tested. No inference of readiness for them is justified.

## Tests and limitations in upstream tooling

LOV:57tests passed in1.26s. New three scripts and test file: Ruff format/check passed. No commit/push.
Rev2D upstream:2644passed,3failed,68skipped;136test files passed,2failed,6skipped (25.86s). Failures retained verbatim:
- PATH-discovered CLI agent launch expectation in `test/agent-bridge.test.ts`.
- Avatar file serving MIME expectation returnedJSON rather than image/png.
- Windows-style traversal rejection error wording differs from expected message.
These failures were not repaired or dismissed as solved. Their relevance to the headless render is unproven; the delivered path uses CLI rendering without starting the editor/agent bridge. Browser suites were skipped. Valid avatar/model:0errors,0warnings; this does NOT imply artistic acceptance or that server interfaces are production-ready.

## Feasibility verdict and recommended next steps

**Limited technical feasibility demonstrated:** existing local Gemma can author a restricted parameter performance, and Rev2D can compile/render this painting rapidly without diffusion.
**Artistic and full-body feasibility NOT demonstrated:** this candidate is not a production-ready character animator and is not a replacement for the accepted appearance baseline.

Before choosing a runtime, review this result and then compare an articulated2D backend on the SAME completed layered reference pack. Required assets include reviewed eyelids, joint overlap surfaces, expressive hand poses and explicit pose/view coverage. Introduce a bounded performance vocabulary with rendered-pixel visibility/intent checks; safe JSON alone accepts nearly motionless or contradictory acting. Keep independent hand/contact observations and the earlier P05 regressions mandatory for any future interaction test. No further experiment, P06 or integration is implied by this recommendation.

## Human approval and review location

Artistic quality: **UNAPPROVED**. Human owner/ChatGPT review required. Stop here.
Drive review folder: https://drive.google.com/drive/folders/1JCryaZ9MPShq-wMAlijH9e5eqbUyqHHe
Uploads are reported complete only after connected-account metadata readback matches name, MIME, parent and exact bytes. No public sharing permissions are changed; public/anonymous access is not asserted.

## Reproduction

Use the source snapshot/pinned Rev2D checkout with Node22+ and `npm ci --ignore-scripts`. CPU Python is `/home/viki/Projects/youtube content/.venv/bin/python`; GPU Python is the existing `.studio_ai_venv/bin/python`. Run with `PYTHONPATH=.:src` from LOV. Preserve originals; select a NEW version directory when repeating.

1. `prepare_runtime_reference.py --input ORIGINAL --crop 140 60 405 705 --output NEW/reference` (calls unload_gemma; offline cached BiRefNet).
2. `node REV2D/bin/rev2d.js avatar new NEW/reference/source.png NEW/rev2d --name viki`; copy reviewed experimental avatar/direction JSON from this archive.
3. `direct_runtime_parameters.py NEW/rev2d --reuse-plan` with saved director_plan.json for exact replay. Omitting reuse asks local Gemma again and is NOT guaranteed to reproduce its plan.
4. `render_runtime_review.py --runtime REV2D --project NEW/rev2d --output NEW/render`.
5. Run Ruff and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.:src <cpu-venv>/pytest -q`.

The original sheet, preprocessing, model, plan and render hashes are in `source_manifest.json`. Exact replay fixes the saved plan rather than relying on a language-model seed.
