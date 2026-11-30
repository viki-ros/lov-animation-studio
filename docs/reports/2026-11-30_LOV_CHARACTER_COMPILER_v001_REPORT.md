# LOV Character Asset Compiler — experimental stage v001

**PARTIAL IMPLEMENTATION / UNAPPROVED.** User goal: give local Gemma tools to design high-quality painted animation assets. This experiment implements a bounded region-proposal and feedback workflow; it does **not** yet produce animation-ready character assets or complete the approved plan. Viki and Pip are review-only; P0.4 remains the earlier accepted experimental appearance baseline. Stop for human/ChatGPT review before production integration or P0.6.

## Objective and hypothesis

Test whether Gemma vision can propose arbitrary-character anatomy, receive deterministic coverage feedback and revise regions, and whether the installed image-to-image model can supply missing open-hand art. Measure both independently on Viki and Pip; avoid treating model claims or numerical geometry as artistic acceptance.

## What was implemented

- `src/lov_anim/character_compiler.py`: bounded region/joint proposal validation; safe IDs and paths; arbitrary parent graphs; transparent-image region coverage and out-of-silhouette joint feedback; visible-region crops, review overlay, source hashes, joint graph and readiness manifest. Existing `asset_readiness.assess_asset` blocks missing evidence and human approval.
- `scripts/experiments/run_character_compiler.py`: local Gemma vision, up to two proposals with diagnostic feedback, saved raw outputs and bounded conversion from explicitly requested integer 0–1000 image coordinates, reproducible compiled pack and local model unload. This is a fixed sequence, **not** a general agent tool-calling framework. A failed first run illustrates that Gemma returned 0–1000 rather than the requested 0–1 convention. The explicit revised contract accepts integer coordinates only.
- `scripts/experiments/probe_character_img2img.py`: one offline local Z-Image img2img sample after `unload_gemma()`, a free-VRAM check and resource sampling. No model downloads or other GPU jobs were interrupted.
- `tests/test_character_compiler.py`: nonhuman topology, invalid/cyclic joints and path traversal, blank alpha, no-overwrite and absent approval.

One selection bug was found: the first version tied by warning count and retained Viki attempt1 despite lower coverage. The selection now breaks ties by uncovered pixels; the second proposal was recompiled as `viki_v3`. Original v2 outputs are preserved. Pip's first proposal was selected because its second proposal added an out-of-silhouette hip warning, despite better coverage. Selection is a proxy, not proof of semantic correctness.

These changes do not fabricate unseen anatomy. The candidate parts are polygon-based overlapping crops and have no occlusion completion, animation meshes, weights, eyes, hands or pose evidence. They must not be imported into production as approved assets. Human review is bound to existing readiness logic; no auto-approval is claimed.

## Inputs and reproducibility

Viki is the previously extracted 265×645 RGBA reference in `benchmarks/2026-11-30_VIKI_RUNTIME_v001/reference/source.png`; Pip is the existing canonical `char_a_canonical.png` 1024×1024. Inputs are copied into the review packs. `viki_v2_director_log` and `pip_director_log` contain the model outputs and attempt feedback. Local Gemma 4 26B was used through the existing Ollama vision endpoint; user-facing LLM planning was not involved in the painter probe. No new models were downloaded.

To run, from LOV root with main CPU venv and `PYTHONPATH=.:src`: `python scripts/experiments/run_character_compiler.py --source INPUT.png --output NEW_OUTPUT --asset-id NAME`. GPU probe uses `.studio_ai_venv/bin/python scripts/experiments/probe_character_img2img.py --source INPUT.png --output NEW_OUTPUT`; both refuse existing output directories. The source/metadata hashes and exact code copies are in the evidence archive. Generated proposals are stochastic and replay requires the saved proposal, not rerunning the model.

## Results and local visual audit

- Viki: 77,549 foreground pixels. Attempt1 missed 29,450 (38.0%); attempt2 missed 15,997 (20.6%). V3 uses attempt2. Overlay inspection shows a rough estimate: limb regions do not trace exact silhouettes; gaps and overlaps remain. Coverage alone does not validate correct part ownership or anatomy.
- Pip: 326,033 foreground pixels. Selected attempt1 missed 75,240 (23.1%); attempt2 missed 59,522 (18.3%) and placed hip_l outside alpha. The chosen first proposal includes wing regions, but visually leaves out portions of wing and feet; it has not established valid topology.
- One image-to-image test, 512×512, strength0.35, seed42: returned a male figure whose face, build, clothing and proportions differ from Viki, the hand remains closed and unwanted text is present. The existing worker **stretches the 265×645 input to a square**, a confounding factor and a concrete design defect. It is full-frame generation, not masked inpainting; this test does not prove that a properly aspect-preserved masked method is impossible. The candidate is a failed identity/hand reference and was not admitted into any pack.
- No pose tests or animation videos were generated: required rig meshes, valid separated layers, hidden surfaces and facial/hand poses are absent. Rendering the rough polygons would repeat the known tearing failure and would not be a valid benchmark. No inferred output is silently approved.

## Measurements and tests

- Viki revised vision loop 44.608s; Pip vision loop 37.459s. Gemma server RAM and VRAM peaks were not sampled during these runs; total task time not measured.
- Image-to-image probe wall26.024s; sampled whole-device VRAM peak **15045.0 MiB** and sampled Python process-tree peak **24728.9 MiB**, sampled every0.5s. Whole-device readings can include unrelated processes and may miss an instantaneous peak.
- No animation render performed; frame time and render VRAM are not applicable. Source-preparation/human annotation time not measured.
- Ruff format/check on the four new files passed. Final LOV tests: `............................................................             [100%]
60 passed in 1.47s`. Automated geometry and tests are diagnostics, never human artistic approval.

## Limitations and next work

Missing from the requested plan: general tool dispatcher / richer revise-and-render agent, reliable semantic segmentation, generated alternate hands/eyelids, hidden surfaces, topology-aware mesh and deformation compilation, rig adapters, independent visual contact/pose tests and validated new assets. The code exposes initial findings rather than pretending those are complete.

Next isolate aspect-preserving masked reference edits using only verified existing capabilities; provide masks with locked outside pixels and independently compare identity and seam consistency. If installed tools lack this capability, report the gap and research alternative models with licenses/VRAM for explicit download approval. Improve semantic part discovery against small human-reviewed ground-truth for both Viki and Pip; test false acceptance/rejection and avoid merely optimizing coverage. Only after reviewed layered art is available should OpenBone/Rev2D receive matched reach/blink/weight-shift tests. Never repeat seed searches or declare full studio quality from a passing validation.

## Human approval and Drive

Artistic quality **UNAPPROVED**; human and ChatGPT review required. No production integration or YouTube publication. Deliverable folder: https://drive.google.com/drive/folders/1h5jpCVeOKeItKLGTNjUThmJRE9EIMx5U
