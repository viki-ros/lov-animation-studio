# LOV — Gemma-directed original character v001

Status **UNAPPROVED concept art**, 2026-11-30. User requested creating a character from description rather than recreating an existing reference. For the trial, the operator supplied the brief: original young adult explorer, dark tousled hair, practical simple shirt/trousers, friendly face and painted family-adventure style. Gemma chose the name **Elara Thorne**, personality, visual description and image prompt; Z-Image-Turbo produced a single1024×1024 image and cached BiRefNet extracted its alpha. This is a new character, not a reproduction of Viki.

## Implementation and reproducibility

`scripts/experiments/run_description_character.py` stores brief, Gemma prompt/output, painter job, candidate and transparent extraction. Gemma runs locally; Z-Image-Turbo and BiRefNet run serially in fresh local GPU subprocesses. `unload_gemma()` is invoked immediately before each GPU phase, a 10,000MiB minimum free-VRAM check is made, and offline mode prevents model downloads. One sample was created (seed128;9steps); no seed searching. Raw description and rigging notes are saved in `character_description.json` and exact painter prompt/settings in `paint_job.json`. Use a fresh output directory and invoke `PYTHONPATH=.:src <studio_ai_venv>/python scripts/experiments/run_description_character.py --output NEW_OUTPUT --brief 'DESCRIPTION'`. Re-running Gemma is stochastic; replay the saved `paint_job.json` to retain the exact image prompt/seed. Source and hashes are in the evidence archive.

## Result and local visual observations

The candidate shows a single full-body painted young woman in a green tunic and ochre trousers, with both hands visible and feet apart. The pose and silhouette are clear in the static image; it is a simple, relatively flat illustrated style. Model claims about personality and cloth physics are design intentions, not implemented rigging. This does not demonstrate a ready-to-animate layered asset or guarantee anatomical correctness. A transparency extraction is supplied for inspection, not for production use. No human approval has been given.

The experimental Gemma region compiler was run on the cutout: 15922 of 169672 foreground pixels (9.4%) fell outside proposed polygons. Its threshold produced no coverage warning because omission was below10%; this is only a crude coverage proxy. Overlay inspection still shows broad overlapping polygons and visible parts excluded at extremities. An intact separate hand, clean joint overlaps, hidden surfaces, eyelid/hand variants, deformation mesh, weights and contact validation are absent. The readiness tool reports the asset not technically ready and not human approved. No animation was rendered; no claims of movement quality.

## Measurement and validation

Generation pipeline wall68.846s, comprising the local Gemma design, painter and segmentation; sampled peak whole-device VRAM **15601MiB**, sampled process-tree RSS **25055.3MiB** at0.5s intervals. These are sampled maxima, whole-device VRAM includes any other device users, and external Ollama server memory is not included in process-tree RSS. The later compiler loop took35.957s; its peak RAM/VRAM was not sampled. Total task wall time, rendering time and artistic rating: not measured / not applicable. No YouTube upload or new model download.

LOV pytest:60 passed; Ruff format/check passed for the new orchestration script. The generated image is a new creative sample, so no matched before-after result exists; the attachment of Viki is a different character and is not presented as a baseline. No commit, engine production integration, or changes to YTA.

## Next step and review gate

Human review of the character design is required. If accepted as a concept reference, next develop reviewed independent layers and alternate joint/hand/eyelid artwork, then run a controlled movement benchmark before asserting animation readiness. Stop for human/ChatGPT review. Review folder: https://drive.google.com/drive/folders/1lH8pd-xRiFVFunXx4CDW9EWHhHS4geRt
