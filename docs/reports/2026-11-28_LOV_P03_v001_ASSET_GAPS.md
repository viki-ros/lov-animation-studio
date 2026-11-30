# P0.3 pre-generation asset gap report v001

Human review: P0.2 provisionally accepted by the user in the P0.3 request. This authorizes this isolated30s stress experiment, not production integration. No replacement assets had been generated when this report was written.

## Objective and hypothesis

Stress native16 painted motion through a continuous30s 1080p scene. Hypothesis: reuse of exact endpoints and P0.2 contact registration can scale beyond5s, but object-state and direction changes require actual body/hand motion rather than prop overlays or instant mirroring.

## Existing inventory

Reusable: walk57 native frames; exact side-to-front bridge29; turn57; pickup57 (small terracotta pot); jump/landing57; emotion57; Pip offer/hop57 each. Three P0.2 segmentation caches can be reused directly. Other existing motions need offline BiRefNet extraction at16fps, with object components retained. Existing two-character lantern footage is a full-scene render with different prop/staging, unsuitable as a transparent pot interaction continuation in this continuous shot.

## Essential missing continuations — report before generation

1. Carry the same terracotta pot in both paws while walking:49 native frames proposed, start conditioned from exact pickup ending.
2. Physically pivot/change direction while holding the pot:49 frames, conditioned from exact carry ending. No instant sprite mirroring.
3. Set the pot down and release it before reusing the empty-handed jump:33 frames, exact pivot ending to an automatically assembled existing neutral pose/object floor condition plate. This extra action preserves object continuity rather than making the held pot vanish when jumping.
4. Settle from the emotional interaction into an expressive idle:37 frames proposed, conditioned from exact emotion ending; use35 frames to finish the30s sequence.

Only these gaps will be generated with the already-cached local Wan2.2 I2V setup. A short first/last-frame condition is used only for the setdown handoff between existing exact images. No generative key-pose redraw, new models, manual frame editing, hardcoded anatomy correction or production-engine mutation. Generic automated mask/condition-plate processing is performed by the experiment pipeline.

## Proposed30s allocation

walk57 + bridge29 + turn57 + pickup57 + carry49 + pivot49 + setdown33 + jump57 + emotional interaction57 + idle35 =480 frames at16fps. Pip enters/reacts with existing wing/gesture assets; its flight must be explicitly treated as airborne, not certified ground contact. Asset reuse/main-actor output frames:314/480=65.42% planned (report actual counts after validation). No clip looping, speed retiming or RGB optical-flow interpolation is planned.

## Resource/performance and tests

Preflight is CPU metadata/image inspection only; rendering time and peak VRAM not applicable yet. New runs will record stage wall times and whole-device VRAM samples every0.5s. Shared cached model/venv resources are read-only; Comfy inputs, outputs, temp/user data are isolated under the LOV benchmark directory. BiRefNet is local_files_only/offline; Gemma is unloaded before each GPU model job.

## Limitations / next step / human status

New motions can fail object identity, anatomy or endpoint quality; generation is not proof of success. Inspect generated clips before assembly, report failures faithfully, and preserve every attempt. Native16 stepping and natural stopping/planting remain perceptual risks. Stop after final upload for human and ChatGPT review. P0.3 artistic quality is UNAPPROVED.
