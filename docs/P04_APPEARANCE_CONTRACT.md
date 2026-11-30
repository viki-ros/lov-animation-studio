# P0.4 experimental appearance and scene-integration contract

Status: isolated CPU prototype, UNAPPROVED. Not integrated into production. See the P0.4 report and development index for evidence and the next human gate.

Reusable implementation: `scripts/experiments/appearance_core.py`. This module contains no character names, story names, semantic body coordinates, RGB color targets, or per-clip corrections. The dedicated runner maps the existing character registry and existing canonical rig-part filenames into material-reference contracts. Material definitions are reference data, not action-frame paintovers.

## Inputs

- Approved canonical character RGBA and existing part exemplars, with hashes.
- Per-material canonical Lab prototype, edit permission, and confidence.
- Existing registered RGBA motion clips; fixed source-frame timeline, scale and world matrices.
- Existing scene key-light/ambient metadata. No inferred 3D normals or new models.
- Human structural drift flags, which block production eligibility independently of color metrics.

## Processing

1. Robust canonical material statistics from opaque reference pixels.
2. Soft Lab color likelihoods per material, with reduced luminance weight and out-of-gamut attenuation. These are material hypotheses, not a learned semantic parser.
3. Flow-aligned previous material probabilities, gated by image agreement. RGB frames are never flow-warped or averaged.
4. Bounded additive Lab offsets per material, estimated from confident opaque pixels; protected ink/accessories have zero normalization offset. Offline temporal smoothing acts on correction parameters.
5. Gaussian smooth only the correction field; retain source paint detail and local shading as far as quantization/gamut conversion allow.
6. Restrained 2D directional/ambient painted light response, then premultiplied-alpha edge softening and alpha-projected contact shadows.
7. Composite with the exact prior camera and trajectories; write diagnostic metrics and compare actual encoded outputs.

## Limits and gating

- Color classes can confuse brown fur/shadows, cloth, palms and props. A low out-of-gamut fraction is not semantic accuracy.
- Palette matching cannot correct facial proportions, anatomy, prop scale, foot sliding or gaze. Human-confirmed structural drift remains unresolved and production eligibility stays false.
- Lower material luminance variance can also suppress intentional painted variation. Highpass correlation is a texture-retention cue, not a proof of artistic quality.
- The light response is an approximation on painted 2D art, not physically recovered relighting. Test normal-speed video and painted shading visually.
- Keep the controlled same-staging experiment separate from later composition/restaging tests.
- Do not strengthen correction or regenerate assets just to raise a score. Review evidence and stop for human/ChatGPT approval before the next phase.
