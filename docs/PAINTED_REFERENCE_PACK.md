# Painted character reference pack — production-readiness stage 1

Status: PROPOSED / UNAPPROVED. Existing canonical character art remains preserved. This is an asset preparation brief, not an autonomous rig compiler or a new visual-quality claim.

## Smallest reviewable pack

Prepare one completed layered view for the controlled reach/reaction tests before any large turn or scene rebuild. Each character declares its own joint graph and contact roles; no humanoid topology is assumed.

| Requirement | Concrete delivered artwork/data | Review check |
|---|---|---|
| Canonical art | Existing untouched high-resolution RGBA reference with hash | Identity, costume, proportions and paint style match approved art |
| Layered art | Torso, head, each moving appendage, costume overlaps; painted overlap surfaces beyond each attachment | Opening a joint reveals painted anatomy rather than a hole or Telea smear |
| Ground contact | Asset-specific contact points and stance poses | Lowest visible planted contact matches the declared point; weight transfers visibly |
| Grasp | Open and closed grasp poses; socket for the intended appendage; independent front/rear occlusion masks | Paw/wing/tentacle visibly surrounds the prop without confusing costume features |
| Facial parts | Painted open/closed eyelids, iris/pupil regions, eyelid occlusion and permitted gaze range | Blink reconstructs a real painted eyelid; eyes stay in their sockets |
| View coverage | Explicit allowed views/turn range, hidden surfaces for those views | No perspective turn inferred from a single flat image |
| Pose validation | Small reach, blink/look and weight-transfer clips, original metadata and independent contact observations | No inverted active triangles, shoulder gaps, costume tearing or false contact |

Store inferred pixels separately until reviewed. Do not claim this pack is machine-generated ground truth. The current P052 annotations are proposals and are not automatically promoted. No fixed anatomical coordinates belong in reusable renderer logic.

## Immediate production-readiness sequence

1. Review and complete this asset pack against the existing canonical art. Keep changes at reference/layer level, never per output frame.
2. Validate rest-pose reconstruction and overlap coverage; repair mesh topology/weights against reviewed joints and bounded poses. Do not suppress folds merely by shrinking motion until it becomes a sticker.
3. Run isolated controlled reach and expressive reaction with the same background and camera as P052. Compare original/candidate at normal and slow speed; measure contact independently of controlling sockets.
4. Validate stance, acceleration, orientation and a second character. Reconstruct the longer scene only after isolated visual improvement receives human review.
5. Build repeatable production release gates, resource ownership, recovery and asset versioning; later validate delivery cadence and sound. Lip-sync remains a separately gated workstream. YTA integration stays deferred.

## Readiness command

`PYTHONPATH=src <main-venv>/python scripts/audit_asset_readiness.py path/to/asset_manifest.json --capability grasp --capability gaze --output audit.json`

Exit 2 means the contract is incomplete or unreviewed. This command is an opt-in engineering tool; existing experimental renderers do not yet invoke it. Its approval records are trusted human-authored inputs, not authenticated signatures. File hashes invalidate stale reviews; they do not detect anatomical or artistic quality. Synthetic tests use text fixtures only to test integrity logic and do not demonstrate production assets.
