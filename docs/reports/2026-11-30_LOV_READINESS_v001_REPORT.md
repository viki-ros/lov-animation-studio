# LOV production-readiness stage 1 — v001

Human request (2026-11-30): make LOV production-ready before YTA integration. This authorizes renewed engineering; it does not approve failed P052 visuals or authorize new models, 3D, lip-sync or publishing.

## Objective and hypothesis
The previous control-first prototypes were built on incomplete, unreviewed reference layers. Hypothesis: explicit capability evidence and artifact-bound review records can prevent accidental promotion of incomplete assets and define the smallest useful artwork repair. This code-only task does NOT test whether completed artwork will produce convincing animation.

## Findings
Recount of the archived 72-frame P052 diagnostics: A has 30 frames with at least one flipped mesh and 2 unreachable frames; B has 18 flipped-mesh frames; C has 23. These are archived diagnostic counts, not independent new pixel measurements. Both current packages lack a reviewed complete layered contract. They remain ineligible under the proposed contract.

Local inspection of the existing defect sheet confirmed a large gap at the shoulder, stretched paint on the reach arm, a closed paw placed over the pot rim, eye-region edges, appendage attachment gaps and pinned feet without demonstrated weight transfer. No new animation was rendered and no before/after visual improvement is claimed.

## Implementation
New `src/lov_anim/asset_readiness.py` validates an explicit arbitrary joint graph, missing capability evidence, artifact existence/hash, unreviewed inferred art and review records bound to the exact hash. Requirements vary by requested locomotion/grasp/gaze/turn capabilities; joints can describe wings/tentacles rather than a human skeleton.
New CLI `scripts/audit_asset_readiness.py` returns exit 2 for incomplete/unreviewed assets. New `scripts/build_readiness_review.py` audits prior metadata, recounts archived diagnostics and copies canonical references/annotation sheets into a new versioned review pack. It never overwrites prior assets. `docs/PAINTED_REFERENCE_PACK.md` defines the artwork, pose tests and review criteria for the next repair. Five tests cover arbitrary topology, cycles, stale hash reviews, missing/changed artifacts, inference and false automated approval.

Important limitation: this is an opt-in contract audit, NOT yet wired into existing renderers and NOT a full semantic compiler. It cannot verify that a supplied PNG is a hand, that a human identity is authentic, or that a hash-bound approval is honest. Capability declarations and reviews remain trusted input. Software eligibility is never artistic certification.

## Validation and reproduction
`PYTHONPATH=.:src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 <main-venv>/pytest -q`: 50 passed. New files Ruff formatted and checked. Global source style debt was previously recorded; unrelated files are preserved. `PYTHONPATH=.:src <main-venv>/python scripts/build_readiness_review.py` reproduced the audit in 0.0164s (single run). Source versions and input SHA256 are in readiness_audit.json; evidence archive includes exact new code and tests.

Rendering/GPU time and peak VRAM: not applicable, no GPU job. Peak process RAM: not measured for this small CPU audit. No downloads, diffusion, TTS or video rendering. Prior canonical/source/diagnostic files were read/copied only; archived hashes identify inputs. Previous appearance baseline and rejected experiments preserved. No commit or YTA change.

## Before/after and unresolved work
Before: incomplete provisional parts and geometry proxies could be used without an explicit preparation contract. After: an opt-in audit produces explicit missing-artwork/review reasons and hash-bound evidence. Existing renderer behavior and image quality are unchanged. All visual blockers remain open.

Next required work is reference-level layered art completion and review (hidden shoulder surfaces, valid grasp states, painted eyelids, grounded stance), followed by topology/weight repair and isolated matched tests. Do not repeat a single-image cutting/Telea experiment or hide defects with motion reduction. No full-scene rebuild, production integration or P06 in this task.

## Approval
UNAPPROVED. The owner authorized production-readiness development, not these asset metadata proposals or visible animation quality. Human review is required on the reference pack and future repaired artwork. Stage 1 is an engineering prerequisite; LOV is not production-ready.
