# LOV development reporting protocol — engineering report v001

Date: 2026-11-28. Scope: documentation, archive organization and Drive verification. No new render, diffusion, model download or pipeline behavior change.

## Objective and hypothesis

Make engineering evidence and review gates persistent across Codex sessions/context resets, and provide ChatGPT (independent technical reviewer and creative advisor) enough context to review decisions without local session access. Hypothesis: mandatory startup-linked instructions, a dedicated versioned archive, verified Drive locations and a chronological index prevent missing deliverables and accidental artistic-approval claims.

## Implementation and affected files

- `AGENTS.md`: permanent section6 covering required report contents, measurements, local copies, versioning, Drive uploads/readback, chronological index and human gates. Added top-of-file reminder for every session/context reset.
- `CODEX_START_HERE.md`: links the mandatory protocol, development index and persistent Drive locations at startup.
- `docs/DRIVE_LOCATIONS.json`: dedicated LOV Studio Development root and dated task folders, with persistent index ID once uploaded.
- `docs/DEVELOPMENT_INDEX.md`: oldest-first evidence index with all verified deliverable links. Existing historical benchmark registry remains intact and linked.
- `docs/reports/`: actual repository-local engineering reports, including the augmented P0.2 report and this report.
- `benchmarks/2026-11-28_P02_v001/`: actual local copies of2 videos,3 audit sheets, metrics JSON, run log and a manifest with sizes/hashes/verified Drive IDs.
- `benchmarks/2026-11-28_reporting_protocol_v001/`: snapshot of the enforced AGENTS instructions and task manifest.
- `docs/SESSION_STATE.json`: records archive/index/Drive state and unchanged P0.2 human review gate.

## Before and after

Before: no mandatory per-task report/Drive checklist in AGENTS; P0.2 visuals and metrics were partly in scratch directories and only the2 videos/report were uploaded. No dedicated LOV development root or synchronized chronological development index existed.

After: section6 makes reports and verified evidence part of completion for every future task; dated folders and versioned filenames preserve provenance. P0.2 originals retain their Drive file IDs/links while being organized together. Three audit sheets, metrics and run log are now uploaded beside the report/videos. Local copies are retained inside the repo. Historical V1/P0 source media, models, reusable engine modules and frozen fallbacks are unchanged.

## Performance and resources

Rendering time, GPU peak VRAM and generation performance: **not applicable** to this documentation/organization task. No GPU/model jobs or rerenders were performed. P0.2 rendering wall time, total wall time and peak BiRefNet VRAM were **not measured** in that earlier run; its report now explicitly records those gaps rather than inferring numbers from idle memory or filesystem times. Future benchmark runs must capture timers and sampled peak VRAM with the method/interval stated.

## Verification

- All8 P0.2 deliverables read back from Drive: correct dated parent, MIME/name and nonzero byte size; every returned size matches its actual repository-local copy.
- P0.2 MP4 content is unchanged; existing file IDs and direct links preserved during move/rename.
- Pytest:16 passed (all11 prior tests plus5 P0.2 checks).
- Ruff check: passed for the P0.2 script/test (no Python changes in this task).
- Documentation contract and local manifest path/hash/size checks pass; `git diff --check` passes.
- This report, AGENTS snapshot and chronological Drive index are themselves verified by metadata readback before final completion.

## Known limitations and unresolved defects

AGENTS is an instruction contract, not a technical guarantee that a future agent cannot ignore it. No CI enforcement service or scheduled automation was added. Upload metadata confirms existence, parent and size, not access by every possible reviewer; sharing permissions were not changed. P0.2 toe drift did not uniformly improve; native16 cadence, perceived weight/contact, weak shadows on lifted feet and artistic quality remain pending human review. Legacy historical evidence remains linked in the historical registry rather than being silently reclassified or regenerated.

## Recommended next steps and approval

Human reviews the P0.2 candidate, normal/half-speed comparison, seam/feet/endpoint sheets and complete report. Record approval/rejection and its scope before any production integration, permanent Engine2 floor repair or another development phase. Reporting/organization was explicitly authorized by the user. **P0.2 artistic approval remains UNAPPROVED.** Automated tests are diagnostic and never artistic approval.
