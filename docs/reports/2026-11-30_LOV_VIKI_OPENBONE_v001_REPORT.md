# LOV — Viki / OpenBone articulated reach test v001

**UNAPPROVED — owner and ChatGPT visual review required.** Scope: isolated character performance feasibility only. Prior Rev2D and LOV baselines remain preserved. P0.4 remains accepted only as the separate experimental appearance baseline. No production integration or P0.6.

## Objective and hypothesis

Test whether the pinned OpenBone skeletal animation runtime can execute a directed two-joint reach and small body weight shift with Viki’s supplied artwork, with feet constrained in place. Hypothesis: its runtime IK and weighted mesh support more controllable body action than the prior Rev2D avatar’s subtle head-only movement. This evaluates one prototype rig built for the supplied character, not OpenBone in all possible rigs.

## Architecture and provenance

- Input: previously extracted 265×645 RGBA front view from the owner’s Viki reference, copied byte-for-byte from `2026-11-30_VIKI_RUNTIME_v001/reference/source.png`. Original painting and Rev2D output preserved. Image source SHA-256: `e83126d29dd2aba9c3e5d38e0eb715cf4b8b89b3abbfd07f1e851987f7bbb018`.
- Runtime: OpenBone `5e3424da6e721c21644acf56d7261d778d57b41b`, MIT. Local pinned clone at `/home/viki/Documents/Codex/2026-11-26/h/work/vendor/open-bone`. Ordinary JavaScript dependencies installed via `pnpm install --frozen-lockfile --ignore-scripts`; no new models, diffusion, or GPU model loading. Source snapshot in evidence zip. No LOV production code or YTA integration modified.
- `asset_config.json` holds agent-authored per-character joint positions, part polygons, controlled reach target and timing; these annotations are unreviewed. `src/benchmark.ts` builds a weighted grid mesh, two-bone reach and both leg IK chains, and samples the OpenBone CanvasRenderer at 24fps. `src/assemble_review.py` encodes and audits rendered pixel motion. These are experimental orchestration, not reusable engine modules.
- The operator authored the motion track; **no LLM planned this particular animation**. It tests OpenBone execution, not autonomous intent planning. Head and face stay in the source pose. The hand is part of the deformed image, not a semantic grasp socket. No object was included.
- First render used an undersized canvas and clipped the reach. Its frames and run log are retained as `frames_initial_clipped`; the delivered version adds90px side padding. This only corrects framing and preserves deformations.

## Outputs and comparison

- `VIKI_OPENBONE_REACH_1080p_UNAPPROVED.mp4`: six seconds, 144 frames, 24fps, 1920×1080, silent.
- `VIKI_SOURCE_vs_OPENBONE_NORMAL_SLOW.mp4`: source reference beside OpenBone; six seconds at normal speed and twelve seconds at half speed, encoded 48fps with uniform holds. This is a static-source comparison, not matching the Rev2D action. Rev2D's earlier test did not contain a reach and cannot establish a fair action-by-action winner.
- `VIKI_OPENBONE_REACH_AUDIT.png`: six selected frames, enlarged region of arm and torso.
- `VIKI_OPENBONE_ENGINEERING_EVIDENCE.zip`: full frames (including failed clipped pass), rig, configuration, source art, measurements, tests, logs and source snapshot.

## Results and measurements

- OpenBone’s hand IK endpoint to its own target: maximum **1.2e-13 source pixels**. This is a solver calculation, not an independent observation of the rendered hand, and does not establish visual reaching or object contact.
- Independent sampled boot-region Lucas–Kanade image tracking: maximum **3.34 source pixels** across accepted features; maximum boot-region alpha MAD **9.12/255**. The crop contains adjacent trousers and alpha interpolation; the maximum is a region-motion proxy, not a calibrated planted-foot contact measurement. Individual frame observations retained.
- Triangle orientation compared with the start frame: **105/144 frames** contain at least one inverted active mesh triangle; maximum **70** in a frame. Counts cover the generated grid, including transparent mesh areas; visible tearing independently confirmed in frame audits. This evaluates the authored weights and topology, not a universal OpenBone defect.
- Runtime headless rendering: **7.603s** for144 PNG frames. Whole process wall time `/usr/bin/time` **8.22s**, maximum RSS **242944 KiB**. Review composition and encodes **9.473s**, process wall **9.58s**, maximum RSS **1462048 KiB**. `/usr/bin/time` reports process maximum RSS; these are separate runs and do not measure a combined task peak.
- GPU VRAM: **not measured during the run**. This experiment used OpenBone CPU Canvas and FFmpeg; no GPU model was loaded. Do not infer a peak from idle readings. Annotation, dependency install, tests and uploads were not timed; overall task wall time not measured.
- No LLM generation cost. No new model download. Exact 24fps time sampling; no optical flow or16→24 cadence conversion.

## Local visual inspection

Source and frames0,48,60,96 and132 were inspected in the contact sheet; peak frame additionally inspected at full image size. During the reach the sleeve and skin become severe triangular spikes, the hand loses its recognizable shape and the arm reads as torn fabric. The result is **visually failed**, even though the IK tip mathematically reaches the target. Joint-attachment and skin-weight transitions cannot cope with the pose; the single flattened painting has no genuine hidden shoulder/arm artwork. It would be incorrect to infer that another choice of backend alone cures that missing art.

The indicated body shift is slight, feet do not demonstrate convincing weight transfer, and pixel tracking does not prove no-slip contact. Face, gaze, emotion, grasp, object ownership, placement and multi-character interaction were not tested. No continuous human review or approval has taken place. The target is a rig target, not an independently perceived object.

## Test results

- OpenBone focused IK/rig tests: **45 passed**, 2 files; `pnpm exec vitest run packages/runtime/test/constraints.test.ts packages/runtime/test/rig.test.ts`. Full OpenBone suite not run.
- Existing LOV suite: **57 passed** in1.07s; `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.:src <venv>/pytest -q`.
- New review Python: Ruff format and check passed. OpenBone document structural validation: 0 reported issues; that is not visual validation. No commit or upload to YouTube.

## Feasibility verdict and next human decision

The runtime executes articulated constraints, but **this particular single-view, unreviewed weighted rig fails the visual reach and grounding test**. We have not tested OpenBone with an artist-completed layered rig, so the result is not proof that OpenBone itself cannot produce good animation. The previous Rev2D test shows limited facial animation only. They are different actions, assets/rigging methods and parameters: no fair visual winner can yet be declared.

The next fair comparison needs a shared, reviewed reference pack with complete painted shoulder overlaps, separated arm/forearm, open hand, elbow variants, and grounded leg artwork. Drive both tools with the same bounded poses and camera, include a visible target, examine contact independently, and stop if triangles fold or art tears. Evaluate the asset preparation effort as well as the renderer; no seed search or per-frame repair. Human and ChatGPT should review this failed benchmark and decide whether to commission the completed pack before further work. Artistic approval **UNAPPROVED**.

## Reproduction

From the pinned OpenBone checkout run `pnpm install --frozen-lockfile --ignore-scripts`, then `/usr/bin/time -v pnpm exec tsx <archive>/src/benchmark.ts <archive>` using a new empty version directory populated with source.png and asset_config.json. The TypeScript imports currently use the absolute local pinned checkout; adjust that path for a new location. Then run `<lov cpu venv>/python <archive>/src/assemble_review.py <archive>`. Existing outputs use no-overwrite FFmpeg; do not run against the original output directory. Source files, frame metrics, validation, test logs, timings and hashes are in the archive. Benchmarks are experimental, not production components.

Review folder: https://drive.google.com/drive/folders/1WBjtmsoo53CD5dJnP3GhJjyifbuCwgCZ
