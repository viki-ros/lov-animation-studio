# P0.5.2 — control-first painted 2D architecture investigation

Status: experimental investigation, **UNAPPROVED**. P04 remains accepted experimental appearance baseline. No full26s reconstruction, production integration or P06. Exact results/report: `docs/reports/2026-11-28_LOV_P052_v001_REPORT.md` and `benchmarks/2026-11-28_P052_v001/`.

## Why previous deterministic rigs failed

The existence of `RigSpec` bones/IK/mesh fields did not guarantee that every renderer executed those controls. `rig_compiler.py` estimates bone length from a part bounding-box diagonal and creates a vertical four-segment strip, not geometry fitted to arbitrary limb anatomy. V3 `deformVertex` warps the single image using normalized vertical bands, left/right image halves, sine stride/lift and global squash. Root translation is independent of stance. Crossed/overlapping limbs cannot separate or expose absent artwork. V4 improves layer order and hierarchical pivots but rotates each complete arm/leg image about one pivot: no articulated elbow/knee target solve in `drawHierarchicalCharacter`. Torso/head motion and local broad facial warps do not generate perspective or unseen costume surfaces. `semantic_rig.py` uses box/ellipse masks, clamped fallback landmarks and Telea reconstruction; semantic accuracy and painted hidden anatomy were never independently established. V4 procedural mouth/brows also depart from source paint. Organic Bézier V2 has data-driven silhouettes but solid vector fills and thick strokes cannot retain canonical gouache texture. These are implementation/asset constraints, not a proof that professional layered2D animation is impossible.

## Approaches compared

| Approach | Control ownership | Visual potential and evidence | Cost / automation |
|---|---|---|---|
| A: authored layered painted rigs | explicit joint graph, constrained meshes, eyes, contact sockets, object ownership | Keeps canonical UV artwork. P052 provides exact socket offsets and low stationary-foot image motion, but naive extracted layers tear and fold; not yet convincing. Requires open-hand, eyelid and hidden-surface art. | CPU ~14–18s per4.5s in these probes; asset authoring/review dominates; autonomous assembly possible only after reliable inputs. |
| B: pose/silhouette/landmark-conditioned generation | pose/guide sequences influence model; final pixels still stochastic | Existing direct Wan has better organic motion but known drift/content failures. Installed S2V has real control-video conditioning; probe OOM confounded by another loaded model, so compliance untested. Animate/Fun/VACE nodes alone do not establish installed matching weights. | GPU/offload/model-dependent. No validated per-frame grip/gaze guarantee. Reference anatomy/domain mismatch especially risky for nonhuman characters. |
| C: constrained hybrid | deterministic topology, sockets, contacts, gaze and independent props are authoritative; learned detail may operate only within validated bounds | Strongest **research recommendation**, not a proven working solution. P052 demonstrates why control must remain authoritative and why source-art completion is required. Generative richness is not implemented/validated here. | CPU control base; optional selective GPU detail. Reject residuals that change silhouettes, sockets, costume identity or object masks. Detail is subordinate to control, not a replacement for it. |

Keep Wan as a motion-quality reference and potential source of reviewed pose/timing/style examples, not an unconstrained final-scene owner. Do not claim that adding a mesh, another diffusion sample or a global style filter solves the missing asset problem.

## Required reusable compiler contract

Input is an arbitrary semantic graph, not a fixed human skeleton: named joints, path/branch topology, rest coordinates, joint limits, part-parent relations, semantic contact roles, front/back occlusion, costume constraints, eye regions and pose coverage. Wings/tails/multiple legs must be declared by each asset. Distinguish observed artwork, inferred hidden surfaces and reviewed replacement art. Validate graph connectivity, normalized skin weights, non-inverted active triangles, rest reconstruction, permissible distortion and full pose coverage. Use a bounded deformation solver with topology-aware weights/constraints; RBF and linear blend skinning alone can fold and tear.

Compile canonical high-resolution paint into independent layers, UV meshes, skin weights, facial assets, grasp sockets and canonical measurements. Hidden shoulder surfaces/open hands/closed eyelids cannot be recovered faithfully by cutting the visible reference alone. Require reviewed multi-pose/reference art for them. A small reviewed annotation set can benchmark proposals, but the P052 annotations were authored by the local agent and **have NOT received human review**. The current compiler is deterministic assembly from those annotations, not autonomous semantic rigging.

The prototype stores source reference paths, region polygons, joint paths, pins, eye boxes, grasp/front-hand metadata, PNG layers, UV vertices, triangles, weights and a mask identifying Telea-inferred pixels. Independent eye *regions* are specified, but a professionally authored complete eye/eyelid replacement set is missing. Costume geometry is only represented in the existing texture/torso; a separately constrained garment topology remains missing. Only two provided characters are exercised; arbitrary-character automation is not demonstrated by synthetic arbitrary-chain tests.

## Reproduction and safe boundaries

CPU environment `/home/viki/Projects/youtube content/.venv/bin/`; GPU environment shared read-only `/home/viki/.gemini/antigravity/scratch/yt_autopilot/.studio_ai_venv/bin/python`. Studio source/configuration remains separate from YTA. Unique Comfy inputs are disposable inference staging only; no YTA pipeline file changed.

```bash
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_p052_control_tests.py --test A
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_p052_control_tests.py --test B
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/run_p052_control_tests.py --test C
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/audit_p052_controls.py
PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/python" scripts/p052_measure_pixels.py
PYTHONNOUSERSITE=1 /usr/bin/python3 scripts/plot_p052_metrics.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.:src "/home/viki/Projects/youtube content/.venv/bin/pytest" -q
```

These commands document the completed version, not authorization to rerun after the review gate. Encoders use `ffmpeg -n`; select a new version/output directory for rerenders. Existing failed attempts and initial B/C specifications remain archived. Native16fps/72frames per test, no interpolation or source motion generation. Review .5x uses uniform frame holds.

Optional `scripts/p052_s2v_pose_probe.py` reproduces a single fixed-seed installed-model conditioning probe only after review and exclusive GPU scheduling. It calls `unload_gemma()` then verifies available VRAM; busy GPU aborts. No audio/lip-sync, no new weights. The original attempted source/log/workflow are retained because the original call did not verify release and concurrent Ollama caused an invalid OOM experiment. Do not kill unrelated GPU jobs or treat this as proof that S2V cannot run on16GB.

## Gate

Human/ChatGPT should review whether to commission a small layered reference pack with completed hidden anatomy, open/closed hands and eyelids, before another rendering experiment. Any proposed model download requires explicit approval; shortlist and licensing/unknown hardware requirements are in the report. No full-scene retry, production integration or P06 begins automatically.
