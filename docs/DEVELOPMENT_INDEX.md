# LOV Studio — Chronological Development Index

Oldest first; append new task/version entries. This index records evidence and review status, not artistic approval. Historical earlier benchmarks remain in [BENCHMARK_REGISTRY.md](BENCHMARK_REGISTRY.md); their verdicts must not be silently changed.

Dedicated Drive root: [LOV Studio Development](https://drive.google.com/drive/folders/10iojGyR1atFppd2MLSo6l0eKWqAcNXyW). Persistent IDs: `docs/DRIVE_LOCATIONS.json`. Reports: `docs/reports/`. Actual local media/metrics/manifests: `benchmarks/YYYY-MM-DD_<task>_vNNN/`.

## 2026-11-28 — P0 diagnostic v001 (historical read-only evidence)

Objective: explain the human-rejected P0 motion candidate. Verdict: **P0 REJECTED**; seven joins, no actual wraps, source endpoint mismatch and duplicated floor under different transforms. Exact measurements and limitations are in the report. No fixes occurred during the diagnostic.

Local report: `docs/reports/2026-11-28_LOV_P0_diagnostic_v001_REPORT.md`.

- [Read-only diagnostic report](https://docs.google.com/document/d/1Fg4DU_tCzne9iCJt1N4L_CSbAi4AE9Uw/edit)
- [Rejected P0 comparison](https://drive.google.com/file/d/1rv-IcO0OF1x7dT7wxATRRzisTwfxC9Ba/view)

## 2026-11-28 — P0.2 native16 stitch/grounding v001

Objective: exact source endpoints, zero-dissolve handoffs, single-plane floor and restrained contact shadow without diffusion/downloads. Verdict: **UNAPPROVED; human review pending**. Candidate84 frames at16fps,5.25s; comparison756 frames at48fps,15.75s (normal then half speed). Contact-aligned source seam IoU0.9959/0.9918; floor duplicate separation0px by construction. Toe drift does not uniformly improve. Sixteen software tests pass; they do not approve artistic quality. Wall time/render time/peak VRAM were not instrumented in that prior run and are explicitly marked not measured.

Local report: `docs/reports/2026-11-28_LOV_P02_v001_REPORT.md`. Local archive and verified hash/size/Drive manifest: `benchmarks/2026-11-28_P02_v001/`. [Drive benchmark folder](https://drive.google.com/drive/folders/1CakunD03nZheh4eGZB3Sob5-Ba5XhKgj).

- [2026-11-28_LOV_P02_v001_candidate_UNAPPROVED_1080p16.mp4](https://drive.google.com/file/d/1BlmoI7x0IAo_BAzafV2E-7x09FmeTZ_9/view?usp=drivesdk) — verified 2906392 bytes
- [2026-11-28_LOV_P02_v001_BEFORE_vs_AFTER_1x_then_0p5x.mp4](https://drive.google.com/file/d/1SKd7Vc4rgVI6FpmvAU3mpQa9sncuYWkQ/view?usp=drivesdk) — verified 7470806 bytes
- [2026-11-28_LOV_P02_v001_REPORT.md](https://docs.google.com/document/d/1caHI1sEf8L-wGnhyeuCDuLI1F7PxN0oB/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 21080 bytes
- [2026-11-28_LOV_P02_v001_seam_audit.jpg](https://drive.google.com/file/d/1w9LxvLP-eOfWsBKXvZaAcepo5TFVr4OE/view?usp=drivesdk) — verified 406131 bytes
- [2026-11-28_LOV_P02_v001_feet_audit.jpg](https://drive.google.com/file/d/1JUhTTH9gjXBETrbJjxeD-_MfZi4NNrTp/view?usp=drivesdk) — verified 189562 bytes
- [2026-11-28_LOV_P02_v001_native_endpoint_audit.jpg](https://drive.google.com/file/d/1uWJcHVOs_iNeWcY5dkOj30OPL54f1ead/view?usp=drivesdk) — verified 100037 bytes
- [2026-11-28_LOV_P02_v001_metrics.json](https://drive.google.com/file/d/17T5n6v_HPHSqOEnhBDj3W08ZPYlsgLD1/view?usp=drivesdk) — verified 82517 bytes
- [2026-11-28_LOV_P02_v001_run.log](https://drive.google.com/file/d/1ImDmPKHuUcnCtYZDe-7Jkdt8xPndj3_3/view?usp=drivesdk) — verified 2426 bytes

## 2026-11-28 — Mandatory reporting protocol v001

Objective: persistent per-task engineering reports, verified evidence uploads, local retention and review gates across context resets. Implementation: AGENTS section6 + startup links + versioned Drive/local archives + this index. Documentation task; no rendering/GPU work. Tests16 passed; Ruff and diff checks pass. User authorized the protocol; **P0.2 remains UNAPPROVED**. No production integration or new phase is authorized.

Local report: `docs/reports/2026-11-28_LOV_reporting_protocol_v001_REPORT.md`. Local instruction snapshot and manifest: `benchmarks/2026-11-28_reporting_protocol_v001/`. [Drive protocol folder](https://drive.google.com/drive/folders/1jmr6DOaalIS0olA4AMUrxv8NqNnDGIMN).

- [2026-11-28_LOV_reporting_protocol_v001_REPORT.md](https://docs.google.com/document/d/1kHPEtmUWyFTF_eBdQ8vBl-pUGbm4WAZs/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 4842 bytes
- [2026-11-28_LOV_reporting_protocol_v001_AGENTS.md](https://docs.google.com/document/d/1nGlz7Z7qkR6lhL-_XB0dBnq-0MNChw3l/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 11762 bytes

## 2026-11-28 — Drive organization v001

Objective: consolidate confirmed LOV files and distinguish current review, historical benchmarks, project documents and engineering/process records. **39 files and2 existing task folders moved;41/41 parent/size/MIME readbacks passed.** Existing links and both distinct legacy report variants preserved. No file deletions, content edits, sharing changes or GPU work. P0.2 remains **UNAPPROVED**.

- [01_Current_Human_Review](https://drive.google.com/drive/folders/1pgajsHp3410VmL3emI3HccBdpcQ52Ls3)
- [02_Benchmark_Archive](https://drive.google.com/drive/folders/1vDI6qwDpXbWV2kzrOO0ygoFyz7JDX5Xc)
- [03_Project_Docs_and_Handoffs](https://drive.google.com/drive/folders/1PrwnhEtpsugMTb5ACJHvIttiltLMnu9c)
- [04_Engineering_and_Process](https://drive.google.com/drive/folders/10VVNiff6ApPicXX8e7YiUUveqlAdwF_F)

Local report: `docs/reports/2026-11-28_LOV_drive_organization_v001_REPORT.md`. Local filing evidence: `benchmarks/2026-11-28_drive_organization_v001/`.

- [00_START_HERE.md](https://docs.google.com/document/d/1JYLIPF74a_vxlbBsPbYhXEOhluV_xZOR/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 3114 bytes
- [2026-11-28_LOV_drive_organization_v001_REPORT.md](https://docs.google.com/document/d/1P3KSkl9E7thyRYEZxop5F599wbtnCm6S/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 11695 bytes
- [2026-11-28_LOV_drive_organization_v001_manifest.json](https://drive.google.com/file/d/1bRM84HeVRja332OMP_wGbWdbVD49vnTE/view?usp=drivesdk) — verified 29074 bytes

## 2026-11-28 — P0.2 provisional approval and P0.3 extended stress v001

Human review provisionally accepted P0.2 and explicitly authorized this isolated P0.3 experiment. Earlier UNAPPROVED verdicts above describe their historical state; P0.2 is now archived as PROVISIONALLY_ACCEPTED, with existing IDs/media/reports preserved. No production approval.

P0.3: continuous1920x1080,30s,480frames at native16fps. Existing motion65.42% of Barnaby frames /70.98% of combined actor-frames. Four missing motions reported before local generation; no model downloads. Sampled generation peak13,837MiB; candidate render/encode28.76s. Ruff passes;21tests pass. Geometric seams are strong but carrying travel, natural stopping, pot geometry and reciprocal gaze remain unresolved. P0.3 artistic quality is UNAPPROVED; no production engine modifications or lip-sync work.

Local report: `docs/reports/2026-11-28_LOV_P03_v001_REPORT.md`; actual local evidence: `benchmarks/2026-11-28_P03_v001/`. All15task uploads verified by metadata, exact byte size and intended parent. [Current review folder](https://drive.google.com/drive/folders/18aTeU-wjl_qdBNlD7QPNbPc7ZZI7eThl).

- [2026-11-28_LOV_P03_v001_30s_1080p16_UNAPPROVED.mp4](https://drive.google.com/file/d/1SIzMOMRoeFcMAhORwy_8bQGNodIAmEtJ/view?usp=drivesdk) — verified 5174774 bytes
- [2026-11-28_LOV_P03_v001_TRANSITIONS_1x_then_0p5x.mp4](https://drive.google.com/file/d/1wAMqQgUE65qqBmHCB_s0xp5myWLAAU4b/view?usp=drivesdk) — verified 3429119 bytes
- [2026-11-28_LOV_P03_v001_ASSET_GAPS.md](https://docs.google.com/document/d/1qlpPHhx0BS_FLCSp42bqcaukhZfapvIi/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 3575 bytes
- [2026-11-28_LOV_P03_v001_existing_asset_audit.jpg](https://drive.google.com/file/d/16jAQNs40mS7qhcd3j1rnD297udRoaiSU/view?usp=drivesdk) — verified 434818 bytes
- [2026-11-28_LOV_P03_v001_TRANSITION_AUDIT.jpg](https://drive.google.com/file/d/1AebzYCr52-4ytyOMuCf6oAE9tpM4tYmB/view?usp=drivesdk) — verified 1634913 bytes
- [2026-11-28_LOV_P03_v001_PIP_TRANSITION_AUDIT.jpg](https://drive.google.com/file/d/1vokdTKFArJmHIjurLQRbUCjXJrWYQj6X/view?usp=drivesdk) — verified 234095 bytes
- [2026-11-28_LOV_P03_v001_STORY_CONTACT_SHEET.jpg](https://drive.google.com/file/d/1aIJGDiBtR8ATmm3sYK_b1dAoN_OzuB1g/view?usp=drivesdk) — verified 1478745 bytes
- [2026-11-28_LOV_P03_v001_FOOT_OBJECT_AUDIT.jpg](https://drive.google.com/file/d/1d9gLUUKaYxNMzyUc58G-QA1lfItKgC7B/view?usp=drivesdk) — verified 1924085 bytes
- [2026-11-28_LOV_P03_v001_generated_carry_pivot_audit.jpg](https://drive.google.com/file/d/1vwTq7uMsj03Bk8BM5RVX688Pz7ZHAQc5/view?usp=drivesdk) — verified 133884 bytes
- [2026-11-28_LOV_P03_v001_generated_setdown_idle_audit.jpg](https://drive.google.com/file/d/1ZWXCpdyqMS31wLKtrBJ-xi_UvPT-ZQ9C/view?usp=drivesdk) — verified 161830 bytes
- [2026-11-28_LOV_P03_v001_DIAGNOSTICS.png](https://drive.google.com/file/d/17_hoWXy-ahYG92AzKqWZbSl3RudHkHEQ/view?usp=drivesdk) — verified 186302 bytes
- [2026-11-28_LOV_P03_v001_FRAME_AUDIT.csv](https://drive.google.com/file/d/1Oywgen9U_CPruAMr66ngJCz86RwVawPn/view?usp=drivesdk) — verified 68594 bytes
- [2026-11-28_LOV_P03_v001_METRICS.json](https://drive.google.com/file/d/1vlXV3fAkxm_yYhK9lRHXDE26ad9fUrza/view?usp=drivesdk) — verified 5022 bytes
- [2026-11-28_LOV_P03_v001_ENGINEERING_EVIDENCE.zip](https://drive.google.com/file/d/1kvLyEL8n9Uwzj3rPhiv8UgxTwoQjsU19/view?usp=drivesdk) — verified 3749330 bytes
- [2026-11-28_LOV_P03_v001_REPORT.md](https://docs.google.com/document/d/1P5KTtLNaep9FJ6KZ2BKWv9JnYq2I82ao/edit) — verified 25334 bytes

## 2026-11-28 — P0.4 appearance and scene integration v001

P0.3 independent sampled-frame review received through the user: overall6.5/10, high-severity color, lighting, identity/texture, grounding, prop and interaction defects. P0.3 remains unapproved for production; user explicitly authorized P0.4 on the exact same sequence without new motion/models.

P0.4 isolated material-reference CPU prototype: canonical part-derived fur/apron/skin probabilities, bounded temporal appearance shifts, restrained2D painted light response, premultiplied edge treatment and alpha-projected contact shadows. No production engine integration. Same30s,1080p,480frames/native16fps;0px trajectory change;100% motion reuse. 76encoded frame indices audited. Fur median-L spread2.333→1.074,apron3.487→2.023; texture highpass correlation median0.990754. Only12/27material seam jumps improved;15regressed. Anatomy, prop geometry, gaze, foot sliding and staging remain unresolved. NOT a completed general semantic/identity/physical-relighting engine.

Fit34.95s,candidate render/encode61.17s,total pipeline99.34s,encoded audit31.47s. No GPU model loads/downloads; sampled whole-device peak2,388MiB includes desktop allocations. Ruff passes;27tests pass. Human approval:UNAPPROVED; stop for human and ChatGPT review.

Local report: `docs/reports/2026-11-28_LOV_P04_v001_REPORT.md`; actual local deliverables: `benchmarks/2026-11-28_P04_v001/`; input/output contract: `docs/P04_APPEARANCE_CONTRACT.md`. [P0.4 review folder](https://drive.google.com/drive/folders/1sr1iGsgTUwXQXbtLB1vtHqkZKivfTmmg).

- [2026-11-28_LOV_P04_v001_30s_1080p16_UNAPPROVED.mp4](https://drive.google.com/file/d/16v0y7c9NJPtikf1GqWRZDIW9VvkiNlNk/view?usp=drivesdk) — verified 5173317 bytes
- [2026-11-28_LOV_P04_v001_P03_vs_P04_30s.mp4](https://drive.google.com/file/d/1av0AOZdP4VNiCZlk6YlDVDxQzv2GlyVy/view?usp=drivesdk) — verified 3635750 bytes
- [2026-11-28_LOV_P04_v001_MATERIAL_MASK_AUDIT.jpg](https://drive.google.com/file/d/19owTyp0FvGmo_Q0X10CmPS3fr3uIU3Im/view?usp=drivesdk) — verified 483540 bytes
- [2026-11-28_LOV_P04_v001_MATCHED_APPEARANCE_AUDIT.jpg](https://drive.google.com/file/d/1VpwQIPKBwMZ4l8wpo0lg81hjRTocH9mD/view?usp=drivesdk) — verified 1792295 bytes
- [2026-11-28_LOV_P04_v001_SEAM_COLOR_AUDIT.jpg](https://drive.google.com/file/d/1mhthYVqHclW9sFxaMRsn774JTt_ZHIgw/view?usp=drivesdk) — verified 1027544 bytes
- [2026-11-28_LOV_P04_v001_30_FRAME_MATCHED_GRID.jpg](https://drive.google.com/file/d/1V6W9ceJmaE3orB4ta2l8slKt0RXyfIyi/view?usp=drivesdk) — verified 1855211 bytes
- [2026-11-28_LOV_P04_v001_DIAGNOSTICS.png](https://drive.google.com/file/d/1jB6XCG1yMBNmayvtANfjH8Rj6lGnsFTj/view?usp=drivesdk) — verified 373048 bytes
- [2026-11-28_LOV_P04_v001_FRAME_AUDIT.csv](https://drive.google.com/file/d/1w4dvL5iSc6OOnItAqA5WQm8q34i19EQ_/view?usp=drivesdk) — verified 59480 bytes
- [2026-11-28_LOV_P04_v001_ENCODED_AUDIT.json](https://drive.google.com/file/d/1tBpgOho9QHfba62RZQVcQge3N9JyWuMh/view?usp=drivesdk) — verified 189197 bytes
- [2026-11-28_LOV_P04_v001_CANONICAL_CONTRACT.json](https://drive.google.com/file/d/1BvO47kJCfSOx9L8sOqag5qplM2lY32UM/view?usp=drivesdk) — verified 5188 bytes
- [2026-11-28_LOV_P04_v001_ENGINEERING_EVIDENCE.zip](https://drive.google.com/file/d/16kp1Ebhj6rIc81fSabrMkNfA5DUnJAYj/view?usp=drivesdk) — verified 282819 bytes
- [2026-11-28_LOV_P04_v001_REPORT.md](https://docs.google.com/document/d/1x2lG0VObNuFJ0gw8XbG22oJpUxJ3YAzU/edit) — verified 25642 bytes

## Next human gate

Review P0.4 appearance recovery, painted shading and seam regressions at normal speed. No next phase, production integration, model download, new motion generation or lip-sync work without explicit approval. Known structural drift is not repaired by palette matching.




## 2026-11-28 — P04 human review update

Human explicitly accepted P04 as the experimental appearance baseline in the P05 authorization. This supersedes its earlier pending review state, without changing its preserved historical filenames/reports or granting production approval.

## 2026-11-28 — P05 controlled character performance v001

Objective: continuous26s two-character intentional approach, pickup, carry, release, response and idle at1080p/native16fps. Experimental source only; no production-engine integration. Human **UNAPPROVED**. Local diagnostic verdict **FAILED interaction**: reaction native24 adds a human/gift; largest foreground component replaces Pip at finalf297/18.5625s. Pot follows costume strap before carry/place; hand occlusion/gaze/anatomy/contact remain unresolved. Full unabridged normal/slow audit preserves this failure; boundary-only reel is supplementary and misses the corrupted midpoint. Corrected `_v002` sheets preserve aspect ratio and include both characters.

Measured torso-root destination errors1.289/1.129worldpx; max transition foot jump7.061screenpx; pot final target error44.038worldpx; main ground-gap median2.759/p956.897/max11.035worldpx. Contact LK candidate median0.379/p952.490/max7.524worldpx/frame (unverified stance; different baseline assets). Main motion-frame reuse43.27%; pooled both actors21.63%. Six new local skills/350nativeframes, no models downloaded. P04 archived deliverables12/12hashes unchanged. Numeric feasibility does not validate acting.

Fit125.43s, candidate render+encode70.11s, totalCPU195.62s; original audit112.45s, corrected sheets5.11s, full unabridged reel36.33s. Whole-device sampled generation peak15840MiB includes concurrent Ollama; max process-treeRSS50155.24MiB.33tests pass;10new Python files Ruff format/check clean. Global strict source Ruff excluding benchmark snapshots:94pre-existing diagnostics. No commit/push.

Local report:`docs/reports/2026-11-28_LOV_P05_v001_REPORT.md`; media/evidence:`benchmarks/2026-11-28_P05_v001/`; contract:`docs/P05_PERFORMANCE_CONTRACT.md`; persistent vision:`docs/STUDIO_VISION.md`. [P05 review folder](https://drive.google.com/drive/folders/1OtE-w7AXA93OeNcDfQ60C7Pe2yj78b8q). All18uploads below verified by metadata and exact local bytes; manifest checksums retained. Sharing unchanged; connected-account readback does not prove anonymous access.

- [2026-11-28_LOV_P05_v001_26s_1080p16_UNAPPROVED.mp4](https://drive.google.com/file/d/1fAjBXtQjCLBmNXYjSm4fMqsiYScoafkR/view?usp=drivesdk) — verified 5441805 bytes
- [2026-11-28_LOV_P05_v001_PREFLIGHT.md](https://docs.google.com/document/d/1f28eLW6x15t_6qKWGbC81CHQL_3nK1Va/edit) — verified 5237 bytes
- [2026-11-28_LOV_P05_v001_INTERACTION_NORMAL_THEN_SLOW.mp4](https://drive.google.com/file/d/1agQ5lsmhxAfekccF8j8U_Ck2tiU6GeXr/view?usp=drivesdk) — verified 5692776 bytes — **supplementary boundaries only; misses mid-clip failure**
- [2026-11-28_LOV_P05_v001_MATCHED_P04_vs_P05.mp4](https://drive.google.com/file/d/1lh8FcfybvBp7FKnnKYcZ2-SefgU9DsL5/view?usp=drivesdk) — verified 1493669 bytes
- [2026-11-28_LOV_P05_v001_FULL_INTERACTION_NORMAL_THEN_SLOW_v002.mp4](https://drive.google.com/file/d/1MDoq2Q-s13HLYNAVOQ3K6x62owa-TWmP/view?usp=drivesdk) — verified 9894647 bytes — **PRINCIPAL full interaction audit; all frames retained**
- [2026-11-28_LOV_P05_v001_WORST_TRANSITIONS_v002.jpg](https://drive.google.com/file/d/1yTIgab0rNqjWUzr2fMtaA2fPsaby6OpT/view?usp=drivesdk) — verified 886127 bytes
- [2026-11-28_LOV_P05_v001_IDENTITY_CONTINUITY_v002.jpg](https://drive.google.com/file/d/1ouUJ2e1-6qEgOb8SlYvXlRmgH41gNaSg/view?usp=drivesdk) — verified 1130227 bytes
- [2026-11-28_LOV_P05_v001_OBJECT_GAZE_AUDIT_v002.jpg](https://drive.google.com/file/d/1Zgq9WUasEWVWe_MltvksI6KINbmj1GLI/view?usp=drivesdk) — verified 1007533 bytes
- [2026-11-28_LOV_P05_v001_FEET_AUDIT_v002.jpg](https://drive.google.com/file/d/1OIt-7TcZMtVh2BNcQ8CaiP-0EDBjVjE5/view?usp=drivesdk) — verified 327586 bytes
- [2026-11-28_LOV_P05_v001_SOURCE_PROP_TRACKING.jpg](https://drive.google.com/file/d/1ECWIp1tTXqACYg9YWCWtLwdE8-Kiiedz/view?usp=drivesdk) — verified 86012 bytes
- [2026-11-28_LOV_P05_v001_CRITICAL_FAILURE_F297.jpg](https://drive.google.com/file/d/1SFc_rAuGMXv9md11chjNc3P6CdhSnEBU/view?usp=drivesdk) — verified 754931 bytes
- [2026-11-28_LOV_P05_v001_DIAGNOSTICS.png](https://drive.google.com/file/d/10A2VygOE1nYFbjFT_W84bmUoX1uV3eV9/view?usp=drivesdk) — verified 185521 bytes
- [2026-11-28_LOV_P05_v001_METRICS.json](https://drive.google.com/file/d/1NG2wqYIwJaj2sUiQoGqKQwOnjQI3TUtw/view?usp=drivesdk) — verified 18594 bytes
- [2026-11-28_LOV_P05_v001_FRAME_AUDIT.csv](https://drive.google.com/file/d/1Ob3bwcJZ7_vJXYwEK4uzq8sSWeF-qY7H/view?usp=drivesdk) — verified 129777 bytes
- [2026-11-28_LOV_P05_v001_OBJECT_AUDIT.json](https://drive.google.com/file/d/13HguxGdTPHzlvkIGpkA0-69vyo80yYF8/view?usp=drivesdk) — verified 145261 bytes
- [2026-11-28_LOV_P05_v001_REPORT.md](https://docs.google.com/document/d/1QoFbhROY04uk6L775OlJW2qvS_Zyho--/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 31316 bytes
- [2026-11-28_LOV_P05_v001_ENGINEERING_EVIDENCE.zip](https://drive.google.com/file/d/1mmWdyK4BYg1XtHe-XClzFcjpG_j_qBUP/view?usp=drivesdk) — verified 3324736 bytes
- [2026-11-28_LOV_P05_v001_DRIVE_MANIFEST.json](https://drive.google.com/file/d/1chY75zeHFnHvUBcg1z6KB5r4EjfCnu1i/view?usp=drivesdk) — verified 11344 bytes

## Current human gate — P05

STOP for human owner and ChatGPT review. P05 interaction is technically failed and artistically UNAPPROVED. No P05 revision, additional generation, production integration, lip-sync or P06 before approval. Review the complete candidate, full normal/slow reel, critical failure and report.


## 2026-11-28 — P05 human rejection and P051 isolated constrained-performance v001

P05 is **human REJECTED** at interaction quality. Preserve all failed assets and useful locomotion, registration, scheduling and appearance. P04 remains accepted experimental appearance baseline only. P051 is **UNAPPROVED**, isolated experiments complete with **unmet interaction criteria**. Full26s benchmark NOT rebuilt; no P06/production integration.

A:407/407frames feature-screened,171/407semantic-reviewed. Corrected full-canvas global CLIP baseline falsely accepts2/2badclips. Canonical/component/temporal screen rejects both human/gift reaction and duplicate-Pip idle;0/5hard false rejections,4/5uncertain positive deferrals. Actual library admissions0; five content-clear clips quarantined. General anatomy validation remains unreliable. B:17/18initial coordinate responses invalid; declared0..1000alternative yields16.169–50.619worldpx hand disagreement,0/10independent contact checks; real object execution BLOCKED. C:3.0625s reused single-character body plus subtle bounded local facial control, no new motion; gaze accuracy unmeasured, eye cross-view disagreement4.723/7.339worldpx, control skipped3/49frames. No convincing reciprocal gaze claim.

40tests pass;14new P051Python files/tests Ruff clean;94pre-existing global source diagnostics retained.33prior artifact/source hashes unchanged. Sampled device VRAM peak15777MiB; own-tree RSS4863.7MiB and externalOllama26746.7MiB are separate sampled proxies, not unique physical RAM or concurrent maxima. Existing CLIP used offline;0downloads/diffusion/manual frame repair. Combined C fit+two renders46.125s; end-to-end engineering wall unmeasured. Full resource methods/limitations in report.

Local archive:`benchmarks/2026-11-28_P051_v001/`; report:`docs/reports/2026-11-28_LOV_P051_v001_REPORT.md`; contract:`docs/P051_CONSTRAINED_PERFORMANCE_CONTRACT.md`. [P051 versioned review folder](https://drive.google.com/drive/folders/1Z7qdDDTsRD9p8HA4ynoOIPqKBi60j8k7). Below16artifacts verified against metadata/title/MIME/parent/exact local bytes; SHA256 manifest retained. Connected-account verification does not establish anonymous sharing; permissions unchanged.

- [2026-11-28_LOV_P051_v001_A_ASSOCIATION_3s_UNAPPROVED.mp4](https://drive.google.com/file/d/1ZcqA1D0VhfB1q_Rnz6dFDvwuriEv145G/view?usp=drivesdk) — verified 1420239 bytes
- [2026-11-28_LOV_P051_v001_B_CARRY_OBSERVATIONS_4s_UNAPPROVED.mp4](https://drive.google.com/file/d/1xo0ch1QxgIMi8LIxq6dibqC_f2NP9lo6/view?usp=drivesdk) — verified 1820314 bytes
- [2026-11-28_LOV_P051_v001_C_HYBRID_COMPARISON_3s_UNAPPROVED.mp4](https://drive.google.com/file/d/1dTPI48uxfwWC-V1be0Tcjn8FsMV8OQRl/view?usp=drivesdk) — verified 1591845 bytes
- [2026-11-28_LOV_P051_v001_C_REACTION_3s_1080p16_UNAPPROVED.mp4](https://drive.google.com/file/d/1VOc80Hj_NU0nRrcRPHbUBhVpQ0NrbRzl/view?usp=drivesdk) — verified 1119085 bytes
- [2026-11-28_LOV_P051_v001_ISOLATED_REVIEW_NORMAL_THEN_SLOW.mp4](https://drive.google.com/file/d/1wkJRR2UzryIPh3XnHILvx2mtXc6MNz7O/view?usp=drivesdk) — verified 13213218 bytes
- [2026-11-28_LOV_P051_v001_REPORT.md](https://docs.google.com/document/d/15Fs-pI2MFkcfhGtbc7HORSfERdV6-oAs/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 25247 bytes
- [2026-11-28_LOV_P051_v001_DIAGNOSTICS.png](https://drive.google.com/file/d/1e1n4h-AR1Qs9u6MKt9bxniEQl3We8E3R/view?usp=drivesdk) — verified 224411 bytes
- [2026-11-28_LOV_P051_v001_B_HAND_MASK_PROPOSALS.jpg](https://drive.google.com/file/d/14mh6mhjDqMQxxUV0O6DdA0_ng8vA3r9n/view?usp=drivesdk) — verified 96379 bytes
- [2026-11-28_LOV_P051_v001_C_FULL_ENCODED_FRAME_AUDIT.jpg](https://drive.google.com/file/d/1jJcpxzZffnFjFTRuOMoBXL3KV4w4F7ww/view?usp=drivesdk) — verified 1502017 bytes
- [2026-11-28_LOV_P051_v001_ADMISSION_METRICS.json](https://drive.google.com/file/d/1Yy0_AtDwEm1G1leKV9fXmGy1xcnH1yKZ/view?usp=drivesdk) — verified 6858 bytes
- [2026-11-28_LOV_P051_v001_GRASP_AUDIT.json](https://drive.google.com/file/d/1QfPAu862rTft5xvNLRjvQKael0DFKZiU/view?usp=drivesdk) — verified 12181 bytes
- [2026-11-28_LOV_P051_v001_REACTION_METRICS.json](https://drive.google.com/file/d/1_IZ4PNC4-U7qh0xKYPxNoVLBkTw1nNHo/view?usp=drivesdk) — verified 31446 bytes
- [2026-11-28_LOV_P051_v001_IDENTITY_FRAME_AUDIT.csv](https://drive.google.com/file/d/10nu159AeWrChrkxGV_vsDk1kEfwDK_jw/view?usp=drivesdk) — verified 78242 bytes
- [partner_idle_FULL_SOURCE_GRID.jpg](https://drive.google.com/file/d/1EGqUtwFr_btJQlHtnwKJgDQ-cCjGiqPZ/view?usp=drivesdk) — verified 461478 bytes
- [2026-11-28_LOV_P051_v001_FULL_CLIP_IDENTITY_AUDIT.zip](https://drive.google.com/file/d/1vXKb7riiH00IGwjJnfYTOsuyt-zScRj1/view?usp=drivesdk) — verified 17618443 bytes
- [2026-11-28_LOV_P051_v001_ENGINEERING_EVIDENCE.zip](https://drive.google.com/file/d/17X26vJd95mcHPCQBItlFnizce5l_v9A9/view?usp=drivesdk) — verified 17300971 bytes

- [2026-11-28_LOV_P051_v001_DRIVE_MANIFEST.json](https://drive.google.com/file/d/1ykBYzy8pm-ogzA4mVXKLifwF5oQMk26I/view?usp=drivesdk) — verified 30546 bytes; separate self-verification retained locally

## Current human gate — P051

STOP for human owner and ChatGPT review. Choose an independent semantic annotation/landmark/model-evaluation path before more implementation. No full-scene retry, new model download, production integration, lip-sync or P06. Automated tests and local visual review do not confer artistic approval.


## 2026-11-28 — P052 control-first painted2D architecture v001

**UNAPPROVED; visual feasibility not demonstrated.** Three isolated4.5s/native16fps/1080p tests: A articulated reach with independently owned pot, B targeted eye/blink/head/gesture controls, C stationary anticipation and spring-head follow-through. Exact socket residual0px does not validate grip. Shoulder gaps, closed-paw contact, eyelid seams and mesh folds remain. A2unreachable retraction frames. All-mesh inversions occur30/18/23frames (including transparent UV padding, not anatomy counts). Final independent pot template match.14px on3lateframes;2occluded frames mislocalize137.67px, so overall independent placement/contact unvalidated. No naturalness/gaze acceptance.

Recommendation: constrained hybrid with reviewed layered art/hidden-surface/open-hand/eyelid assets first; annotations are agent-authored unreviewed metadata, not autonomous compilation. Existing S2V control_video path identified. One fixed-seed no-audio pose probe failed at VAE before sampling amid concurrent Ollama;56.322s,0outputframes, inconclusive about model/hardware capability. Added verified VRAM-availability guard; no retry/other-job kill/download.

45tests pass;9new Python files/tests Ruff clean;94pre-existing global source diagnostics retained.79prior artifact/source hashes unchanged. CPU render+encode A15.338/B17.573/C14.350s, audit12.383s; B/Coverlap. CPU-stage GPU~2.5GiBdesktop only; failed probe whole-device15808MiB includes other model, own-treeRSS14412.9MiB. No fullscene/P06/production/lip-sync/3D/manualframerepair/seedsearch. P04 remains accepted experimental appearance baseline.

Local report:`docs/reports/2026-11-28_LOV_P052_v001_REPORT.md`; architecture:`docs/P052_CONTROL_FIRST_ARCHITECTURE.md`; archive:`benchmarks/2026-11-28_P052_v001/`. [P052 review folder](https://drive.google.com/drive/folders/149pcvsCOJsUxzQxWhQgus5w-_Mr2McZX). All18artifacts below verified by exact local bytes/title/MIME/parent; SHA256 retained. Sharing unchanged; connected-account verification does not establish anonymous access.

- [2026-11-28_LOV_P052_v001_A_4p5s_1080p16_UNAPPROVED.mp4](https://drive.google.com/file/d/1_WZ6tMgMVxzk3JVgD4h2A22VhRZ5OsGZ/view?usp=drivesdk) — verified 966960 bytes
- [2026-11-28_LOV_P052_v001_B_4p5s_1080p16_UNAPPROVED.mp4](https://drive.google.com/file/d/1PCmYiFp15ai_TXozwkfdyyfVlI_MCys1/view?usp=drivesdk) — verified 954692 bytes
- [2026-11-28_LOV_P052_v001_C_4p5s_1080p16_UNAPPROVED.mp4](https://drive.google.com/file/d/1Z8q3jQQDvg3H9zKhwAroIj7HJwQiS98s/view?usp=drivesdk) — verified 919094 bytes
- [2026-11-28_LOV_P052_v001_ABC_NORMAL_THEN_SLOW.mp4](https://drive.google.com/file/d/1WcF0Nsaa_Sco-0GOKA9nHumK3LKTI75H/view?usp=drivesdk) — verified 5574440 bytes
- [2026-11-28_LOV_P052_v001_C_vs_WAN_vs_V4_CONTEXT.mp4](https://drive.google.com/file/d/1s67SPDD0bhZrbVu6W_2rGjPnwNl2VHik/view?usp=drivesdk) — verified 859843 bytes
- [2026-11-28_LOV_P052_v001_REPORT.md](https://docs.google.com/document/d/1RIkcuxcFXRKo2n4ravehNqbD2JBcj0o9/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 29613 bytes
- [2026-11-28_LOV_P052_v001_ARCHITECTURE.md](https://docs.google.com/document/d/1P49iBQGHEwEMjXMIkuk3UvW-dDsUimej/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 7916 bytes
- [2026-11-28_LOV_P052_v001_DIAGNOSTICS.png](https://drive.google.com/file/d/1LaijI2H2S6BnojMSSq267K9s3fwtkrPM/view?usp=drivesdk) — verified 153640 bytes
- [2026-11-28_LOV_P052_v001_DETAIL_DEFECT_AUDIT.jpg](https://drive.google.com/file/d/13GpljTvZQzQ1XQH7Bm6Ebkx-ivcIniVO/view?usp=drivesdk) — verified 250645 bytes
- [2026-11-28_LOV_P052_v001_A_MATCHED_CROP_AUDIT.jpg](https://drive.google.com/file/d/1msf2mEuxZkJnXKnAhz2s33QoowSSoWaC/view?usp=drivesdk) — verified 558809 bytes
- [2026-11-28_LOV_P052_v001_A_ALL_FRAMES.jpg](https://drive.google.com/file/d/1ypVHUIGmYfZVK2MajiKcUH4rSuZUDafH/view?usp=drivesdk) — verified 1249354 bytes
- [2026-11-28_LOV_P052_v001_B_MATCHED_CROP_AUDIT.jpg](https://drive.google.com/file/d/146MvFtClO1XNedJAwZqnlIFZm05Xt9SO/view?usp=drivesdk) — verified 577732 bytes
- [2026-11-28_LOV_P052_v001_B_ALL_FRAMES.jpg](https://drive.google.com/file/d/12DjzyhmDv6x_dwHo2AE-MUVKX97eRT9W/view?usp=drivesdk) — verified 1271236 bytes
- [2026-11-28_LOV_P052_v001_C_MATCHED_CROP_AUDIT.jpg](https://drive.google.com/file/d/1hXSz2iojIF5eaX-APAMLzEk1mJ2ohmj2/view?usp=drivesdk) — verified 553239 bytes
- [2026-11-28_LOV_P052_v001_C_ALL_FRAMES.jpg](https://drive.google.com/file/d/112HGCAWg5xOWaBJdnc0KevX4Zh1i8NUr/view?usp=drivesdk) — verified 1241990 bytes
- [2026-11-28_LOV_P052_v001_CONTROL_METRICS.json](https://drive.google.com/file/d/1pc9I7f1ookzJpRtc3KGetYsZEiFF3JJv/view?usp=drivesdk) — verified 16300 bytes
- [2026-11-28_LOV_P052_v001_INDEPENDENT_PIXEL_AUDIT.json](https://drive.google.com/file/d/1e2OWCiQIpSzvAfJQX5fYzszQlduKaWc9/view?usp=drivesdk) — verified 2726 bytes
- [2026-11-28_LOV_P052_v001_ENGINEERING_EVIDENCE.zip](https://drive.google.com/file/d/1rTHQWI1DxGSueXDJboXLB2KECHX11Mpo/view?usp=drivesdk) — verified 51588664 bytes

- [2026-11-28_LOV_P052_v001_DRIVE_MANIFEST.json](https://drive.google.com/file/d/1wRgMIjFRdQkPpc7Fr0vX9C9bUjNyOIA_/view?usp=drivesdk) — verified 38492 bytes; self-verification separately retained

## Current human gate — P052

STOP for human owner and ChatGPT review. Select reviewed layered asset/annotation work and, if desired, an exclusive-resource installed-S2V control study. Model shortlist is research only; explicit approval required before any new download. No fullscene reconstruction, production integration, lip-sync or P06.

## 2026-11-30 — Production readiness stage 1 / v001

Owner requested production readiness before YTA integration. Added an opt-in capability/asset integrity and human-review contract plus CLI; prepared a reference pack brief and audited archived P052 diagnostics. No visible animation improvement claimed. 50 tests pass; new files Ruff clean. A/B/C archived flipped-mesh frame counts 30/18/23 of72; A has2unreachable frames. No new render/GPU job; audit0.0164s. Human approval UNAPPROVED. LOV remains not production-ready. Next: complete/review layered art and repair mesh/contact against it.

Local report: `docs/reports/2026-11-30_LOV_READINESS_v001_REPORT.md`; archive: `benchmarks/2026-11-30_readiness_v001`.

- [2026-11-30_LOV_READINESS_v001_REPORT.md](https://docs.google.com/document/d/1v822YyicM80rSgiNj3pQQ7jUAqEVnC4d/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 4457 bytes
- [2026-11-30_LOV_READINESS_v001_EVIDENCE.zip](https://drive.google.com/file/d/1SndVsLl9VJi9zBi00WxhlB3F589jD3Qn/view?usp=drivesdk) — verified 1746460 bytes
- [PAINTED_REFERENCE_PACK.md](https://docs.google.com/document/d/1Jo38Z_0hvlOiFN62MhLsiRv-SbNJ-2h7/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 3644 bytes
- [readiness_audit.json](https://drive.google.com/file/d/1SXnVkjLvAmlYOE5RZaWl0MDdRRIW3Y18/view?usp=drivesdk) — verified 5123 bytes
- [P052_EXISTING_DEFECTS_CONTEXT.jpg](https://drive.google.com/file/d/1CGHW0hamRuNfFFx-lKhl1uz2jUR2OsST/view?usp=drivesdk) — verified 250645 bytes


## 2026-11-30 — Viki / external agent-operated 2D runtime v001

Owner supplied Viki reference and authorized an isolated runtime test. Local Gemma→bounded parameter tracks→Rev2D at pinned revision f144581cdf1f12d781379c4df90d262b8c2dfa3d. Six-second144frame/24fps/1080p silent stationary performance; comparison6s normal then12s half speed. No new models/diffusion/core engine integration. Acting is too subdued; rough inferred eyelids; arm/walk/grasp NOT tested. OpenBone source reviewed only. LOV57tests pass; new scripts Ruff clean. Rev2D upstream2644pass/3fail/68skip. Extraction2.509s, local direction32.619s, render/audit22.092s. Render process-tree peak1501.36MiB RSS; CPU renderer. Human approval UNAPPROVED; STOP for owner/ChatGPT.

Local report: `docs/reports/2026-11-30_LOV_VIKI_RUNTIME_v001_REPORT.md`; archive: `benchmarks/2026-11-30_VIKI_RUNTIME_v001`.

- [VIKI_REV2D_6s_1080p_UNAPPROVED.mp4](https://drive.google.com/file/d/10uLq_evjA2WR571IKNWUhKgnCrwWwBhu/view?usp=drivesdk) — verified 95237 bytes
- [VIKI_SOURCE_vs_REV2D_NORMAL_THEN_SLOW.mp4](https://drive.google.com/file/d/1UwrXA9qCTM-fl_0IwuHTW4-SPvrRJVZf/view?usp=drivesdk) — verified 535070 bytes
- [VIKI_FACE_CONTACT_SHEET.png](https://drive.google.com/file/d/1ZxGQ5lDRn-0rwbHlEZyLdbFMxWbyikwi/view?usp=drivesdk) — verified 159706 bytes
- [VIKI_BLINK_TIMING_AUDIT.png](https://drive.google.com/file/d/1ypuIh-cg-xPfOjRb-v8ZP2YBhOdtCw66/view?usp=drivesdk) — verified 97713 bytes
- [VIKI_BLINK_EXTREMES.png](https://drive.google.com/file/d/1BL_mgYdQdWVpP-mpbwi40s7nVUwU3ATL/view?usp=drivesdk) — verified 490675 bytes
- [2026-11-30_LOV_VIKI_RUNTIME_v001_REPORT.md](https://docs.google.com/document/d/1WZogmaTgpav_sGaEHFp486MzdRpdOLJN/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 13250 bytes
- [VIKI_RUNTIME_v001_ENGINEERING_EVIDENCE.zip](https://drive.google.com/file/d/1nZzGUvTKq8CMkA5wWoVKzaVeGgqoifqT/view?usp=drivesdk) — verified 28898240 bytes


## 2026-11-30 — Viki OpenBone reach v001

Owner authorized isolated OpenBone reach and weight-shift. Visually failed: severe arm distortion and 105/144 frames have inverted mesh triangles; up to 3.34 source pixels boot-region LK displacement proxy. Runtime IK reaches its target but rendered contact not validated. OpenBone45 focused tests and LOV57 tests pass; human approval UNAPPROVED. CPU frame rendering7.603s; composition9.473s; VRAM not sampled. Source, configuration, prior clipped attempt and reproducibility retained. Stop for human/ChatGPT review; no production integration.

Local report `docs/reports/2026-11-30_LOV_VIKI_OPENBONE_v001_REPORT.md`; archive `benchmarks/2026-11-30_VIKI_OPENBONE_v001`.

- [VIKI_OPENBONE_REACH_1080p_UNAPPROVED.mp4](https://drive.google.com/file/d/1bk8yuXOczhPbRPNjZf_vCdFLqZcwVpry/view?usp=drivesdk) — verified 344786 bytes
- [VIKI_SOURCE_vs_OPENBONE_NORMAL_SLOW.mp4](https://drive.google.com/file/d/1gL7BGy-M01GtUhyHCN_lyTkA1BfCIx9r/view?usp=drivesdk) — verified 1174377 bytes
- [VIKI_OPENBONE_REACH_AUDIT.png](https://drive.google.com/file/d/1gDH5ROZA2iuy_68ohbnq2J8K3gBKBJHu/view?usp=drivesdk) — verified 886206 bytes
- [2026-11-30_LOV_VIKI_OPENBONE_v001_REPORT.md](https://docs.google.com/document/d/19_MepTU6zAVudS6Eu65bk_2N9CGFFHPY/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 8275 bytes
- [VIKI_OPENBONE_ENGINEERING_EVIDENCE.zip](https://drive.google.com/file/d/1Za8XtUG-1KfKzjEkZvJXdeQlrAih4g9N/view?usp=drivesdk) — verified 73150565 bytes


## 2026-11-30 — Character compiler v001 / partial implementation

Gemma vision region proposals + bounded validation, revision feedback, provisional crops and human-review admission check. Viki selected proposal misses20.6% alpha, Pip proposal23.1%; semantic validity not established. Single offline img2img open-hand probe fails identity and hand control; full-frame square resizing confounds result. No animation or approved rig; no production integration. 60 LOV tests pass; Ruff clean. Img2img26.024s, sampled whole-device peak15045MiB. Human/ChatGPT review required. Report `docs/reports/2026-11-30_LOV_CHARACTER_COMPILER_v001_REPORT.md`; archive `benchmarks/2026-11-30_CHARACTER_COMPILER_v001`.

- [2026-11-30_LOV_CHARACTER_COMPILER_v001_REPORT.md](https://docs.google.com/document/d/1C8viK415auRs00A-Fau1px5UBZHvB6Gx/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) — verified 7582 bytes
- [CHARACTER_COMPILER_VISUAL_AUDIT.jpg](https://drive.google.com/file/d/1ylRPrgLhZRB_-imQCnjo2IFVhtW-ly90/view?usp=drivesdk) — verified 172018 bytes
- [candidate.png](https://drive.google.com/file/d/1S9GLwEbbCfcdh_wpvbtdSRbL-7DSpT5Y/view?usp=drivesdk) — verified 352290 bytes
- [CHARACTER_COMPILER_EVIDENCE.zip](https://drive.google.com/file/d/1GpA1xDI4A37LU6PM4jcgX3FJAvr741Z-/view?usp=drivesdk) — verified 9214016 bytes

## 2026-11-30 — Gemma character from description v001 (unapproved)

Gemma designed Elara; local Z-Image produced one painted character and BiRefNet a transparent cutout. Generation 68.846 s; compiler 35.957 s; sampled device peak VRAM 15,601 MiB. Ruff clean; 60 tests passed. The proposed parts are not a validated rig. Human and ChatGPT review pending.

- [character_raw.png](https://drive.google.com/file/d/1VrfCvVqc6RDJ1_I3SFG1FGw1SMVYl03G/view?usp=drivesdk)
- [character_rgba.png](https://drive.google.com/file/d/1lr5QcDHGprEg9LGE6jCqhnU5JmurQYy9/view?usp=drivesdk)
- [character_description.json](https://drive.google.com/file/d/1w1yllzUDs5pKFYkReGJ-HhnwzRZez1LS/view?usp=drivesdk)
- [2026-11-30_LOV_GEMMA_CHARACTER_v001_REPORT.md](https://docs.google.com/document/d/14g2AW-vzQZsXcsCdHlFQIbBWrKAdeSER/edit?usp=drivesdk)
- [GEMMA_CHARACTER_EVIDENCE.zip](https://drive.google.com/file/d/1gCxpz0-EOBPtl5x88CNgyOq7AcqBhuRL/view?usp=drivesdk)
- [annotation_review.jpg](https://drive.google.com/file/d/1CiiDgHGYAKY6Dkj6WeSUhy1-APpST9Zd/view?usp=drivesdk)
