# LOV Studio Drive Organization — Engineering Report v001

Date:2026-11-28. User-authorized scope: organize the LOV Drive folder. This is metadata/documentation work, not a new development phase or rendering experiment.

## Objective and hypothesis

Make the latest review package easy to find while preserving historical evidence and project documentation. Hypothesis: a small numbered top-level structure, benchmark-grouped archives, a root Start Here guide and a synchronized chronological index reduce ambiguity between current candidates, rejected experiments and reference documents.

## Before/after

Before: the development root contained the P0.2 folder, reporting-protocol folder and index. Most older confirmed LOV videos/reports/audio stems were scattered in My Drive root or the old mixed YTA upload folder. Two legacy performance reports had identical titles despite different contents/sizes.

After: four numbered categories contain current human review, ten historical benchmark groups, project documents/handoffs and engineering/process records. The root keeps the Start Here guide and chronological index. P0.2 remains a complete package of8 files. The two legacy report variants are retained as1783B/2754B variants, not deduplicated or overwritten.

## Implementation and affected files

Drive API updates used only verified source parent removal, destination parent addition and three descriptive folder/report renames. No file_uri/content replacement was passed when moving historical evidence. Original Drive IDs and direct links remain valid. No files were deleted, shared or made public. No unrelated voice-clone script or engineering PDF from broad search results was moved.

Local documentation: `docs/DRIVE_LOCATIONS.json`, `docs/DRIVE_GUIDE.md`, `docs/DEVELOPMENT_INDEX.md`, `docs/SESSION_STATE.json`, plus an AGENTS filing reminder. Evidence: `benchmarks/2026-11-28_drive_organization_v001/` contains a guide copy and before/after manifest. This report is retained in `docs/reports/`. Production code, source media, baseline renders and frozen fallbacks are unchanged.

## Performance, rendering and VRAM

Move/update API loop: **51.122s**, measured with wall-clock timestamps around the41 sequential move requests; excludes discovery, folder creation, metadata verification and report uploads. Overall task wall time: not measured. Rendering time and peak GPU VRAM: **not applicable**; no GPU, models, diffusion, TTS or video render was run.

## Verification and test results

- 41 items moved:39 confirmed LOV files plus2 existing task folders.
- 41/41 metadata readbacks verified expected new parents; every available file size and MIME type matched pre-move metadata, with unchanged file IDs. Existing child file IDs in the moved P0.2/process folders remain unchanged.
- Four top-level categories and ten historical benchmark folders were created. Root inventory was read back after moving the old top-level task folders.
- No software behavior changed; pytest/Ruff were not rerun for this Drive organization task. Relevant checks are metadata/manifest consistency, parent/ID/size/MIME verification and `git diff --check`.
- The new guide, manifest, report and updated chronological index are metadata/size-verified after upload. All direct links are recorded in the index.

## Known limitations and unresolved defects

Scope is confirmed LOV files from the repository benchmark registry plus explicitly named LOV project/report search results. This is not a claim that every historic loose artifact on the account has been discovered. No content-based duplicate comparison or deletion was performed. Identical sizes/IDs and metadata-only API operations are evidence of preservation; no remote byte checksum was supplied by the connector. Native document content was not read or changed. Artistic defects and pending review status are unchanged.

## Recommended next steps and human approval

Open the Current Human Review package and review P0.2's normal/half-speed video, report and audit sheets. Record a scoped human decision before any production integration or permanent Engine2 change. File future experiments according to the guide and update the index. Organization was explicitly authorized by the user; **P0.2 artistic approval remains UNAPPROVED**.

## Final filing inventory

| File/folder | New category | Verified direct link | Bytes |
| --- | --- | --- | --- |
| PHASE_B4_OWL_10S.mp4 | 01_Phase_B4_Legacy | [Open](https://drive.google.com/file/d/1RT2MW62ts_ML4pSwYQ0N7ACMkE8Xq_bF/view?usp=drivesdk) | 8485636 |
| PHASE_B4_30S_ORIGINAL_FILM.mp4 | 01_Phase_B4_Legacy | [Open](https://drive.google.com/file/d/1OEbzounN_aZbJYFwYFfH3rhOrDcBCEUd/view?usp=drivesdk) | 12666834 |
| ORGANIC_VECTOR_V2_60S.mp4 | 02_Organic_Vector_V2_Legacy | [Open](https://drive.google.com/file/d/125-E2Aro_MRfqBaVFxQfU6TlSL5cgEgH/view?usp=drivesdk) | 34542615 |
| ORGANIC_VECTOR_V2_ENGINEERING_REPORT.md | 02_Organic_Vector_V2_Legacy | [Open](https://docs.google.com/document/d/1gQzv2hpkAtHW1DSyVX7xL8DhpqCfmBQC/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) | 3206 |
| LOV_7ENGINE_BENCHMARK_14S.mp4 | 03_7Engine_V3_Art_Approved_Only | [Open](https://drive.google.com/file/d/11zJksJuwEcJdqHbHkJFwiHNMvSGbaQox/view?usp=drivesdk) | 19881338 |
| LOV_7ENGINE_BENCHMARK_REPORT.md | 03_7Engine_V3_Art_Approved_Only | [Open](https://docs.google.com/document/d/12rFyPpND6tjHHsBPA0WBF9AANNh9e7l-/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) | 2351 |
| LOV_PERF_UPGRADE_BENCHMARK.mp4 | 04_Performance_V4_Motion_Rejected | [Open](https://drive.google.com/file/d/1zKZyHkmaLbVC6q1b0mw1xUrp2Agevcq9/view?usp=drivesdk) | 19575985 |
| stem_dialogue.wav | 04_Performance_V4_Motion_Rejected | [Open](https://drive.google.com/file/d/1nDneW3KZVdeL91al0A0ooJyaHKgD_3B8/view?usp=drivesdk) | 3004844 |
| stem_music.wav | 04_Performance_V4_Motion_Rejected | [Open](https://drive.google.com/file/d/1H2WwDld2GYwzBRsLnJthx-8UpK4IjX7x/view?usp=drivesdk) | 3004844 |
| stem_ambience.wav | 04_Performance_V4_Motion_Rejected | [Open](https://drive.google.com/file/d/1sjazL-W4wDIzkE0n-WMzsDdEJ28ADCwn/view?usp=drivesdk) | 3004844 |
| stem_foley.wav | 04_Performance_V4_Motion_Rejected | [Open](https://drive.google.com/file/d/1ny46uvvYdASYaopLTQ1VzVpMGPiun4oc/view?usp=drivesdk) | 3004844 |
| walk_ABC_side_by_side.mp4 | 05_Wan_I2V_Motion_Baseline | [Open](https://drive.google.com/file/d/1CnqqE0eTMMDUroJpZoqp8VAJEykVHMqj/view?usp=drivesdk) | 954405 |
| 02_turn_C.mp4 | 05_Wan_I2V_Motion_Baseline | [Open](https://drive.google.com/file/d/1IW4o-jUyqO7zpuXzavHv6QKwwwbxZVZU/view?usp=drivesdk) | 469067 |
| 03_jump_C.mp4 | 05_Wan_I2V_Motion_Baseline | [Open](https://drive.google.com/file/d/1H6oTCZ-p4VMS-lUI7H5dx_DubeozC84T/view?usp=drivesdk) | 605261 |
| 04_pickup_C.mp4 | 05_Wan_I2V_Motion_Baseline | [Open](https://drive.google.com/file/d/1LGDkOZeeAfwHJOwV09eE_w6pQJP49LnE/view?usp=drivesdk) | 468802 |
| 05_emotion_C.mp4 | 05_Wan_I2V_Motion_Baseline | [Open](https://drive.google.com/file/d/1BUozc5r6GbBPYm_W0lsqWpQyJSyaud0M/view?usp=drivesdk) | 456892 |
| test1_bg_preservation.mp4 | 06_Wan_Control_Tests | [Open](https://drive.google.com/file/d/1MwXIlmjArVfJivAqplbBNnU59SPjKX5G/view?usp=drivesdk) | 1281458 |
| test2_two_char_handoff.mp4 | 06_Wan_Control_Tests | [Open](https://drive.google.com/file/d/1I5dJq4QdEFzRW6grM_bOECzmK5HquwUL/view?usp=drivesdk) | 1525406 |
| test3_facial_lipsync.mp4 | 06_Wan_Control_Tests | [Open](https://drive.google.com/file/d/1U_2DYwf8hfnwF-n80OqZXnrHz1-KevgI/view?usp=drivesdk) | 835538 |
| test4_cross_shot_3cuts.mp4 | 06_Wan_Control_Tests | [Open](https://drive.google.com/file/d/189h7iIKWL4L4jM4mEfEp4IwZUkIFCQK5/view?usp=drivesdk) | 3328931 |
| comparison_direct_wan_vs_cached.mp4 | 07_Reusable_RGBA_Provisional | [Open](https://drive.google.com/file/d/1khRjJdRNXB57gN2yBV_FrJLwiALxYYKw/view?usp=drivesdk) | 2218946 |
| sceneA_cached_composition.mp4 | 07_Reusable_RGBA_Provisional | [Open](https://drive.google.com/file/d/1n8524AMl1oz0KPVlNZjP95iEOvm7a4Bj/view?usp=drivesdk) | 5739416 |
| sceneB_zero_diffusion_redirection.mp4 | 07_Reusable_RGBA_Provisional | [Open](https://drive.google.com/file/d/1V2FfGNJXEhQ76xI5Brv59zBVIqJywpHo/view?usp=drivesdk) | 7054729 |
| mg_10s_v1_vs_v2_side_by_side.mp4 | 08_Motion_Graph_Motion_Rejected | [Open](https://drive.google.com/file/d/1r0fM6c0rNCXkM0b1LsvSTAKOaSD2n6Zz/view?usp=drivesdk) | 3814302 |
| mg_bench_10s_v1.mp4 | 08_Motion_Graph_Motion_Rejected | [Open](https://drive.google.com/file/d/1pLUI0-oZwdZXeZXtXpjZ_0M99kFHE6zA/view?usp=drivesdk) | 9439438 |
| mg_bench_10s_v2_zero_diff.mp4 | 08_Motion_Graph_Motion_Rejected | [Open](https://drive.google.com/file/d/1MRAqymagTrZmPB7bm3Y2I8Pwh13Azywu/view?usp=drivesdk) | 9980157 |
| motion_graph_10s_audit.jpg | 08_Motion_Graph_Motion_Rejected | [Open](https://drive.google.com/file/d/1mYQVkCJ1LCy0-Z05ko9UhDh4hXjcF3M4/view?usp=drivesdk) | 342147 |
| comparison_i2v_vs_s2v_lipsync.mp4 | 09_Wan_S2V_Deferred_Unapproved | [Open](https://drive.google.com/file/d/1wqOctgv--5o26W_ShwXjs3GJXjsAsmys/view?usp=drivesdk) | 1019986 |
| barnaby_wan_s2v_4s.mp4 | 09_Wan_S2V_Deferred_Unapproved | [Open](https://drive.google.com/file/d/1XSAvjmb-I6mz0QJ3QOifcEsArq_geX_R/view?usp=drivesdk) | 737323 |
| wan_s2v_vs_i2v_audit.jpg | 09_Wan_S2V_Deferred_Unapproved | [Open](https://drive.google.com/file/d/1Fig8oU4LbF7qgGhNd6Z6wPesVKQmleAw/view?usp=drivesdk) | 227453 |
| LOV_P0_motion_jitter_BEFORE_vs_AFTER_review_required.mp4 | 10_P0_Jitter_Candidate_REJECTED | [Open](https://drive.google.com/file/d/1rv-IcO0OF1x7dT7wxATRRzisTwfxC9Ba/view?usp=drivesdk) | 5857064 |
| LOV_P0_motion_candidate_1080p_UNAPPROVED.mp4 | 10_P0_Jitter_Candidate_REJECTED | [Open](https://drive.google.com/file/d/16XqdHMoCGHWU_owj6DrMl9mz3vT88yLv/view?usp=drivesdk) | 9518839 |
| LOV_P0_DIAGNOSTIC_REPORT.md | 10_P0_Jitter_Candidate_REJECTED | [Open](https://docs.google.com/document/d/1Fg4DU_tCzne9iCJt1N4L_CSbAi4AE9Uw/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) | 181456 |
| LOV Studio — ChatGPT to Gemini / Strategic & Technical Handoff — 28 Nov 2026 | 03_Project_Docs_and_Handoffs | [Open](https://docs.google.com/document/d/1pt9XSHGKU1LlJjAv94XKxezpr4pXcuTNrU5uz79XWLQ/edit?usp=drivesdk) | 6492 |
| LOV Animation Studio — The Lantern Keepers / Creative & Technical Blueprint | 03_Project_Docs_and_Handoffs | [Open](https://docs.google.com/document/d/1YBgpQLL5vvU3NQdOU5un1866vp2OATA_dG7Z8piXOy4/edit?usp=drivesdk) | 5922 |
| LOV_STUDIO_CODEX_HANDOFF_CONSOLIDATED.md | 03_Project_Docs_and_Handoffs | [Open](https://docs.google.com/document/d/1ipVNnY7SsEDrWBeYtx9Y4OgdcYDggyDW/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) | 56900 |
| LOV_PERF_UPGRADE_REPORT_legacy_2754B.md | 04_Performance_V4_Motion_Rejected | [Open](https://docs.google.com/document/d/1xelCIMU6OyPGuo4FEJmDnis0pLslEtTH/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) | 2754 |
| LOV_PERF_UPGRADE_REPORT_legacy_1783B.md | 04_Performance_V4_Motion_Rejected | [Open](https://docs.google.com/document/d/1CAZEtQohh4v2KqwJTjlbxasPXQyqqKOw/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) | 1783 |
| CHAR_ANIM_BENCHMARK_REPORT.md | 05_Wan_I2V_Motion_Baseline | [Open](https://docs.google.com/document/d/1GGkIkAtfumLDyJc1LNEzVkfpyxMUwugS/edit?usp=drivesdk&ouid=105389567770499084221&rtpof=true&sd=true) | 3502 |
| 2026-11-28_P02_v001_UNAPPROVED | 01_Current_Human_Review | [Open](https://drive.google.com/drive/folders/1CakunD03nZheh4eGZB3Sob5-Ba5XhKgj) | folder |
| 2026-11-28_reporting_protocol_v001 | 04_Engineering_and_Process | [Open](https://drive.google.com/drive/folders/1jmr6DOaalIS0olA4AMUrxv8NqNnDGIMN) | folder |
