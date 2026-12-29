# ML work status after the 34-recording diagnostic cohort

**Status update, 2026-12-29:** The 34 recordings now have completed `pv` and `trisha#1` review histories in local Git-ignored storage, and Rayna and Trisha accepted the tested integration paths. The reviews are not yet adjudicated. The tables below preserve the original 2026-12-23 status; use [project conclusion and handover](PROJECT_CONCLUSION_AND_HANDOVER_V1.md) for the current team-wide status.

**2026-12-23.** The active supplied-audio scope is 34 recordings, not the old prospective 50-slot collection plan. `REAL_WORLD_34_DIAGNOSTIC_PROTOCOL_V1.md` defines the current evidence boundary; the 34-row roster is `data/manifests/proposals/real_collection_34_v1/RECORDING_COHORT_34_V1.csv`. The old 50-slot template and 110-slot protocol remain historical.

## Done now

| Work | Status and evidence |
|---|---|
| Existing recognition system | Broad and focused checkpoints, callable service, CLI, SoundContext schema and Streamlit Environmental Intelligence page exist. The 527-class registry is aspirational; broad has 47 trained outputs and focused has 11. |
| Supplied audio intake | All 34 originals preserved in Git-ignored local storage; separate 16 kHz mono WAV analysis copies, hashes and append-only intake/exposure records exist. No original or checkpoint was overwritten. |
| Both-profile diagnostic inference | Completed for 34/34 files, with no inference failures. Individual scores, saved thresholds, detections, window data and timing are in the three preliminary exports. |
| Blind review preparation | The existing Streamlit shell now has a 34-file blind listening page, a hash-checked neutral queue, resume/correction, append-only history and export. See `REAL_WORLD_34_REVIEW_HANDOFF.md`. No independent review has been submitted by this software change. |
| Local inference speed | On 30 warmed four-second 16 kHz CPU fixture runs, median/p95 were 9.97/13.14 ms broad and 10.30/13.31 ms focused; separate model load was 87.9/30.8 ms. See `real_audio_34_v1/LOCAL_CPU_LATENCY_30_RUNS.json`. This is one local timing run, not environmental accuracy evidence. |
| Demonstration | The app can show playback, scores and multiple detections. Show the actual successful examples and disclose misses. A classifier label does not isolate a waveform or perform ANC. |

## Not complete apart from integration

| Remaining work | Why it matters | Who can do it |
|---|---|---|
| Independent listening and exact-window source labels for these 34 | Only the user's reference labels are documented. Additional detected sounds are not verified absent, and mixtures lack adjudicated source timing. Precision, F1, confirmed false positives and formal exact-set-match remain undefined. | A second blind listener plus adjudication; the user need not personally re-record these files. |
| Recording provenance and quality review | Session/device/source and consent fields are incomplete; every MP3 emitted a decode warning, and some decoded peaks exceed full scale. This limits claims of source independence and technical eligibility. | Recording contributors and ML coordinator. |
| Horn and overlap recognition improvement | On ten horn singles, broad found 2 and focused found 1; on six fully supported new mixtures per profile, broad jointly found 0 and focused 1. That is not adequate evidence for reliable broad sound recognition or simultaneous-sound recognition. | ML development using separate source-safe training and validation data; preserve the existing checkpoints and keep these 34 out of training and threshold selection. |
| Independent final performance evaluation | All 34 recordings were exposed to predictions; the horn set was also used in rejected-trial diagnostics. They cannot be an untouched final test after improvement. The old 50-study pass rules do not apply to this retrospective diagnostic. | Only needed for a paper or patent-related performance claim; a future untouched cohort can be smaller and explicitly scoped, but must be planned before prediction access. |
| Rayna/Trisha acceptance | The SoundContext handoff and fixtures exist, but the team acceptance record still lists both consumers as pending. | Rayna and Trisha, coordinated with the ML owner. |

**Answer:** The user's recording contribution for the **34-file diagnostic** is complete for now. The ML implementation is usable for a limited demonstration and integration work can continue. The overall ML research work is **not** complete except for integration: evidence quality and observed horn/mixture performance remain open. Do not claim the 34-file diagnostic satisfies the frozen 50-study acceptance rules or establishes all 11 focused / 47 broad outputs. If no more recordings are practical, publish only appropriately qualified exploratory findings and document the observed failures.
