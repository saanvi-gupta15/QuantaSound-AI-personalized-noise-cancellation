# QuantaSound project conclusion and handover v1

**Status at 2026-12-29:** The three components form a working, accepted **software and controlled-fixture demonstration**. Their research claims remain limited to the evidence below. This document updates the project-wide status; it does not change checkpoints, thresholds, historical results, audio, review events, or the earlier prospective study protocols.

## What the team completed

| Owner | Delivered and checked | Evidence boundary |
| --- | --- | --- |
| Saanvi — environmental recognition | Versioned AudioPacket and SoundContext v1, 527-class evidence registry, broad checkpoint with 47 trained outputs, focused checkpoint with 11 research outputs, callable API, CLI, Streamlit Environmental Intelligence page, and both-profile diagnostic exports for 34 supplied recordings. | Scores are uncalibrated and profile-specific. The 527 entries are a vocabulary, not 527 validated detections. The classifier supplies labels and scores, not isolated waveforms. |
| Rayna — adaptive processing | Offline LMS/NLMS/RLS processing and the Personalized ANC Studio. Rayna accepted the tested manual ANC Studio and Controlled Integration Demo paths after automated checks. With controlled `mix_3.wav`, she reported input/output SNR 3.24/22.42 dB, +19.18 dB improvement, and 708.78 ms processing latency. | These measurements use a synthetic controlled fixture and an aligned unwanted-sound reference. They do not establish physical acoustic ANC or natural-environment cancellation. Rayna did not separately state schema-parsing or timestamp sign-off. |
| Trisha — optimization | Quantum Lab's QAOA/classical comparison, recorded configuration handoff, and explicit acceptance of AudioPacket/SoundContext v1, both demo profiles, fixture hashes, and the joined report. The recorded QAOA candidate matched the classical best configuration in the checked run. | QAOA did not report convergence; the optimizer reached its evaluation limit. The demo replays the recorded choice. No quantum advantage is claimed. Classifier scores are context, not optimizer objectives or ANC filter commands. |

The Controlled Integration Demo joins a single fixture `audio_id`, one selected recognition profile's SoundContext, the **recorded** QAOA choice, and Rayna's adaptive processor. It verifies the software contract and controlled-signal path. It does not validate classification, cancellation, personalization, or optimization on an independent real-world cohort. See [team acceptance](TEAM_INTERFACE_ACCEPTANCE_V1.md) and [integration handover](TEAM_INTEGRATION_HANDOVER_V1.md) for the reviewers' exact statements and interface limitations.

## Recognition evidence to report

- Historical broad ESC-50 source-group experiment: micro F1 **0.414**, macro F1 **0.411**, mean AP **0.496**, top-1 **0.507** on 383 isolated mapped clips. The historical synthetic-mixture micro F1 was about **0.167**. Source/uploader independence and weak-label caveats remain documented in the original reports.
- Focused candidate-tag test: micro F1 **0.466**, macro F1 **0.397**, mean AP **0.486**, Hamming loss **0.125**, exact match **0.271** on its reported observed-label subset. A validation-only threshold retune yielded micro F1 **0.545**, macro F1 **0.564**, and Hamming loss **0.092** on 437 validation clips. These are different splits and evidence types; do not directly compare the broad and focused scores or treat the retuned validation figures as an independent test result.
- In the **exposed 34-recording diagnostic cohort**, the broad/focused profiles found Siren on **7/10** and **10/10** supplied Siren singles, Vehicle horn on **2/10** and **1/10** supplied horn singles, and both listed supported sounds in the same window on **0/6** and **1/6** eligible supplied two-sound clips. These are descriptive retrieval counts, not independent accuracy, precision, F1, false-positive, or exact-set-match estimates. The 34 recordings were already exposed to model diagnostics and must not be relabeled as untouched final-test samples.
- Two local review histories now cover **34/34** recordings each (`pv` and `trisha#1`). The combined append-only file contains 69 events, including a `pv` correction. Trisha's received history contains 34 initial submissions and no corrections. Their latest free-text labels still require adjudication, notably QS50-DIAG-001 (whistle versus rain) and QS50-024 (an `Unknown` main label with several secondary sounds). Original SG source descriptions are not a third independent review. All histories, exports, and audio remain Git-ignored; the private comparison is under `artifacts/real34_review/` on the source-data machine.

The 34-recording scope can close as **intake, inference, and two-reviewer diagnostic collection**. It cannot pass the old 50- or 110-recording prospective acceptance rules. Do not mark a registry class validated from this cohort. See [34-recording protocol](REAL_WORLD_34_DIAGNOSTIC_PROTOCOL_V1.md), [focused candidate report](ELEVEN_CLASS_CANDIDATE_REPORT.md), and [historical broad report](SAANVI_FINAL_HANDOFF.md).

## Preserved versions and current verification

- Broad checkpoint `models/esc50_custom_cnn.pt`: SHA-256 `a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`.
- Original focused checkpoint `models/experimental/eleven_class_cnn.pt`: SHA-256 `cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38`.
- Validation-retuned focused copy `models/experimental/eleven_class_cnn_validation_retuned.pt`: SHA-256 `472019f1ffb4e4c3561b71460501a960d46735c4cb5d02288b04877fa9e140d2`; it changes saved thresholds, not model weights. Its threshold version is `focused-validation-retuned-v1`.
- On the local Python 3.13 CPU environment, `$env:PYTHONPATH='src;.'; & 'C:\Users\arcab\AppData\Local\Programs\Python\Python313\python.exe' -m unittest discover -s tests -q` passed **74 tests** on 2026-12-29 after incorporating Trisha's integration safety-test commit `af81932`. The default WindowsApps `python` points to an interpreter without project dependencies and cannot run this suite as-is.
- `git status --short` was clean before this documentation update. No model or application code was modified for this conclusion.

## How to demonstrate and hand over

From the repository root, in the installed Python 3.13 environment:

```powershell
$env:PYTHONPATH='src;.'
& 'C:\Users\arcab\AppData\Local\Programs\Python\Python313\python.exe' -m streamlit run app.py
```

Use **Environmental Intelligence** for playback and separate broad/focused recognition, **Personalized ANC Studio** for Rayna's offline processing, **Quantum Lab** for Trisha's QAOA/classical comparison, and **Controlled Integration Demo** for the joined, synthetic fixture path. The callable recognition entry point is `src.quantasound.service.predict_sound_context(packet, profile="broad")`; use `profile="focused"` for the 11-output research model. Consumers must keep `audio_id`, `recognition_profile`, checkpoint hash, `threshold_version`, class-ID score map, and detection thresholds with the prediction. Use the original AudioPacket waveform for playback/DSP. The interface and fixtures are specified in [team integration handover](TEAM_INTEGRATION_HANDOVER_V1.md).

## Remaining decisions for final research closure

1. **Adjudicate the 34 reviews** and record supported presences, uncertain sounds, relevant verified absences, and source timing where possible. Keep both reviewers' append-only histories unchanged. An unresolved sound stays unresolved.
2. **Complete provenance and consent records** before privately sharing recordings that may contain other people or conversation. The raw 34-file cohort and review histories must remain outside Git.
3. **For an independent real-world performance claim**, freeze a new, previously unseen, source/session-disjoint cohort and its class/mixture eligibility rules before viewing predictions. Independently annotate and adjudicate it, then report support, raw counts, confidence intervals, weak classes, quiet/unknown behavior, and broad/focused results separately. If no new cohort is feasible, conclude the paper with the existing benchmark and exploratory diagnostic findings, without a real-world acceptance claim.
4. **If full formal interface sign-off is required**, obtain Rayna's explicit confirmation of SoundContext schema parsing and clip-relative timestamp interpretation. Her acceptance of the tested ANC and controlled-demo paths is already recorded; do not describe the narrower confirmation as blocking those paths.

**Conclusion for a paper or presentation:** QuantaSound demonstrates a working software interface linking experimental sound-category scores, offline adaptive processing with controlled references, and simulated configuration optimization. The controlled demo passed the reported team checks. Existing evidence also shows weak horn and overlapping-sound recognition; independent natural-environment recognition, physical ANC, and quantum advantage have not been demonstrated. State those boundaries alongside the positive software result.
