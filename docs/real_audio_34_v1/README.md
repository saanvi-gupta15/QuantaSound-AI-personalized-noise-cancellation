# 34 user-supplied real-audio diagnostics

This folder is the **shareable, metadata-only** record of the 34 files received in December 2026. It contains the three intake reports, both-profile full-clip prediction CSV/JSON exports, and interpretation reports for the Siren, Vehicle horn and new mixed/other batches. The authoritative 34-row roster is `data/manifests/proposals/real_collection_34_v1/RECORDING_COHORT_34_V1.csv`; the current protocol is `docs/REAL_WORLD_34_DIAGNOSTIC_PROTOCOL_V1.md`.

| Batch | Records | Main outputs |
|---|---:|---|
| Siren singles | 10 | `QS50_SIREN_PRELIMINARY_EVALUATION.md`, `QS50_SIREN_PRELIMINARY_PREDICTIONS.csv/.json` |
| Vehicle horn singles | 10 | `QS50_HORN_PRELIMINARY_EVALUATION.md`, `QS50_HORN_PRELIMINARY_PREDICTIONS.csv/.json` |
| Reported real mixtures and other singles | 14 | `QS50_NEW_AUDIO_PRELIMINARY_EVALUATION.md`, `QS50_NEW_AUDIO_PRELIMINARY_PREDICTIONS.csv/.json` |

The original audio and 16 kHz mono WAV analysis copies are **not in Git**. They remain in local, Git-ignored `data/raw/real_collection_50_v1/`; the roster records their relative paths and SHA-256 hashes. Conversation and other human sounds may be present. Transfer any needed audio privately after consent/privacy review, retaining the relative paths; do not commit the raw files. Without those files, another checkout can inspect the exports and integration fixtures but cannot rerun this real-audio inference.

The separate `horn_trials/` folder preserves the validation reports and exposed-clip comparisons for two rejected focused-model continuation attempts. Their checkpoints are under `models/experimental/rejected_trials/`, with hashes and rejection status in its README. Neither is the active focused model.

`LOCAL_CPU_LATENCY_30_RUNS.json` records 30 warmed inference runs per profile on this Windows CPU using the same four-second 16 kHz synthetic fixture. It measures runtime, not recognition quality; model loading is timed separately.

After receiving and hash-checking the WAV analysis copies, rerun a single file with the existing CLI (no new inference implementation):

```powershell
python -m scripts.evaluate_full_clip data/raw/real_collection_50_v1/analysis_16k_mono/QS50-029.wav --profile focused --output artifacts/real34_recheck/QS50-029_focused.json
```

Use the `--profile broad` option for the other checkpoint. The CSV/JSON exports retain all class scores, saved thresholds, detections and per-recording processing times. Broad and focused scores are uncalibrated and must not be combined. These files were already viewed and are **diagnostic**, not an untouched final test. No independent second-review or verified class-absence masks exist yet; the unlisted detections are not confirmed false positives. The blind listening follow-up uses the existing app shell as documented in `docs/REAL_WORLD_34_REVIEW_HANDOFF.md`.
