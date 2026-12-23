# QuantaSound 34-recording real-audio diagnostic protocol v1

**Current scope as of 2026-12-23.** This version supersedes the *collection target* in `REDUCED_REAL_WORLD_STUDY_PROTOCOL_V1.md` for the work being done now. The earlier 50-slot and 110-slot documents remain historical, unchanged evaluation plans. The 34-recording cohort is an **exposed diagnostic cohort**, not a prospective, untouched final test. Its pre-existing prediction exports and hashes remain historical observations; this document does not recompute or revise them.

The canonical 34-row roster is `data/manifests/proposals/real_collection_34_v1/RECORDING_COHORT_34_V1.csv`. It retains the original `QS50-*` identifiers so the existing intake history, audio, predictions and reports remain traceable. The older 50-row assignment template is inactive; its unfilled rows are not part of this 34-recording scope. Do not recode the three diagnostic clips as quiet recordings.

## Actual cohort

| Supplied group | Count | IDs | What can be described |
|---|---:|---|---|
| User-labelled Siren singles | 10 | `QS50-001`–`010` | Siren target detection on this submitted batch |
| User-labelled Vehicle horn singles | 10 | `QS50-011`–`020` | Horn target detection on this submitted batch; truck-horn taxonomy mapping needs review |
| User-labelled two-sound microphone captures | 11 | `QS50-021`–`031` | Clip/window target retrieval; complete pairs only where both outputs are trained |
| Other audible single sounds | 3 | `QS50-DIAG-001`–`003` | Pressure-cooker whistle, door creak and keyboard typing diagnostics |
| **Total supplied** | **34** | | **Not 34 independently eligible final-test recordings** |

The user supplied and confirmed the sound descriptions, reported the mixtures as sounds captured together with one microphone, and clarified that “ambulance” denotes an audible siren. These are the **user-verified reference labels for diagnostics**. A second independent reviewer, exact sound onset/end times, verified absence of other classes, and full device/session/source/consent metadata are not documented. Decodable audio and distinct hashes do not establish all those requirements. The original MP3 files are in Git-ignored private storage; 16 kHz mono WAV analysis copies and append-only intake/exposure events are retained there. Neither checkpoint nor saved thresholds are changed.

## Fixed analysis and valid measurements

Use the existing broad 47-output and focused 11-output profiles separately, with their saved thresholds and existing full-clip 4-second-window scan. Never average their scores. A target is unsupported if that profile lacks a trained output; it is not counted as a missed detection. A clip-level target detection means any scanned window crosses its saved threshold. A joint window detection means both supported target outputs cross threshold in the same window. The user-supplied sound descriptions apply to the clip, not necessarily every scanned window.

Report raw target detections and misses, supported/unsupported status, all saved class scores and thresholds, unlisted model detections, failures, model hashes and timing. The existing exports are:

- `QS50_SIREN_PRELIMINARY_PREDICTIONS.csv/.json` and `QS50_SIREN_PRELIMINARY_EVALUATION.md`.
- `QS50_HORN_PRELIMINARY_PREDICTIONS.csv/.json` and `QS50_HORN_PRELIMINARY_EVALUATION.md`.
- `QS50_NEW_AUDIO_PRELIMINARY_PREDICTIONS.csv/.json` and `QS50_NEW_AUDIO_PRELIMINARY_EVALUATION.md`.

These exports show Siren in **7/10 broad** and **10/10 focused** Siren singles; Vehicle horn in **2/10 broad** and **1/10 focused** horn singles. Of the 11 mixtures, **six per profile** have both user-listed sounds represented by trained outputs. Broad jointly detects **0/6** complete pairs; focused jointly detects **1/6**, `QS50-029` Siren plus Speech. The three other single sounds are diagnostic examples: both profiles detect keyboard; broad does not detect Creak; pressure-cooker whistle is untrained by either. These are descriptive observations, not independent performance estimates.

**Do not compute or claim a confirmed false-positive rate, precision, F1, exact-set-match rate, quiet-scene performance, unknown-sound rejection or an acceptance pass** from these 34 files. The labels do not verify absence of every other trained class; there are no quiet clips; mixture source presence is not independently marked within the exact model windows. The 34 files have already been exposed to model results, and the ten horn files were also used in diagnostic comparisons with rejected training trials. They cannot be presented as an untouched final test after the fact. The old 50-study minimum support and provisional pass thresholds do not transfer automatically to this retrospective cohort. Three-or-more-source evaluation is out of scope.

## Completion boundary and future use

For the **34-file diagnostic scope**, intake, conversion, hash checking, both-profile inference and result export are complete. No additional recording is required to close this diagnostic scope. Keep the 34 roster and all old 50/110 plans and records; do not delete blank historical slots, originals or annotation history.

For a **research-grade performance claim**, independently review the actual audio blind to model predictions, annotate supported presences, verified absences and mixture onset/offset, resolve uncertain taxonomy mappings, and document source/session provenance. A claim of unbiased final-test performance after model or threshold changes needs a separate, new, untouched cohort chosen and locked before prediction access. If no new cohort is collected, report this 34-file work honestly as an exploratory diagnostic with observed failures. Model integration can proceed separately, but integration cannot convert diagnostic evidence into independent validation.
