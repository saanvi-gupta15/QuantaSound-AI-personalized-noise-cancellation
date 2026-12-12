# Saanvi's independent implementation and research handoff

This is the completed independent classifier and Environmental Intelligence package for the ESC-50 research prototype. It is ready for Ayantika's methods/results drafting and for Rayna and Trisha to consume as a versioned input. Integration with their implementations is a separate final step.

## Scope and evidence

The AudioSet-derived registry contains 527 class IDs and hierarchy metadata. ESC-50 supplies training evidence for 47 explicitly mapped categories; three categories were excluded because a defensible registry mapping was unavailable. No pretrained model, weights, embeddings or hosted model API were imported. All 527 registry rows remain unvalidated for real-world recognition. The app shows research candidates, not certified detections.

| Data item | Count or rule |
|---|---:|
| Original ESC-50 clips in dataset | 2,000 across 50 benchmark categories |
| Mapped source clips used | 1,880 across 47 categories |
| Grouped training / validation / test source clips | 1,122 / 375 / 383 |
| Synthetic mixtures used for training | 150, using only training sources |
| Held-out synthetic mixtures used only for diagnostic evaluation | 150 validation and 150 test |
| Original source-group rule | Related excerpts of one Freesound source remain in one split |

Raw ESC-50 audio is local and excluded from Git. The dataset carries CC BY-NC 3.0 terms; attribution is in `reports/esc50/ESC50_LICENSE.txt`. The source manifest records file hashes, IDs, rates, labels, source groups, license and provenance. Mixture manifests record exact scaled stems, crop positions, gains and SNRs. See `reports/esc50/data_audit.json`, `asset_verification.json` and `acquisition.json`.

Dataset citation: K. J. Piczak, “ESC: Dataset for Environmental Sound Classification,” ACM Multimedia, 2015, DOI: [10.1145/2733373.2806390](https://doi.org/10.1145/2733373.2806390). The [official repository](https://github.com/karolpiczak/ESC-50) documents its folds, source IDs and attribution.

## Method for the paper

The classifier uses a custom four-block convolutional network (523,759 parameters) built in this repository and initialized randomly. The shared frontend converts normalized audio to mono at 16 kHz, takes the first four seconds, and computes a 128-band log-Mel spectrogram with FFT length 1,024 and hop length 256. The network has 527 independent output logits. Only observed class labels contribute to masked binary cross-entropy loss; the ESC-50 experiment observes its mapped 47-class subset. Training used Adam at 0.001, batch size 16, at most 12 epochs, seed 42 and a validation-loss-selected checkpoint. Per-class thresholds were tuned on validation audio. The Random Forest comparison used the same grouped split and observed-label mask with summary statistics of the same log-Mel features.

This grouped 60/20/20 experiment is **not** the published ESC-50 five-fold benchmark. ESC-50 assigns one main category per source clip; other sounds in the clip were not exhaustively labeled by this project. Neither the 527 output width nor the synthetic training mixtures establish recognition of all 527 classes or real-world multi-label reliability.

## Measured results

| Test task and model | Clips | Micro F1 | Macro F1 | Mean AP | Top-1 among trained classes |
|---|---:|---:|---:|---:|---:|
| Isolated mapped ESC-50, custom CNN | 383 | 0.4137 | 0.4114 | 0.4962 | 194/383 = 0.5065 |
| Isolated mapped ESC-50, Random Forest | 383 | 0.3215 | 0.3473 | 0.3781 | Not measured |
| Held-out synthetic mixtures, deployed CNN | 150 | 0.1670 | See mixture report | 0.2983 | Not a single-label task |

The CNN exceeded the declared feature baseline on the isolated-clip micro F1 and mAP measures. Its much poorer synthetic-mixture result is a substantive limitation for the project's selective-audio goal. The original source-group bootstrap gives a conditional 95% percentile interval of **0.453–0.565** for top-1 and **0.371–0.457** for micro F1; these are not real-world or model-seed guarantees. Per-class support is small (3–13 positive test clips). No class was promoted to validated recognition.

Two additional **from-scratch random-initialization runs** used the same grouped split, architecture and training settings. They measure sensitivity to random seed; they were not used to select a replacement checkpoint.

| Seed | Held-out micro F1 | Mean AP | Top-1 among 47 trained classes |
|---:|---:|---:|---:|
| 42, deployed | 0.4137 | 0.4962 | 0.5065 |
| 43 | 0.4464 | 0.4843 | 0.4151 |
| 44 | 0.4221 | 0.5049 | 0.4569 |

The three-seed ranges are micro F1 **0.414–0.446**, mAP **0.484–0.505**, and top-1 **0.415–0.507**. A three-run range is descriptive, not a confidence interval. The deployed seed-42 checkpoint has the strongest top-1 result; the alternative seeds trade off other metrics, so the no-degradation rule leaves it installed.

An all-527-class exact-match score is undefined because 480 outputs lack observed ESC-50 labels. Hamming loss and per-class confusion counts in the raw reports are computed only where labels are observed. The baseline's subset exact-match field should not be presented as a full-vocabulary comparison.

The deployed checkpoint remains `models/esc50_custom_cnn.pt` (SHA-256 `a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`). Pooling and prior correction reduced top-choice accuracy. A separate team-checkpoint fine-tune improved aggregate measures but reduced F1 for 10 classes; it was not installed under the no-degradation requirement. Full methods, thresholds, per-class confusion counts, losses, latency, baseline metrics, bootstrap interval, improvement review and failures are in `reports/esc50/`.

The near-silence guard rejects digital and near-silent audio at normalized RMS below 0.0001. The audit found no ESC-50 source clips below that level. A white-noise stress recording can still be mislabeled as a research candidate, so there is no validated unknown-sound detector. One user-supplied 30.336-second microphone recording with reported overlapping speech, music and train noise was tested separately: the first app-equivalent window returned no detection, the Train score stayed below threshold in all 15 diagnostic windows, and three windows falsely flagged Laughter. Speech and music are outside the 47 trained classes. See `docs/MICROPHONE_VALIDATION.md`. The browser widget on the intended demo device has not yet been exercised.

## Interface and research artifacts

- `docs/SAANVI_ARCHITECTURE.md`: editable pipeline and team-boundary diagram.
- `data/schemas/sound_context.schema.json` and `src/quantasound/contracts.py`: versioned prediction and audio-packet contracts.
- `docs/RAYNA_CLASSIFIER_HANDOFF.md` and `reports/esc50/rayna_demo_prediction.json`: real checkpoint output and usage for Rayna.
- `tests/fixtures/manifest.json` with generated WAVs: two-source DSP fixture with exact stems and correlated reference. Its tones have no semantic class label.
- `reports/esc50/loss_curves.png`, `per_class_ap.png`, and `saanvi_result_summary.png`: figures derived from the saved run.
- `reports/esc50/per_class_results.csv`: editable 47-row table joining isolated CNN, Random Forest and held-out synthetic-mixture class metrics with explicit unvalidated status.
- `reports/esc50/failure_examples.json`, `heldout_mixture_metrics.json`, `edge_case_review.json`, `group_bootstrap.json` and `repeated_seed_metrics.json`: detailed analysis for Ayantika.
- `docs/CLASSIFICATION_ACCEPTANCE.md`: prospective rules for future class validation and claims.
- `requirements-lock-win-py312.txt` and `docs/ENVIRONMENT.md`: Windows/Python 3.12 version snapshot and reproduction commands.

## What Ayantika should report

Use the grouped-split protocol, training settings, actual support counts, baseline comparison and both isolated and synthetic-mixture results. Cite ESC-50 and state the noncommercial data terms. The per-class errors and small supports belong in the limitations section; the 527 registry is an aspirational label vocabulary, not model coverage. Distinguish Saanvi's classifier from Rayna's processing and Trisha's QAOA simulation. Do not describe classifier scores as separated waveforms, cancellation measurements, calibrated confidence, universal recognition or physical ANC.

## Team integration boundary

Rayna receives the original `AudioPacket` separately from the `SoundContext` JSON. The JSON contains actual class names, stable IDs, independent uncalibrated scores for all 47 trained classes, thresholded research candidates, input rate, model and taxonomy versions. `automatic_control_allowed` remains false. Trisha can consume the same versioned scores as context. The shared app shell has explicit sections for their future real outputs. End-to-end processing, preference, quantum and live-device acceptance require their branches and a demo device; those results are not claimed here.

## Saanvi checklist status

| Planned deliverable | Independent status |
|---|---|
| Broad taxonomy, mappings, licenses, split and leakage audit | Implemented and verified; 47 ESC-50-trained classes, 527 registry entries |
| Preprocessing, synthetic mixture builder, stems and held-out manifests | Implemented and verified |
| Custom CNN, training logs, checkpoint, class order and thresholds | Implemented and verified from random initialization |
| Prediction API, single/multi-source evaluation, silence handling and performance report | Implemented; mixture weakness and unknown-sound limit disclosed |
| Environmental Intelligence page, shared shell and environment snapshot | Implemented and smoke-tested |
| Architecture, methods, results tables, failures and figures for Ayantika | Delivered in this branch |
| External microphone sample and physical demo evidence | One supplied overlapping recording evaluated, with missed train and false candidates; broader labeled samples and browser/device exercise remain |
| Rayna/Trisha combined application acceptance | Requires their branches and real module outputs |
