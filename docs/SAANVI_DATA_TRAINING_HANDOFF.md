# Saanvi: data and training handoff

Public recordings are valid input for a model trained from random initialization. No pretrained classifier, weights or embeddings were used.

## Data and method

Official ESC-50 contains 2,000 five-second clips across 50 categories. This experiment maps 47 categories into the AudioSet registry and excludes 120 clips from three categories without a suitable mapping. Dataset license: CC BY-NC 3.0; preserve individual attribution in `reports/esc50/ESC50_LICENSE.txt`.

There are 1,880 source clips: 1,122 train, 375 validation and 383 test. A deterministic grouped split (seed 458 selected using label balance only) keeps original Freesound source IDs together. This differs from the published ESC-50 five-fold benchmark. At least three positive clips per class appear in each holdout, but some supports are very small. Source grouping does not guarantee disjoint uploaders, devices or environments.

Training adds 150 two-to-four-source synthetic mixtures. All mixture sources come from training groups. Exact scaled stems, source ordering, crop starts, gains and SNRs are retained locally. Additional validation/test mixtures were kept out of checkpoint selection and evaluated later as a separate diagnostic: test micro F1 0.1670 and mAP 0.2983. This reveals weak performance on synthetic overlap.

The custom four-block CNN has 527 outputs; only 47 have positive training evidence. Log-Mel preprocessing, random initialization and masked BCE are implemented locally. Missing labels outside the mapped subset are ignored. Within ESC-50's mapped categories, the assigned category supplies a benchmark target and the others are treated as benchmark negatives. This is an explicit single-category dataset assumption, not exhaustive human verification that secondary events are absent.

Training: seed 42, Adam learning rate 0.001, batch size 16, up to 12 epochs, validation-loss early stopping. Actual epochs: 12. Thresholds are selected on validation data only. The 50-tree-per-class Random Forest uses the same split and observed-label mask.

## Measured held-out results

| Model | Micro F1 | Macro F1 | Mean AP |
|---|---:|---:|---:|
| Custom CNN | 0.4137 | 0.4114 | 0.4962 |
| Random Forest | 0.3215 | 0.3473 | 0.3781 |

Scores are for this source-group split and mapped category task. They are not published ESC-50 classification accuracy, open-world accuracy or ANC performance. CNN exact-match is undefined over the incomplete 527-class labels; the baseline subset exact-match field is explicitly limited to observed classes.

## Verification and artifacts

The current automated suite passes, and all 2,030 experiment-manifest rows passed JSON Schema validation. Source hashes matched; no source-group leakage or cross-split mixtures were detected. Saved stems reconstruct mixtures exactly; maximum recorded SNR discrepancy was below 0.000001 dB. The standalone controlled-reference fixture also reconstructs exactly.

- `reports/esc50/cnn_metrics.json`: configuration, hashes, losses, validation/test metrics, per-class confusion counts and timing.
- `reports/esc50/random_forest_metrics.json`: comparison metrics using the same observations.
- `reports/esc50/loss_curves.png` and `per_class_ap.png`: plots.
- `reports/esc50/failure_examples.json`: reproducible failure recording IDs, targets and predictions.
- `reports/esc50/recognition_review.json`: recognition claim review.
- `data/manifests/esc50_source_recordings.jsonl` and `esc50_experiment.jsonl`: source and experiment inputs.
- Tracked research checkpoint: `models/esc50_custom_cnn.pt`; raw audio, mixtures and stems are excluded from Git. Reproduce training with README commands.

## Handoffs and remaining evidence

Ayantika can use these artifacts for the data/method/results sections and failure analysis. Rayna can use the saved mixture stems as controlled references for her DSP experiments, and the classifier interface for sound scores. Trisha can consume classifier outputs and configuration metadata for her optimizer simulation.

No classes are promoted to validated recognition from this small-dataset experiment. The app displays research candidates for trained classes only. Additional random-seed runs and a source-group bootstrap now measure experimental variability; they do not substitute for independent real multi-label soundscapes and an external microphone evaluation. A live microphone/device check requires the actual demo setup. Dataset expansion is deferred; ESC-50 remains the selected research dataset.

These results establish a real data/training/evaluation pipeline for Saanvi. They do not establish universal recognition, source separation, live denoising, physical ANC, adaptive preference learning or quantum advantage. Those remain distinct integration and validation responsibilities.
