# Focused-model synthetic-overlap training trial

This is an ML-only experiment on the existing 11-output QuantaSound CNN. The
deployed 527-output checkpoint, both active focused checkpoints, inference API,
ANC, QAOA, app and historical reports are unchanged. No supplied 34-file
diagnostic recording was used for training, validation or threshold selection.

## Data and leakage audit

The active focused model was trained on the existing 3,197-row
`eleven_class_uploader_grouped_v1.jsonl` split: 2,236 train, 437 validation,
524 test. Its 11-class labels are **weak candidate labels**. ESC-50 supplies
benchmark main categories and nominal benchmark negatives, not crop-reviewed
absence. FSD50K supplies clip tags on selected crops; missing tags remain
unknown. There are no independently verified exact-crop positives or negatives
in this split. The rare train positives include 28 Vehicle horn, 26 Engine,
31 Rain and 30 Vacuum cleaner source rows.

The previously generated mixtures use earlier split definitions. Matching
their component recording IDs to the current focused manifest (normalizing the
older FSD50K ID suffix) found current-split conflicts in:

| Existing mixture collection | Rows | Rows with a component in a different current split |
| --- | ---: | ---: |
| ESC-50 | 450 | 393 |
| ESC-50 group-stratified | 450 | 399 |
| Focus triplets | 420 | 282 |
| FSD50K focus mixtures | 240 | 201 |

These older mixture files were **not used** for this training or comparison.
The historical broad-profile ESC-50 isolated micro F1 ~0.414 and 150-mixture
micro F1 ~0.167 remain separate experiments; they cannot be compared directly
to this 11-output focused-model trial. A prior avg/max-pooling plus waveform
mixup validation trial failed its horn and aggregate validation gate, so this
trial keeps the existing average-pooling architecture.

## Controlled change

The existing `scripts/build_mixtures.py` can now sample labeled classes
uniformly, reject mixtures that repeat a source ID or uploader/session group,
and apply one common peak-safe gain to the mixture and every stem. Its old
default sampling and peak behavior remain available. Two fixed recipes use
seeds 731 and 947, 4-second 16 kHz mono audio, SNRs from -3 to +9 dB,
and exactly two or three different component source groups. Each recording
stores component IDs, groups, crop offsets, gains, SNRs and aligned stems.

The local, Git-ignored combined manifest contains 2,396 train, 597 validation
and 684 test rows. Each split has 80 two-source and 80 three-source mixtures
in addition to its original isolated recordings. The preparation script
checks that every component belongs to the same frozen split, component
sources/groups are distinct, positive and observed-label masks are propagated
correctly, all WAVs have the expected format, and each mixture equals the
sum of its stems. Synthetic unions of weak tags do **not** prove that all
tagged sounds are audible in the selected four-second crops.

The existing four-block 11-output CNN is initialized from the preserved
validation-retuned focused checkpoint (`472019f1ffb4e4c3561b71460501a960d46735c4cb5d02288b04877fa9e140d2`).
Only its ML trainer gains an optional initial-checkpoint argument and a
training-mixture sampling multiplier. The trial uses masked BCE, training-only
class weights capped at 8, the existing balanced sampler, a mixture multiplier
of 4, Adam at learning rate 0.0001, batch size 16, seed 2026, at most six
CPU epochs, and validation-loss checkpoint selection. Per-class thresholds
come only from combined validation. Candidate weights and threshold metadata
are saved separately under `artifacts/ml_mixture_v1/finetune/`.

## Evaluation rules

`scripts/evaluate_focused_mixture_trial.py` compares the active focused model,
the mixture-fine-tuned weights at **frozen active thresholds**, and the same
fine-tuned weights at validation-selected thresholds. Each uses identical
isolated, two-source and three-source examples, observed-label masks and
class order. It saves every class score, threshold, detected class, missed
tagged class and extra detection on an observed negative. Unknown class
decisions are never counted as negatives. Test data are not used for training
or threshold selection.

These are synthetic weak-label diagnostics. Mixtures reuse source clips within
each split; rows are not fully independent samples. The original focused test
sources and historical metrics were already inspected, so this is an
**exploratory same-split comparison**, not a new untouched real-world test.
The 34 supplied microphone recordings remain excluded from training and tuning
and cannot become independent test evidence after prior diagnostic exposure.

## Reproduction (local source audio required)

Use the recorded CPU Python environment from the repository root. Generated
audio, feature caches and training logs remain outside Git.

```powershell
$env:PYTHONPATH='src;.'
python -m scripts.build_mixtures --sources data/manifests/eleven_class_uploader_grouped_v1.jsonl --output-dir data/generated/ml_mixture_v1/two_source --count-per-split 80 --min-sources 2 --max-sources 2 --snr-min-db -3 --snr-max-db 9 --seed 731 --sampling balanced_class --peak-safe
python -m scripts.build_mixtures --sources data/manifests/eleven_class_uploader_grouped_v1.jsonl --output-dir data/generated/ml_mixture_v1/three_source --count-per-split 80 --min-sources 3 --max-sources 3 --snr-min-db -3 --snr-max-db 9 --seed 947 --sampling balanced_class --peak-safe
python -m scripts.prepare_focused_mixture_training
python -m src.quantasound.train --manifest data/generated/ml_mixture_v1/combined_manifest.jsonl --taxonomy data/taxonomy/eleven_class_taxonomy_v1.csv --output-dir artifacts/ml_mixture_v1/finetune --feature-cache-dir artifacts/ml_mixture_v1/feature_cache --epochs 6 --batch-size 16 --learning-rate 0.0001 --seed 2026 --max-pos-weight 8 --balanced-sampling --mixture-sampling-weight 4 --cache-features --init-checkpoint models/experimental/eleven_class_cnn_validation_retuned.pt --skip-test-evaluation
python -m scripts.evaluate_focused_mixture_trial --split validation
```

The validation command generates comparison JSON and per-recording JSONL
under `reports/ml_mixture_v1/`. These fine-tunes failed the validation gate,
so their synthetic test mixtures were not inspected for model selection.

## Validation decision and later diagnostic trials

The six-epoch mixture-heavy fine-tune was **rejected**. It increased tagged
synthetic-mixture micro F1 but failed the original 437-recording isolated
validation gate. Numbers below use each trial's validation-selected thresholds
and the same isolated/two-source/three-source validation examples:

| Profile/trial | Isolated micro F1 | Isolated macro F1 | Vehicle horn F1 | Isolated known-negative FP | Two-source micro F1 | Three-source micro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Active focused | 0.545 | 0.564 | 0.400 | 209 | 0.283 | 0.168 |
| Mixture-heavy fine-tune | 0.395 | 0.379 | 0.208 | 577 | 0.722 | 0.771 |
| Low-dose fine-tune | 0.379 | 0.375 | 0.167 | 607 | 0.703 | 0.661 |
| Batch-normalization-frozen fine-tune | 0.351 | 0.335 | 0.169 | 763 | 0.768 | 0.771 |

The much higher mixture F1 is dominated by increased detections on sparse,
weakly observed labels and comes with a severe isolated false-positive cost.
In the low-dose trial, only 24/80 two-source and 4/80 three-source validation
mixtures had every tagged class detected, despite high micro F1. The
batch-normalization trial improved its isolated micro F1 to only 0.532 after
**separate isolated-validation threshold retuning**, still below the active
model's 0.545; macro F1 was 0.543, horn F1 0.364 and known-negative FP 220.
No trial passed the pre-existing gate. No test prediction was used to select
these trials, and none replaced an active model. The experimental checkpoints,
loss logs and threshold reports remain under ignored `artifacts/ml_mixture_v*/`.
The exact per-class scores and errors are under `reports/ml_mixture_v*/`.

After these failures, a validation-only weight-interpolation search was
stopped before model selection when the study shifted to temporal and
source-aware training. Its incomplete output is not an evaluated candidate.
See `ML_TEMPORAL_SOURCE_AWARE_EXPERIMENT_V1.md` for the different objective.
