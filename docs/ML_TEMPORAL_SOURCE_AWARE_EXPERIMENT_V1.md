# Temporal and source-aware multi-label recognition experiment

**Branch:** `feature/ml-mixture-recognition-v1`
**Decision:** retain the active focused CNN. All new heads are separate,
reproducible research trials and are **not** promoted to the app or shared
SoundContext interface. No ANC, QAOA, app, API or navigation code changed.

## Root-cause assessment

The active 11-output CNN converts 4 seconds of 16 kHz mono audio to a
128-band log-Mel image (FFT 1024, hop 256), downsamples 251 input time frames
to about 15 through four convolution/pooling blocks, then globally averages
frequency and time before its class head. A brief horn can occupy only a few
of those final time positions. Pooling can dilute that evidence, but the
ablation below shows that retaining time positions **alone did not fix**
simultaneous recognition.

Training labels are the stronger bottleneck. All 3,197 original focused-split
rows have weak or benchmark labels rather than independently verified
four-second crop labels. Most training examples are isolated. FSD50K missing
tags are correctly masked as unknown, but this leaves sparse known negatives
when two or three source tags are unioned. In the new mixtures, only about
3.4–4.0 of 11 class decisions per clip are observed on average. This lets a
model raise many scores and improve masked mixture F1 while becoming worse on
isolated audio. The prior mixture-heavy fine-tune demonstrated exactly this:
isolated known-negative false positives rose from 209 to 577. Rare Vehicle
horn has 28 tagged train, 8 validation and 4 test original recordings; those
counts are not verified exact-crop support.

The earlier generated mixture collections cannot be safely reused with the
current 11-class split: 393/450 ESC-50, 399/450 grouped ESC-50, 282/420
triplet, and 201/240 FSD50K mixture rows contain at least one component
assigned to a different split in the current manifest. The new recipes use
only the frozen uploader-grouped source assignment.

The active isolated-validation micro/macro F1 are 0.545/0.564. On the new
80 two-source and 80 three-source validation mixtures they fall to
0.283/0.282 and 0.168/0.167. It detects all tagged classes in 4/80 and
0/80 respectively. Thresholds are high for several classes; lowering them
raises mixture recall but also raises isolated false alarms. The sigmoid
scores are not calibrated probabilities.

## Experimental architecture and objective

```mermaid
flowchart LR
  A[4 s mono audio] --> B[Existing 128-band log-Mel]
  B --> C[Active CNN's four frozen convolution blocks]
  C --> D[15 time steps x 256 features]
  D --> E[Active clip head plus trainable correction: B]
  D --> F[BiGRU 64 each direction]
  F --> G[15 x 11 frame logits]
  G --> H[Log-mean-exp over time: C and D clip logits]
  I[Clean source A] --> J[Shared encoder and head]
  K[Clean source B/C] --> J
  L[Aligned mixture] --> J
  J --> M[Masked clean-source and union-label losses: B and D]
```

The original 11-output CNN checkpoint initializes the frozen encoder and
base clip head. The clip-source-aware head (B) learns a zero-initialized
11-class correction. The temporal-isolated head (C) and temporal-source-aware
head (D) add a small bidirectional GRU and frame correction. Clip logits are
log-mean-exp aggregates of 15 frame logits. These frame scores have **no
frame-level ground truth** and must not be reported as validated event times.
All heads start at the active CNN's logits; a unit test checks this.

B and D train on each synthetic mixture and its aligned clean stems, sharing
the same head. Positive union labels and each stem's original labels are
supervised only where observed; absent FSD50K tags stay masked. Original
isolated clips remain in every training step. A loss that anchors isolated
logits to the active model limits drift. C uses isolated examples only.
The first run used anchor weight 1; a second predetermined preservation
trial used weight 4. All heads trained for four CPU epochs with batch size
64 isolated, 16 mixtures, Adam learning rate 0.0003, source-aware mixture
loss weight 0.5, clean-stem loss weight 0.25, and training-only positive
weights capped at 4. No external pretrained model or new dependency was used.

## Mixtures, audibility and splits

The new source-safe recipes contain 80 two-source and 80 three-source
mixtures **per split**. The combined manifest has 2,396 train, 597 validation
and 684 test rows, retaining 2,236/437/524 original isolated rows. Sources
within a mixture have distinct recording and uploader/session IDs and remain
in one split. SNRs vary from -3 to +9 dB; every mixture and stem receives a
common peak-safe scale. Stems, source IDs, offsets, gains, seeds and weak-label
masks are retained. Preparation checks 16 kHz mono, 64,000 samples, exact
stem summation and label-mask propagation.

An energy proxy on 400 training stems found stem-to-mixture RMS ratios from
-13.36 to -0.54 dB, median -4.06 dB. This is **not** perceptual audibility
verification. Some source tags may not correspond to audible events in the
selected crop. These recipes use full four-second overlaps. Partial overlap
and background-noise recipes were investigated but withheld because gating
weakly labeled sources into shorter windows would further undermine exact
label validity without listening review. Synthetic mixtures are not natural
microphone overlaps.

## Controlled validation and exploratory test

The table uses the active validation-selected thresholds for A and thresholds
selected on **isolated validation only** for B/C/D. The same recordings,
class order and observed-label masks are used in each column. The test set
was not used to train or choose thresholds. Its original sources had prior
historical exposure, so the test comparison is exploratory rather than a
new independent real-world benchmark.

| Split and profile | Isolated micro / macro F1 | Two-source micro / macro F1 | Three-source micro / macro F1 | All tagged classes found, two / three | Vehicle horn F1, isolated | Known-negative FP per isolated recording |
| --- | --- | --- | --- | --- | ---: | ---: |
| Validation A: active CNN | 0.545 / 0.564 | 0.283 / 0.282 | 0.168 / 0.167 | 4/80 / 0/80 | 0.400 | 0.478 |
| Validation B: clip source-aware | 0.545 / 0.566 | 0.306 / 0.303 | 0.175 / 0.174 | 4/80 / 0/80 | 0.400 | 0.471 |
| Validation C: temporal isolated | 0.543 / 0.563 | 0.259 / 0.262 | 0.148 / 0.146 | 4/80 / 0/80 | 0.400 | 0.451 |
| Validation D: temporal source-aware | 0.544 / 0.566 | 0.303 / 0.298 | 0.168 / 0.165 | 4/80 / 0/80 | 0.400 | 0.485 |
| Test A: active CNN | 0.493 / 0.370 | 0.241 / 0.215 | 0.167 / 0.155 | 3/80 / 0/80 | 0.000 | 0.485 |
| Test B: clip source-aware | 0.516 / 0.407 | 0.250 / 0.237 | 0.180 / 0.166 | 4/80 / 0/80 | 0.000 | 0.439 |
| Test C: temporal isolated | 0.507 / 0.376 | 0.214 / 0.196 | 0.160 / 0.147 | 3/80 / 0/80 | 0.000 | 0.427 |
| Test D: temporal source-aware | 0.502 / 0.386 | 0.298 / 0.260 | 0.186 / 0.166 | 4/80 / 0/80 | 0.000 | 0.485 |

The gate required strictly higher isolated-validation micro and macro F1,
Vehicle horn F1 above 0.400, and no increase in known-negative false
positives. **No candidate passed:** B's isolated micro/macro improve by only
0.0003/0.0019 and FP fall 209 to 206, while horn remains 0.400 and
all-tagged mixture detection is unchanged. D does not exceed baseline
isolated micro F1 and has 212 versus 209 FP. The exploratory test gains
therefore do not justify a replacement claim.

Threshold sensitivity is material. With frozen active thresholds, B's
validation two-source micro F1 is 0.369 but isolated micro F1 falls to
0.528; isolated-validation tuning restores 0.545 but reduces two-source
micro F1 to 0.306. D moves from 0.345/0.528 to 0.303/0.544 for the same
two-source/isolated measures. This is a real tradeoff, not calibration proof.

Only 12/80 test two-source mixtures and 4/80 test three-source mixtures have
all 11 class decisions observed under the manifest rules. Exact-set match
among those nominally observed rows is 0/12 and 0/4 for A, 1/12 and 0/4 for
B, 0/12 and 0/4 for C, and 1/12 and 0/4 for D. ESC-50 nominal negatives
were not human verified. Do not interpret those tiny subsets as robust exact
recognition. The test Vehicle horn F1 is zero for all four models on isolated,
two-source and three-source subsets; test isolated support is only four weak
positive recordings. Speech, Music, Screaming and Vacuum cleaner are also
frequently missed in overlaps. Full per-class precision, recall, F1, support,
known-negative counts and confusion counts are in
`reports/ml_temporal_source_aware_v2/per_class_results.csv`. Every class score,
missed tagged class and observed-negative false detection is in the split
`*_predictions.jsonl` files; aggregate metrics and thresholds are in
`*_comparison.json`.

## Checkpoints and reproduction

- Active focused parent: `models/experimental/eleven_class_cnn_validation_retuned.pt`,
  SHA-256 `472019f1ffb4e4c3561b71460501a960d46735c4cb5d02288b04877fa9e140d2`.
- Deployed broad parent remains SHA-256
  `a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`.
- Source manifest SHA-256:
  `87a746501006c122690660406dbc52d03e1606165203575839cc656858c4f14c`.
- Combined local mixture manifest SHA-256:
  `a21869da021e0468a54f4437686300563770c8487448a3960fbf55e41e519dcd`.
- Final B/C/D head hashes (anchor weight 4), respectively:
  `6de727b8ed3c53de58f14828f3b8ad9d8051c6886269399ac7c302f95d89c8fb`,
  `56b711b1273a63fac18c10bee0b2c8f8957bb4e7d5e644d25d2320215f4f879b`,
  `2e4cd3328bb7f8109d5622b1c3d7568e18e8aab02263eac600ab2e0ee463408a`.
  Six separate B/C/D research head checkpoints from both anchor trials are
  under `models/experimental/rejected_trials/ml_*_v[12].pt`. They require
  the active focused CNN encoder with the stated parent hash. No active
  checkpoint, model profile or integration schema was replaced.

From the repository root, use an existing environment with the repository's
PyTorch CPU dependencies and local raw ESC-50/FSD50K audio:

```powershell
$env:PYTHONPATH='src;.'
python -m scripts.build_mixtures --sources data/manifests/eleven_class_uploader_grouped_v1.jsonl --output-dir data/generated/ml_mixture_v1/two_source --count-per-split 80 --min-sources 2 --max-sources 2 --snr-min-db -3 --snr-max-db 9 --seed 731 --sampling balanced_class --peak-safe
python -m scripts.build_mixtures --sources data/manifests/eleven_class_uploader_grouped_v1.jsonl --output-dir data/generated/ml_mixture_v1/three_source --count-per-split 80 --min-sources 3 --max-sources 3 --snr-min-db -3 --snr-max-db 9 --seed 947 --sampling balanced_class --peak-safe
python -m scripts.prepare_focused_mixture_training
python -m scripts.temporal_source_aware_experiment train --epochs 4 --anchor-weight 4 --output artifacts/ml_temporal_source_aware_v2 --cache-root artifacts/ml_temporal_source_aware_v1
python -m scripts.temporal_source_aware_experiment evaluate --split validation --output artifacts/ml_temporal_source_aware_v2 --cache-root artifacts/ml_temporal_source_aware_v1 --reports reports/ml_temporal_source_aware_v2
python -m scripts.temporal_source_aware_experiment evaluate --split test --output artifacts/ml_temporal_source_aware_v2 --cache-root artifacts/ml_temporal_source_aware_v1 --reports reports/ml_temporal_source_aware_v2
python -m scripts.export_temporal_per_class
```

For a fresh workspace, run
`python -m scripts.temporal_source_aware_experiment prepare --split train --output artifacts/ml_temporal_source_aware_v1`
and the corresponding `validation` command before the `train` command.
The training command also builds those caches if absent. The test evaluation
requires the validation threshold file and must not be used for further model
selection. Raw audio and feature caches stay outside Git.

**Next evidence requirement:** obtain independently reviewed, source-disjoint
exact-crop and real-overlap labels, including audible source intervals and
verified absences for Horn/Engine and the other weak classes. Then compare
the active checkpoint against a predeclared source-aware model on a newly
untouched test cohort. The current synthetic/weak-label gains do not show a
reliable multi-sound recognizer for publication or automatic control.
