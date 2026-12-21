# Eleven-class uploader-grouped candidate, 21 December 2026

## Decision

A new 11-output CNN was trained from random initialization on local ESC-50 and
focused FSD50K audio. It is available in Environmental Intelligence as a
separate **research candidate**. It does not replace the 527-output ESC-50
checkpoint. The candidate improved some aggregate metrics over a feature-based
Random Forest on its own uploader-disjoint split, but its Hamming loss and
exact-match accuracy were worse, and several classes had weak or regressed F1.
No class is promoted to validated recognition.

This is an actual training run, not a proposed architecture. The candidate
checkpoint is `artifacts/eleven_class_uploader_grouped_v1/quantasound_cnn.pt`
(SHA-256 `cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38`,
4,719,463 bytes). The app loads the identical research copy at
`models/experimental/eleven_class_cnn.pt`. The original checkpoint remains
`a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`.

## Data and split

The experiment uses 3,197 local recording files: 1,880 ESC-50 files and 1,317
focused FSD50K crops. It assigns all sources from one case-folded Freesound
uploader to one split across both datasets, then uses 2,236 train, 437
validation, and 524 test recordings. The 1,286 uploader groups and 2,743
source IDs have no cross-split conflicts; all manifest audio paths exist.
Uploaded diagnostic recordings were excluded from all splits.

The label quality is a material limitation. ESC-50's assigned category is
treated as a benchmark positive and other candidate categories as benchmark
negatives, not as human-verified absence. For FSD50K, tagged candidate classes
are weak positives on a selected four-second crop; missing tags remain unknown
and are masked from loss and metrics. Zero exact-crop positives and zero
negatives have been human verified. The support figures below count candidate
tags, not confirmed audible events. Split selection used only source-level
candidate tags to balance groups; no model test outcomes selected the split.

The rare classes have very little independent test evidence: Vehicle horn has
3 positive uploader groups, Engine 2, Rain 4, and Vacuum cleaner 4. These
cannot support dependable class-level recognition claims.

## Training and evaluation

The 11-output CNN uses four convolution blocks (32, 64, 128, 256 channels),
batch normalization, ReLU, max pooling, global pooling, dropout 0.3, and a
linear output layer. Input is 16 kHz mono, four seconds, with 128-band log-Mel
features (`n_fft=1024`, `hop_length=256`). Adam used learning rate 0.001,
batch size 16, seed 2026, capped training-only positive weights of 8, and
training-only balanced sampling. The observed-label mask excludes unknown
FSD50K labels. Twelve CPU epochs were run; epoch 9 had the lowest validation
loss (0.8364) and supplied the checkpoint. Thresholds were tuned per class on
validation only. No pretrained weights, embeddings, hosted inference, or new
dataset downloads were used. The same cached log-Mel features served the CNN
and the 50-tree-per-class Random Forest baseline.

| Held-out metric | CNN | Random Forest |
| --- | ---: | ---: |
| Micro F1 | 0.466 | 0.423 |
| Macro F1 | 0.397 | 0.366 |
| Mean average precision | 0.486 | 0.358 |
| Hamming loss (lower is better) | 0.125 | 0.110 |
| Exact match on fully observed rows | 0.271 | 0.326 |

The CNN's mean model-forward latency was 29.9 ms per cached four-second clip
on CPU. This does not include decoding or feature extraction. A batch-16
forward/backward feasibility check used about 633 MB process RAM; the training
process was observed around 1.7 GB private memory. The checkpoint occupies
about 4.5 MiB. These are local resource observations, not peak guarantees.

| Class | Tagged test support | CNN precision | CNN recall | CNN F1 | RF F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Speech | 32 | 0.266 | 0.531 | 0.354 | 0.296 |
| Music | 20 | 0.209 | 0.900 | 0.340 | 0.283 |
| Siren | 18 | 0.282 | 0.611 | 0.386 | 0.348 |
| Train | 76 | 0.351 | 0.803 | 0.488 | 0.477 |
| Computer keyboard | 26 | 0.414 | 0.923 | 0.571 | 0.353 |
| Cat | 31 | 0.455 | 0.806 | 0.581 | 0.426 |
| Screaming | 43 | 0.468 | 0.837 | 0.600 | 0.673 |
| Vehicle horn | 4 | 0.000 | 0.000 | 0.000 | 0.000 |
| Engine | 6 | 0.111 | 0.333 | 0.167 | 0.222 |
| Rain | 4 | 0.429 | 0.750 | 0.545 | 0.667 |
| Vacuum cleaner | 5 | 1.000 | 0.200 | 0.333 | 0.286 |

Per-class confusion counts, AP, thresholds, loss history, and latency are in
`artifacts/eleven_class_uploader_grouped_v1/training_report.json`. The
same-split baseline is in `random_forest_baseline.json`; the loss plot is
`loss_curves.png`. Hamming loss and exact match apply only to observed labels.
The original 527-output model's historical 0.414 micro F1 used a different
split and cannot be compared directly to this 0.466 result. The original model
was trained on 142 ESC-50 sources that fall in this candidate's new test split.

### Expanded validation thresholds

The original trainer searched thresholds only through 0.90, and seven classes
selected that ceiling. A follow-up expanded the validation-only grid through
0.999 without changing model weights. It improved validation micro F1 from
0.485 to 0.545. The resulting checkpoint is
`quantasound_cnn_validation_retuned.pt` (SHA-256
`472019f1ffb4e4c3561b71460501a960d46735c4cb5d02288b04877fa9e140d2`).
The app loads its identical copy from `models/experimental/`.
Because the first test report had already been inspected, the following test
numbers are **exploratory**, not a new unbiased held-out result:

| Exploratory test metric | Original thresholds | Expanded thresholds |
| --- | ---: | ---: |
| Micro F1 | 0.466 | 0.493 |
| Macro F1 | 0.397 | 0.370 |
| Hamming loss | 0.125 | 0.096 |
| Exact match on fully observed rows | 0.271 | 0.452 |

Speech, Cat, Engine, Rain, and Vacuum cleaner had lower test F1 with expanded
thresholds; Vehicle horn remained at zero. The app lets a researcher try both
threshold versions and labels the expanded version exploratory. A fresh
independent test set is necessary before selecting either for a release.

## Supplied recordings and app behavior

`user_audio_diagnostic.json` scans five existing local recordings or decoded
windows with both the original and candidate checkpoints. The candidate
flagged Train in one supplied train window where the original flagged nothing.
It flagged Screaming, Siren, and Speech together in a filename-suggested
screaming window. In a filename-suggested siren window it flagged Screaming
and Speech but missed Siren. Two prior microphone recordings likewise received
extra labels. Expanded thresholds reduced some extra flags but still missed
Siren in the filename-suggested siren window. These examples show a mixed
outcome, not a clean improvement.
These files lack independent event-presence labels and event times, so the
scans are diagnostic examples, not test accuracy. The app exposes this model
behind **Analyze with 11-sound candidate** and marks every output unvalidated.
Classification does not provide isolated source waveforms or ANC references.

## Reproduction

From the repository root, with the recorded Python environment:

```powershell
python scripts/prepare_eleven_class_experiment.py
python -m src.quantasound.train --manifest data/manifests/eleven_class_uploader_grouped_v1.jsonl --taxonomy data/taxonomy/eleven_class_taxonomy_v1.csv --output-dir artifacts/eleven_class_uploader_grouped_v1 --epochs 12 --batch-size 16 --seed 2026 --max-pos-weight 8 --balanced-sampling --cache-features
python -m src.quantasound.baseline --manifest data/manifests/eleven_class_uploader_grouped_v1.jsonl --taxonomy data/taxonomy/eleven_class_taxonomy_v1.csv --output artifacts/eleven_class_uploader_grouped_v1/random_forest_baseline.json --seed 2026 --trees 50 --cache-dir artifacts/eleven_class_uploader_grouped_v1/feature_cache
python -m scripts.evaluate_eleven_class_candidate
python -m scripts.retune_eleven_class_thresholds
```

The raw audio and feature cache remain local ignored artifacts; research
checkpoint copies are tracked under `models/experimental/`. Review
dataset-specific licenses before redistribution. A future
release claim needs independent real-mixture labels and sufficient class-level
support, especially for the four rare classes.
