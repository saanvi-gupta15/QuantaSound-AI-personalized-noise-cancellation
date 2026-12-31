# QuantaSound overlap recognition: ranked root-cause investigation

**Scope:** the existing focused 11-output CNN and separate ML research heads
on `feature/ml-mixture-recognition-v1`. This investigation is read-only with
respect to models and thresholds. It does not alter ANC, source separation,
QAOA, UI, shared APIs or historical results.

## Same-example comparison completed first

The frozen test comparison used 524 isolated, 80 two-source and 80 three-source
recordings from the existing uploader-grouped test split and new synthetic
recipes. Candidate thresholds were chosen on isolated validation only. No
test result was used for threshold or checkpoint selection. All numbers here
are **exploratory weak-label/synthetic diagnostics**; the original source
test data have historical exposure and are not an untouched real-world study.

| Profile | Isolated micro / macro F1 | Two-source micro / macro F1 | Three-source micro / macro F1 | All weak tags detected, two / three | Isolated Vehicle horn F1 |
| --- | --- | --- | --- | --- | ---: |
| A: active CNN | 0.493 / 0.370 | 0.241 / 0.215 | 0.167 / 0.155 | 3/80 / 0/80 | 0.000 |
| B: source-aware clip head | 0.516 / 0.407 | 0.250 / 0.237 | 0.180 / 0.166 | 4/80 / 0/80 | 0.000 |
| C: isolated temporal head | 0.507 / 0.376 | 0.214 / 0.196 | 0.160 / 0.147 | 3/80 / 0/80 | 0.000 |
| D: source-aware temporal head | 0.502 / 0.386 | 0.298 / 0.260 | 0.186 / 0.166 | 4/80 / 0/80 | 0.000 |

No candidate passed the isolated-validation acceptance gate. The active
checkpoint remains selected. The full per-class precision, recall, F1,
support, known-negative counts and TP/FP/FN/TN are in
`reports/ml_temporal_source_aware_v2/per_class_results.csv`; the exact
class scores, missed tags and thresholds are in the comparison JSON and
per-recording JSONL. See `ML_TEMPORAL_SOURCE_AWARE_EXPERIMENT_V1.md` for
architecture, training and checkpoint hashes.

## Class-wise mixture errors

The active model's largest test misses, counted against **weak source tags**,
are below. Supports are mixture rows, often reusing a source within the same
split; they are not independent confirmed events.

| Weak source class | Two-source misses / tagged positives | Three-source misses / tagged positives |
| --- | ---: | ---: |
| Vehicle horn | 17/17 | 22/22 |
| Speech | 21/22 | 23/24 |
| Screaming | 18/19 | 25/26 |
| Vacuum cleaner | 15/15 | 21/22 |
| Music | 12/14 | 26/27 |
| Rain | 11/13 | 26/28 |
| Engine | 10/14 | 22/24 |

For the active model, all manifest-observed *known-negative* mixture false
positives are Train: 6/10 known-negative Train decisions in the two-source
test subset and 4/4 in the three-source subset. The temporal source-aware
head raises the two-source Train count to 8/10. This is a confusability signal,
but the negative supports are very small. On the isolated test subset,
Vehicle horn and Vacuum cleaner F1 remain zero across the compared heads;
Vehicle horn has only four weak positive original test rows. The detailed
class table is `reports/ml_overlap_root_cause_v1/classwise_mixture_errors.csv`.

An additional detection on an **unknown** class is not a verified false
positive. On the 80 two-/three-source test mixtures, the active model has
23/27 such detections, affecting 21/27 recordings; D has 33/37, affecting
30/36 recordings. These cannot be scored without reviewing those absences.
`unverified_detections.json` keeps the full breakdown.

## Ranked causes and evidence

### 1. Weak labels and missing negative evidence — strongest measurement limit

Every source row used in this study is marked weak. Source IDs, split
assignment, union positives, intersection-of-known-negatives plus positive
label masks, stem alignment and WAV format passed automated checks, but no
source crop or synthetic mixture has independently verified exact-crop
presence, absence or audibility. In the **test** mixture set, 68/80 two-source
and 76/80 three-source rows have *zero known negative class decisions*;
average unknown classes are 7.54 and 7.49 of 11. Validation is similar:
63/80 and 77/80 have no known negative. Consequently, a higher masked
mixture F1 can coexist with many unmeasured extra sounds. This happened in
the rejected mixture-heavy fine-tune: isolated known-negative FP rose from
209 to 577. Source tags are not automatically valid frame labels.

### 2. Acoustic overlap and feature interference — strongest signal-level evidence

On 400 validation stem contributions, median stem-to-mixture RMS is -4.09 dB.
Twenty-four stems are below -10 dB, and 54 dominate fewer than 10% of the
mixture's highest-energy time-frequency bins. For stems whose source tags
include a missed class, median salient-bin dominance is 0.316, versus 0.561
for those whose tags were all detected. This is descriptive and confounded by
class and source identity, but it supports interference. Three inspected
**spectrogram plots** under `reports/ml_overlap_root_cause_v1/` show a missed
Siren–Horn mixture, a missed Horn–Engine–Screaming mixture, and a two-source
case where both weak tags were detected. They expose overlapping low-frequency
energy and intermittent source activity. They cannot prove perceptual
audibility.

A privileged validation-only diagnostic used the **exact aligned source
stems** to create oracle STFT power-ratio masks, reconstructed with mixture
phase, then classified each estimated source with the unchanged active CNN
and max-aggregated scores. On a fixed first-20 two-source plus first-20
three-source validation subset:

| Input to unchanged CNN | Masked micro F1, 40 clips | All weak tags found | Two-source micro F1 | Three-source micro F1 |
| --- | ---: | ---: | ---: | ---: |
| Raw mixture | 0.174 | 1/40 | 0.250 | 0.119 |
| Oracle masked sources | 0.695 | 12/40 | 0.667 | 0.713 |
| Exact clean stems | 0.756 | 15/40 | 0.725 | 0.777 |

The oracle knows the sources and their count and is **not deployable**. The
gain supports investigating a masking front end; it does not show that an
unseen mixture can be separated, nor that the weak tags are true. Even with
exact clean stems, only 15/40 mixtures have all tagged classes detected, so
downstream classifier/data quality also limits performance. The procedure,
per-class counts and every score are in `oracle_mask_summary.json` and
`oracle_mask_details.jsonl`. No learned mask's CPU time, peak RAM, artifacts
or behavior on natural overlaps has been measured. Rayna's ANC and separation
code was not used.

### 3. Threshold and score-domain shift — strong evidence

Saved active thresholds were selected on isolated validation. Median positive
scores fall under overlap: Vehicle horn 0.211 isolated to 0.082 two-source
and 0.060 three-source versus its 0.500 threshold; Music 0.985 to 0.202
and 0.166 versus 0.975; Siren 0.931 to 0.835 and 0.564 versus 0.925.
`validation_class_thresholds.csv` gives all eleven classes, supports,
observed negatives and score medians. Mixture-only F1-optimal thresholds in
that file are **diagnostic**, not saved or adopted; they are distorted by
sparse verified absences.

| Uniform shift to saved thresholds, validation only | Isolated micro F1 | Two-source micro F1 | Three-source micro F1 | Known-negative FP / isolated clip | All weak tags found, two / three |
| ---: | ---: | ---: | ---: | ---: | ---: |
| -0.20 | 0.366 | 0.569 | 0.509 | 1.561 | 15/80 / 3/80 |
| -0.10 | 0.422 | 0.516 | 0.354 | 1.103 | 12/80 / 1/80 |
| 0.00 (saved) | 0.545 | 0.283 | 0.168 | 0.478 | 4/80 / 0/80 |
| +0.05 | 0.332 | 0.092 | 0.008 | 0.112 | 0/80 / 0/80 |

Lowering thresholds is not a reliable fix: it sacrifices isolated precision
and still fails most exact weak-tag sets. The scores are sigmoid research
scores, not calibrated event probabilities. `validation_threshold_tradeoff.png`
and JSON document the full grid. The test split was never used for this sweep.

### 4. Class imbalance and crop uncertainty — strong for rare classes

The focused training manifest has only 28 Vehicle horn, 26 Engine, 31 Rain
and 30 Vacuum cleaner source-tagged train rows, compared with 240 Screaming
and 236 Train. Vehicle horn has 8 weak validation and 4 weak test original
positives. Its validation median score is below its saved threshold even on
isolated clips. In the validation mixture audit, 45/47 Horn-tagged source
contributions are associated with a missed Horn tag; the two detected cases
do not have higher median RMS than the missed cases. Signal level alone does
not explain the Horn failure. No class-level success claim is justified by
these weak, small positive sets.

### 5. Temporal pooling and brief events — plausible, not sufficient

The current CNN reduces 251 input frames to about 15 and averages time. An
energy-based quarter-second activity proxy finds 48/400 validation stems
active for at most one second, including 8/47 Horn-tagged stems. A brief event
can be diluted. However, the tested GRU head retained all 15 encoder time
positions and still failed the isolated-validation gate and exact three-source
detection. No verified frame-level event labels existed, so it learned from
masked clip labels only. Temporal information loss is a contributor, not an
established sole cause.

### 6. Model capacity and synthetic realism — unresolved

The temporal comparison froze the existing convolutional encoder to stay
within CPU/RAM limits and protect the active checkpoint. It does not prove
that a jointly trained temporal encoder would fail. Nor does the oracle
diagnostic prove that a learned mask model would succeed. The present mixtures
are four-second synthetic full overlaps from weakly labeled sources. Partial
overlap, background-noise roles and real-microphone mixtures need reviewed
source intervals first; blindly shortening a weakly tagged crop could make
its supposed positive label absent. The previously inspected 34 microphone
clips are diagnostic, not a new untouched independent test.

## Recommended next experiment — **not implemented here**

1. **Repair evidence first.** Have two independent listeners review a small,
   source-disjoint set of original crops and aligned two-/three-source mixes,
   prioritizing Horn, Siren, Engine, Music and Train. Record event intervals,
   whether each source is actually audible in the four-second mix, verified
   absences and disagreement adjudication. Keep uncertain decisions masked.
   Use training/validation groups for design; reserve newly sourced recordings
   for an untouched final test.
2. **Predeclare a narrow ML-only mask pilot.** If sufficient reviewed,
   source-disjoint stems survive, train a lightweight spectrogram mask front
   end on those aligned pairs while keeping the active classifier frozen.
   Compare raw mixture, learned masks, oracle masks and exact clean stems on
   the same reviewed validation examples. Benchmark CPU time and peak RAM
   before training, then report per-source recall, false alarms, exact-set
   match, reconstruction error and CPU latency. Do not
   claim arbitrary environmental separation or ANC.
3. **Advance only if both sides improve.** Select thresholds on reviewed
   validation only, require the existing isolated micro/macro/Horn and
   known-negative-FP gate, then run one newly untouched, source/session-disjoint
   test. The current 11-class or broad checkpoint remains active until that
   evidence exists.

This order follows the validation-only oracle finding and mask sparsity,
not the exploratory test outcomes. No new model, mask network, checkpoint or
threshold was created in this root-cause investigation.

## Reproduction of the read-only analysis

```powershell
$env:PYTHONPATH='src;.'
python -m scripts.analyze_focused_overlap_failures
python -m scripts.plot_validation_mixture_spectrograms
python -m scripts.analyze_validation_threshold_tradeoff
python -m scripts.oracle_mask_feasibility
```

The commands use the existing local source WAVs, synthetic mixture stems,
tracked test comparison exports and unchanged active checkpoint. They write
only reports under `reports/ml_overlap_root_cause_v1/`.
