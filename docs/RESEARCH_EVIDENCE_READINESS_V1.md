# Research evidence and readiness log, 22 December 2026

## Artifact authority

The deployed 527-output checkpoint is `models/esc50_custom_cnn.pt`, SHA-256
`a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`.
Its ignored Checkpoint 1 capture is
`artifacts/stage3/checkpoint1_baseline_outputs.json`, SHA-256
`4ff678f259a122f2dd582a9d89a290de088a0a67817e904a1d2cfffad61aebd6`.
The separate 11-output checkpoint is
`models/experimental/eleven_class_cnn.pt`, SHA-256
`cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38`.
The source training artifact in `artifacts/eleven_class_uploader_grouped_v1/`
has the same hash. The exploratory retuned threshold checkpoint remains
separate. The Random Forest comparator's **report** is
`artifacts/eleven_class_uploader_grouped_v1/random_forest_baseline.json`;
its fitted estimator was not saved. The historical 47-trained-output results
are from the 527-head deployed checkpoint; do not describe a separate
47-output checkpoint. All original manifests, audio and commits remain.

## Supported findings and limits

- The 11-output CNN was randomly initialized and trained on local ESC-50 and
  FSD50K candidates, with a global uploader-disjoint split. Its reported test
  micro F1 is 0.466, macro F1 0.397 and mAP 0.486 on **dataset-tag candidate
  labels**. These are preliminary weak-label results, not verified acoustic
  truth. The same-split Random Forest report gives micro F1 0.423.
- Vehicle horn has four tagged test positives across three uploaders, zero
  true positives, four false negatives and five false positives. Its AP is
  0.024. A threshold of 0.5 did not rescue it. Engine has only six tagged
  positives, with two true positives and 16 false positives. Rare-class
  estimates are unstable.
- A synthetic-tone integration fixture triggers Music, Siren, Screaming,
  Speech, Train and Vehicle horn candidates. The fixture has no semantic sound
  labels. It demonstrates open-set false-positive risk, not classifier
  coverage. No calibrated probabilities or reliable unknown detector exist.
- FSD50K weak tags may not be audible in the exact four-second crop. ESC-50's
  five-second main category may not occupy the first four seconds, and other
  target sounds can coexist. The annotation manifest contains 3,197 exact
  crops; zero have independent human reviews or adjudicated truth.
- Class imbalance, weak label quality and domain shift are plausible causes
  of errors. They require verified examples and controlled ablations to
  separate; no cause has been experimentally established. Threshold retuning
  after viewing test results remains exploratory.

## Required next experiments

1. Complete two blind reviews and third-person adjudication of all 3,197
   existing crops. Calculate agreement, mask uncertain states, and freeze a
   versioned retrospective ground-truth manifest. Evaluate the frozen 11-output
   checkpoint without changing its weights or thresholds. Reproduce a feature
   baseline on the same reviewed records and masks.
2. Collect and adjudicate the 110 new-session real recordings under
   `REAL_COLLECTION_PROTOCOL_V1.md`. Freeze the untouched set and evaluate
   once, reporting per-class support, errors, uncertainty and single/overlap/
   quiet/unfamiliar subsets. This is necessary for a real-world claim.
3. After reliable labels exist, compare custom CNN, independently implemented
   random-init CRNN, and lightweight random-init Transformer on the same
   source/session-disjoint training and validation splits, matched feature
   pipeline and CPU budget. Select architecture on validation only, then use
   a fresh test. No pretrained weights or embeddings.
4. For calibration, fit any mapping only on validation data and check
   reliability by class. Measure performance by recording device, environment,
   source count and loudness. Investigate Vehicle horn with reviewed false
   positives/negatives before changing its threshold or data recipe.

## Other component readiness

Source separation needs reviewed, acoustically isolated Siren and Music stems,
aligned mixtures, source-disjoint splits and SI-SDR/listening evaluation.
The available candidate stems have no isolation verification. Personalization
needs consented preference decisions and held-out user/session evaluation.
Rayna's ANC or adaptive filtering needs controlled references, measured
alignment, desired-signal preservation and separate residual metrics. A
classification score supplies none of these. Trisha's optimizer needs a
versioned objective and measured candidate configurations. These components
remain separate from sound recognition.

## Human and team tasks still open

- Two listeners and a third adjudicator must review the 3,197 crops. The
  append-only history is empty; no labels were fabricated.
- Collectors must make the 110 recordings, fill the session/device/consent log,
  and keep the new evaluation set untouched. No planned slot is a recording.
- Rayna and Trisha must explicitly accept or revise the v1 interface and
  fixture. No acceptance is recorded.
- Ayantika can draft methods from the frozen protocol and preliminary results,
  while labeling all weak-data numbers as preliminary. A publication or patent
  claim of reliable recognition requires the new experiments above. Novelty
  and patentability have not been established by these model metrics.

## Existing-system continuation

The `broad` and `focused` checkpoints are now accessed through the same
`src.quantasound.service` API and Streamlit recognition flow. No checkpoint
was retrained or replaced. The broad checkpoint's new post hoc synthetic
mixture breakdown is 0.222 micro F1 on 63 two-source, 0.145 on 41 three-source,
and 0.131 on 46 four-source test clips. This is the same previously inspected
mixture set, so it is descriptive rather than a new independent result. The
log-Mel frontend was optimized without changing its fixture tensor, and the
silence guard now matches the exact four-second model input. The updated
Rayna/Trisha context keeps stable class IDs and explicit model provenance.
Calibration, new threshold selection and class promotion remain blocked on
reviewed validation and independent real-mixture labels.
