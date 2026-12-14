# Train, Siren, and Screaming recognition experiment

This experiment teaches a separate three-output, multi-label sound classifier.
Its scope is sound detection only. It does not perform denoising, source
separation, ANC, or automatic audio processing.

## Training data and boundaries

The three user-supplied MP3s are decoded locally and cut into overlapping
four-second training windows: 7 Train, 3 Siren, and 2 Screaming. All windows
from one original file share one source group and stay in training. Their
filenames and user context supply weak positive labels; unreviewed other
sounds are not treated as confirmed negatives. The original files and decoded
windows are excluded from Git. The files need to be present in the user's
Downloads folder, or provided through `--audio-dir` when preparing data.

Additional independent recordings come from FSD50K and ESC-50. Public FSD50K
source clips retain their official train, validation, and evaluation splits;
the selected FSD50K clips have recorded CC0 or CC BY source terms. Every
Freesound source ID also used by ESC-50 is excluded from the FSD50K selection.
The ESC-50 source-group split is unchanged. The dataset audit records 1,317
FSD50K clips, 1,880 ESC-50 source clips, and 12 user training windows. Public
FSD50K held-out test support is 99 Train, 43 Siren, and 107 Screaming clips.
The FSD50K development labels may be incomplete, and its clip-level labels do
not guarantee an event is present in every four-second crop.

## Measured result

The CNN stopped after 12 epochs and selected epoch 8 by validation mean
average precision. The Random Forest baseline was also trained from scratch.
For an experimental detector, validation favored Random Forest for Train,
CNN for Siren, and the higher-precision Random Forest for Screaming. The
Screaming threshold was tightened after diagnostic review to require at least
0.90 precision and 0.70 recall on validation; this selection is exploratory.

| Held-out FSD50K class | Current app F1 | Selected F1 | Selected precision | Selected recall |
| --- | ---: | ---: | ---: | ---: |
| Train | 0.020 | 0.319 | 0.950 | 0.192 |
| Siren | 0.416 | 0.514 | 0.613 | 0.442 |
| Screaming | Untrained | 0.689 | 0.871 | 0.570 |

On the small held-out ESC-50 test, Train F1 rose from 0.222 to 0.286 and
Siren from 0.421 to 0.571. These comparisons use exactly the same test files
for the current and selected models. The three supplied training files are
detected in all their windows after training, but this is a fit check. On two
earlier user recordings kept out of training, Siren was marked in 5/6 windows
of the keyboard/music/siren recording, while Train was missed in all 13
windows of the speech/music/train recording. The real-mixture Train failure
blocks app integration. See `reports/three_sound/composite_assessment.json`.

The per-class routing and threshold were explored after inspecting held-out
results, so a new independent test set is needed before claiming the combined
detector is validated for release. Scores are not calibrated probabilities;
this is a three-class research candidate, not broad sound recognition.
The Environmental Intelligence page shows its evidence in separate columns
within the whole-recording mixed-sound scan; the original app predictions and
Rayna handoff still use the unchanged 47-class checkpoint.

## Model and decision

`scripts/train_three_sound_detector.py` trains the repository's custom CNN
from random weights with the same 16 kHz log-Mel frontend used by the existing
classifier. It uses independent sigmoid outputs, observed-label masking,
source-weighted sampling, and validation-selected thresholds. No weights,
embeddings, or inference service are imported from the internet.
`scripts/train_three_sound_rf.py` also trains a separate Random Forest baseline
from the same log-Mel inputs and split; its saved model is experimental.

`scripts/compare_three_sound_candidate.py` runs the deployed model and this
candidate on exactly the same held-out FSD50K and ESC-50 files. Train and Siren
must not lose F1 on either test subset. Screaming must have at least 0.80
precision and 0.50 recall on held-out FSD50K evaluation examples. The three
user files are training sources; detecting them afterward is a fit check, not
an accuracy measurement. A candidate that fails the external-mixture check
remains experimental and does not replace or supplement the app checkpoint.

Run from the repository root:

```powershell
python -m scripts.prepare_three_sound_experiment
python -m scripts.verify_three_sound_experiment
python -m scripts.train_three_sound_detector
python -m scripts.compare_three_sound_candidate
python -m scripts.train_three_sound_rf
python -m scripts.evaluate_three_sound_composite "PATH_TO_NEW_AUDIO.mp3"
```

To test newly retrained local weights before copying them into
`models/experimental/`, pass
`--cnn artifacts/three_sound_detector/three_sound_cnn.pt` and
`--rf artifacts/three_sound_rf/models.joblib` to the scan command.

The public dataset source is [FSD50K](https://zenodo.org/records/4060432).
The raw training audio stays under ignored `data/raw/`. The experimental
weights are versioned under `models/experimental/` so this separate detector
can run without retraining; the deployed `models/esc50_custom_cnn.pt` is
unchanged. The user training files cannot be redistributed from this repo.
