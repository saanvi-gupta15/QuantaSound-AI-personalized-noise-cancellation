# Horn training on the existing focused model: result and decision

**Decision: do not replace the current model.** I continued the existing 11-output QuantaSound CNN by training **only its Vehicle horn output row**. No new architecture or external weights were used. The original focused checkpoint (`cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38`) and broad checkpoint (`a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`) remain unchanged. All other focused output weights and all saved thresholds remained unchanged. The ten QS50 horn recordings were **not** used for training or candidate selection.

## Training and validation

The existing uploader-grouped 11-class manifest and cached log-Mel features supplied the training data. The Horn class had **28 weakly tagged positive train crops from 16 uploader groups**, **1,288 known train negatives**, and **920 masked unknowns**. Validation had **8 positive**, **246 known negative**, and **183 masked unknown** class decisions. No missing weak tag was converted to a negative. The full manifest was parsed for integrity, but test audio, test feature cache and QS50 audio were not used in training or selection. Training ran on CPU, peaking at about **486 MB process RAM** for the completed run.

The focused model's existing feature extractor was frozen. A copy of its Vehicle horn linear output was optimized using masked binary cross-entropy and source-balanced positive weights. Other classifier rows were frozen. Two weighting settings were tried on the same development data: positive weight 32 (no trained epoch beat the original on validation) and a less aggressive positive weight 16 (100 epochs). The weight-16 run was repeated with identical settings after its first run finished training but encountered a report-path error; that failed run's checkpoint was retained, and the completed repeated run supplies the results below. Its best **trained** epoch was epoch 2. The fixed saved Vehicle horn threshold remained **0.50** throughout. Selection used validation F1, then average precision, then fewer false positives; QS50 predictions did not select a candidate.

| Existing validation, Horn class | TP / 8 positives | FP / 246 negatives | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original focused checkpoint | 2 | 0 | 1.000 | 0.250 | **0.400** | 0.371 |
| Best trained weight-16 trial, epoch 2 | 2 | 1 | 0.667 | 0.250 | **0.364** | 0.365 |

Thus the selected trained trial **did not pass** the predeclared validation gate of improved F1 with a class false-positive rate no greater than 10%. Later epochs sometimes found more validation positives but added many false positives (for example epoch 50: 3 TP and 13 FP). Falling training loss alone was not accepted as evidence of better recognition. The rejected trial checkpoint is preserved for reproducibility but **is not deployed or used by the Streamlit app**.

## One diagnostic recheck on the ten user-labeled horn recordings

The ten QS50 files were already exposed to the original model before this experiment. Their before/after results are **diagnostic**, not an independent or untouched test. The new trial was fixed from validation before this recheck. It detected one additional user-labeled horn, `QS50-013` (*multiple honk*), but the count remains low.

| Recording | User-supplied type | Original focused score / detection | Trained trial score / detection |
| --- | --- | --- | --- |
| `QS50-011` | single honk | 0.1245 / No | 0.1499 / No |
| `QS50-012` | short car horn | 0.1416 / No | 0.1740 / No |
| `QS50-013` | multiple honk | 0.4330 / No | 0.5204 / **Yes** |
| `QS50-014` | motorcycle horn | 0.1298 / No | 0.1729 / No |
| `QS50-015` | auto rickshaw hornn | 0.3483 / No | 0.4165 / No |
| `QS50-016` | multiple car horn | 0.3952 / No | 0.4671 / No |
| `QS50-017` | long car horn | 0.5493 / Yes | 0.6316 / Yes |
| `QS50-018` | distant car horn | 0.2470 / No | 0.2851 / No |
| `QS50-019` | bus horn | 0.2468 / No | 0.3263 / No |
| `QS50-020` | truck horn | 0.1028 / No | 0.1229 / No |

At the unchanged 0.50 threshold, the original focused model detected **1/10** and the rejected trial detected **2/10**. The broad model remains at **2/10** and was not trained in this experiment. Every one of the ten trial scans completed, and the maximum change in any **non-Horn** focused peak score was **0.0**. All ten analysis WAV hashes were checked before inference. The saved trial is reproducible at SHA-256 `01c0c0f9171bf7a7b329eda58a857869d0e7ece2a10235b3d4e399e8a134feb8`.

## Interpretation and next step

The ten clips show that the trained head shifted Horn scores upward, but **that is not enough to conclude that it learned a reliable Horn detector**. It failed validation and still missed eight user-labeled recordings. The development set is small and weakly labeled at the exact four-second crop; the eight positive validation clips give little power to select a robust model. `QS50-020` also has a taxonomy mapping caveat because AudioSet has a separate, untrained `Air horn, truck horn` class. These are user-supplied labels without independently verified absence masks for other sounds.

Keep the current checkpoints in the app. The useful next data task is to review exact Horn events in the existing training clips, document subtype and timing, and obtain more source-disjoint Horn examples with a separately reviewed validation set. Only then consider another **incremental** continuation of the same architecture. Do not train on these ten QS50 files and then claim their recheck as independent evidence.

**Artifacts:** `FOCUSED_HORN_HEAD_TRAINING_REPORT.json`, `FOCUSED_HORN_HEAD_EPOCH_HISTORY.json`, `FOCUSED_HORN_HEAD_REJECTED_TRIAL.pt`, `QS50_HORN_TRAINING_TRIAL_COMPARISON.csv`, `QS50_HORN_TRAINING_TRIAL_COMPARISON.json`, and `FOCUSED_HORN_HEAD_TRAINING_SCRIPT.py`. The reproducible training script is committed on `feature/audio-data-foundation` at `75e7f7c`. The append-only private intake history records that the rejected trial's predictions were opened. The current service profile and original model files were not changed.
