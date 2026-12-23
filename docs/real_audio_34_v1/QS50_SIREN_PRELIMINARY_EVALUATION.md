# QS50 Siren preliminary inference, both existing profiles

**Status:** diagnostic inference on the first ten submitted Siren-labeled recordings; not independently verified final-test evidence. The user supplied Siren as ground truth for all ten. These predictions were opened before final-cohort locking, so the ten recordings are now **exposed to model results** and cannot later be described as untouched final-test examples. No model, threshold, split, checkpoint or historical result was changed.

## Method and files

- Input: the existing 16 kHz mono PCM16 analysis WAVs for `QS50-001`–`QS50-010`; analysis SHA-256 was checked against the append-only intake ledger before each scan. Originals and WAVs were not edited.
- Existing `scan_sound_context` service: 4-second windows with 2-second steps and a final end-aligned window. A recording detects a class if **any** window meets that profile's saved class threshold. The CSV stores each class's peak score, threshold and detection; the JSON also stores every window score and detection. Sigmoid scores are **uncalibrated research scores**, not calibrated probabilities.
- The broad checkpoint has 47 trained outputs; the focused checkpoint has 11. Their scores and thresholds were kept separate. Both checkpoint hashes were verified by the existing service before inference.
- Model load time, measured once before file processing: broad **241.0 ms**, focused **86.8 ms**. Per-recording processing times below include WAV reading and full-clip scanning, excluding model load. They are single-run observations, not a repeated latency benchmark.

## Siren detection and processing time

| Recording | Broad: detected; peak / threshold | Focused: detected; peak / threshold | Broad processing | Focused processing |
| --- | --- | --- | ---: | ---: |
| `QS50-001` | Yes; 0.5737 / 0.15 | Yes; 0.9919 / 0.90 | 393.1 ms | 159.2 ms |
| `QS50-002` | Yes; 0.8530 / 0.15 | Yes; 0.9991 / 0.90 | 237.8 ms | 202.8 ms |
| `QS50-003` | Yes; 0.4991 / 0.15 | Yes; 0.9846 / 0.90 | 138.3 ms | 131.7 ms |
| `QS50-004` | Yes; 0.7294 / 0.15 | Yes; 0.9992 / 0.90 | 136.5 ms | 134.1 ms |
| `QS50-005` | Yes; 0.9350 / 0.15 | Yes; 0.9988 / 0.90 | 163.7 ms | 159.6 ms |
| `QS50-006` | **No**; 0.1114 / 0.15 | Yes; 0.9940 / 0.90 | 138.3 ms | 135.7 ms |
| `QS50-007` | Yes; 0.8396 / 0.15 | Yes; 0.9994 / 0.90 | 138.7 ms | 132.6 ms |
| `QS50-008` | **No**; 0.1467 / 0.15 | Yes; 0.9984 / 0.90 | 141.6 ms | 132.6 ms |
| `QS50-009` | **No**; 0.0137 / 0.15 | Yes; 0.9546 / 0.90 | 141.8 ms | 136.3 ms |
| `QS50-010` | Yes; 0.7751 / 0.15 | Yes; 0.9862 / 0.90 | 144.3 ms | 138.2 ms |

**Processed:** 10/10 recordings with both models; **failures:** 0. Broad detected Siren in **7/10** and missed `QS50-006`, `QS50-008`, `QS50-009`. Focused detected Siren in **10/10** and missed none. Against the user's ten positive Siren labels, observed Siren recall is 0.70 broad and 1.00 focused. Precision and F1 are not established by ten positive-only labels with unverified class absences.

**Broad summary:** median processing 141.7 ms (range 136.5–393.1 ms); 19 additional class-recording detections across 10/10 recordings. Most frequent extras: Alarm clock (7), Crowing, cock-a-doodle-doo (4), Cat (2), Crow (2), Frog (2), Baby cry, infant cry (1), Vehicle horn, car horn, honking (1).
**Focused summary:** median processing 136.0 ms (range 131.7–202.8 ms); 29 additional class-recording detections across 10/10 recordings. Most frequent extras: Speech (10), Screaming (9), Music (4), Cat (4), Train (2).

## Additional detections requiring error review

These are **apparent incorrect additions if the user-supplied Siren label is exhaustive**. Their absence was not separately verified, and filenames such as `siren with faint traffic` indicate possible audible context. Therefore the counts below are **not confirmed false-positive counts**. In particular, repeated focused Speech/Screaming and broad Alarm clock detections suggest a class-confusion problem worth blind error review, not an accepted accuracy result.

| Recording | Broad additional detections | Focused additional detections |
| --- | --- | --- |
| `QS50-001` | Crowing, cock-a-doodle-doo, Alarm clock | Speech, Screaming |
| `QS50-002` | Cat, Alarm clock | Speech, Music, Cat, Screaming |
| `QS50-003` | Alarm clock | Speech, Train, Screaming |
| `QS50-004` | Crowing, cock-a-doodle-doo, Alarm clock | Speech, Cat, Screaming |
| `QS50-005` | Baby cry, infant cry, Cat, Crowing, cock-a-doodle-doo, Alarm clock | Speech, Music, Cat, Screaming |
| `QS50-006` | Crowing, cock-a-doodle-doo, Crow, Frog | Speech, Screaming |
| `QS50-007` | Alarm clock | Speech, Music, Screaming |
| `QS50-008` | Frog | Speech, Cat, Screaming |
| `QS50-009` | Crow | Speech, Train |
| `QS50-010` | Vehicle horn, car horn, honking, Alarm clock | Speech, Music, Screaming |

## Interpretation and limits

The focused profile detected all ten user-labeled Sirens, while the broad profile missed three. That is useful diagnostic evidence but does not measure independent real-world performance. The focused profile also reported Speech in all ten and Screaming in nine; the broad profile reported Alarm clock in seven. These should be checked against actual audible content before calling them errors. The two models' scores cannot be averaged or directly compared as calibrated probabilities.

The WAVs came from MP3 originals that each produced a decoder warning during intake. The WAVs were readable and all ten inference calls completed. The supplied Siren labels have no second independent review, no verified absence mask for other classes and no event timing. Thus no independently adjudicated accuracy, false-positive rate, per-class precision, or final-study acceptance is claimed. If the 50-recording study must remain an **untouched** final test, use separate new Siren recordings for its final ten Siren slots; keep these ten as an exposed preliminary diagnostic subgroup. Do not tune thresholds or retrain from these results and then report them as independent test performance.

**Exports:** `QS50_SIREN_PRELIMINARY_PREDICTIONS.csv` (580 class rows: 470 broad, 110 focused) and `QS50_SIREN_PRELIMINARY_PREDICTIONS.json` (all window scores, thresholds, profile metadata, detections and timings).
