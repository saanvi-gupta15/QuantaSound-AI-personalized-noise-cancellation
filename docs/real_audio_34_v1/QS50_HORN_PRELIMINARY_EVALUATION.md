# QS50 Vehicle horn preliminary inference, both existing profiles

**Status:** diagnostic inference on ten user-labeled Vehicle horn recordings, `QS50-011`–`QS50-020`. The user's filenames provide horn-type descriptions; the trained output tested here is the shared AudioSet class `/m/0912c9` (`Vehicle horn, car horn, honking`). Neither model is claimed to recognize the individual horn subtypes. The files have now been **exposed to model results**, so they cannot later be called untouched final-test examples. No model, threshold, checkpoint, split or historical result changed.

## Method and exports

- Input: the staged 16 kHz mono PCM16 analysis WAVs. Each WAV SHA-256 was verified against the private append-only intake history before inference. Originals and WAVs were not edited.
- Existing `scan_sound_context` service: 4-second windows at 2-second steps plus the final end-aligned window. A class is detected for a recording if any window reaches that profile's saved threshold. The CSV gives all 47 broad or 11 focused trained class peak scores, thresholds and detections; the JSON also keeps every window score and detection. Scores are uncalibrated sigmoid research scores.
- Model loading took 167.8 ms broad and 118.9 ms focused, separately from per-recording processing. Processing time includes WAV read and full-clip scan; each is a single run, not a repeated speed benchmark.

## Vehicle horn detection

| Recording | User-supplied type | Broad: detected; peak / threshold | Focused: detected; peak / threshold | Processing broad / focused |
| --- | --- | --- | --- | ---: |
| `QS50-011` | single honk | **No**; 0.0240 / 0.10 | **No**; 0.1245 / 0.50 | 387.9 / 138.7 ms |
| `QS50-012` | short car horn | **No**; 0.0213 / 0.10 | **No**; 0.1416 / 0.50 | 140.3 / 136.8 ms |
| `QS50-013` | multiple honk | **No**; 0.0938 / 0.10 | **No**; 0.4330 / 0.50 | 134.7 / 132.0 ms |
| `QS50-014` | motorcycle horn | **No**; 0.0126 / 0.10 | **No**; 0.1298 / 0.50 | 137.4 / 135.9 ms |
| `QS50-015` | auto rickshaw hornn | **No**; 0.0568 / 0.10 | **No**; 0.3483 / 0.50 | 136.3 / 132.9 ms |
| `QS50-016` | multiple car horn | Yes; 0.1275 / 0.10 | **No**; 0.3952 / 0.50 | 143.8 / 137.9 ms |
| `QS50-017` | long car horn | Yes; 0.1054 / 0.10 | Yes; 0.5493 / 0.50 | 115.7 / 115.7 ms |
| `QS50-018` | distant car horn | **No**; 0.0197 / 0.10 | **No**; 0.2470 / 0.50 | 142.5 / 131.3 ms |
| `QS50-019` | bus horn | **No**; 0.0106 / 0.10 | **No**; 0.2468 / 0.50 | 144.6 / 140.2 ms |
| `QS50-020` | truck horn | **No**; 0.0303 / 0.10 | **No**; 0.1028 / 0.50 | 170.7 / 162.0 ms |

**Broad:** 10/10 processed, 0 failures; Vehicle horn detected **2/10** (QS50-016, QS50-017); missed **8/10** (QS50-011, QS50-012, QS50-013, QS50-014, QS50-015, QS50-018, QS50-019, QS50-020). Against the user-supplied positive labels, observed Vehicle horn recall is **0.20**. Median processing **141.4 ms** (range 115.7–387.9 ms). 9 additional class-recording detections across 5/10 recordings. Most frequent: Church bell (4), Siren (2), Baby cry, infant cry (1), Cat (1), Chicken, rooster (1).

**Focused:** 10/10 processed, 0 failures; Vehicle horn detected **1/10** (QS50-017); missed **9/10** (QS50-011, QS50-012, QS50-013, QS50-014, QS50-015, QS50-016, QS50-018, QS50-019, QS50-020). Against the user-supplied positive labels, observed Vehicle horn recall is **0.10**. Median processing **136.4 ms** (range 115.7–162.0 ms). 34 additional class-recording detections across 10/10 recordings. Most frequent: Speech (10), Siren (7), Music (6), Train (5), Cat (4), Screaming (2).

## Additional detections and likely confusion

The following are additional model detections relative to the supplied Vehicle horn label. They are **apparent incorrect additions only if that label is exhaustive**; other class absences were not independently verified. In particular, focused Speech on all ten and Siren on seven warrant a sound-level error review. No confirmed false-positive rate is calculated.

| Recording | Broad additional detections | Focused additional detections |
| --- | --- | --- |
| `QS50-011` | None | Speech, Siren, Train, Cat |
| `QS50-012` | None | Speech, Siren |
| `QS50-013` | Church bell | Speech, Music |
| `QS50-014` | None | Speech, Music, Siren |
| `QS50-015` | Church bell | Speech, Music, Train, Cat |
| `QS50-016` | Church bell, Siren | Speech, Music, Siren, Screaming |
| `QS50-017` | Church bell, Siren | Speech, Music, Siren, Train, Cat |
| `QS50-018` | None | Speech, Siren, Train, Cat |
| `QS50-019` | Baby cry, infant cry, Cat, Chicken, rooster | Speech, Music, Siren, Screaming |
| `QS50-020` | None | Speech, Train |

## Interpretation and limits

The existing models perform poorly on this user-labeled horn batch at their frozen thresholds: broad detects the target in only two files and focused in only one. The focused profile often selects Siren or Speech instead of Vehicle horn. These observations justify investigating horn data, label mapping and acoustic conditions later; they do **not** authorize threshold tuning or retraining on these ten recordings. The profiles' scores are not calibrated to each other. **Taxonomy caveat:** AudioSet also has a distinct `Air horn, truck horn` class (`/m/05x_td`), which neither profile trained. `QS50-020` is user-labeled *truck horn*, so its mapping to the trained Vehicle horn class is not settled by its filename alone. The 2/10 and 1/10 figures are detection fractions under the user's ten-item Vehicle horn grouping; a formal per-class recall assessment would need this mapping resolved from the actual audio and a prespecified class rule.

The originals are decodable 48 kHz stereo MP3, 10.056–12.264 seconds, with distinct hashes and no exact hash match in the local manifest search. All ten produced a decoder warning during intake; the WAV copies were valid and inference succeeded. `QS50-011` had a decoded floating-point peak above 1.0 and `QS50-018` was relatively low amplitude; neither observation changes the user label automatically. Capture date, recorder/device, session and privacy metadata remain undocumented. The user's labels are accepted for this diagnostic, but no second independent label record or verified absence mask exists. Thus precision, F1, confirmed additional-detection errors and final-study acceptance cannot be established here.

These ten files are now an **exposed preliminary subgroup**. If the reduced study retains its untouched-final-test rule, it needs separate new Horn recordings for that final stratum. Do not tune either model from these results and then cite this batch as independent test performance.

**Exports:** `QS50_HORN_PRELIMINARY_PREDICTIONS.csv` (580 class rows: 470 broad, 110 focused) and `QS50_HORN_PRELIMINARY_PREDICTIONS.json` (all window scores, thresholds, detections, hashes, model versions and timings).
