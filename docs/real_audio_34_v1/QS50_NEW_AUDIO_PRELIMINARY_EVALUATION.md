# QS50 new-audio preliminary model diagnostic

This is diagnostic inference on **14 user-labelled files** (11 reported one-microphone simultaneous mixtures, 3 single-sound examples). The user's filenames and subsequent clarification supply the reference labels; “ambulance” means audible **Siren**. These labels are treated as the supplied ground truth for this diagnostic. A second independent review and exact source onset/offset annotations are not documented, so this is **not the frozen final-test evaluation**. Model predictions were opened for these files. The original MP3s and analysis WAVs were preserved separately.

## Processing and model provenance

- **14/14 recordings processed by each profile; 0 processing failures.** All 14 original MP3s decoded. The full-clip service scanned 4-second windows at 2-second steps plus the final end-aligned window. A clip-level detection means at least one window crossed that profile's saved class threshold.
- Broad: 47 trained outputs, checkpoint SHA-256 `a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`.
- Focused: 11 trained outputs, checkpoint SHA-256 `cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38`.
- Scores are **uncalibrated sigmoid scores**, not calibrated probabilities. A displayed `score/threshold` pair is the highest score over windows and the checkpoint's unchanged threshold. Model loading took 46.7 ms broad and 33.8 ms focused in this run. Per-recording inference and WAV-read times are in the CSV and JSON exports; these are diagnostic timings, not a repeated laptop latency benchmark.
- The CSV contains **812 class rows** (14 × [47 broad + 11 focused]), each with its score, threshold and detection. The JSON also preserves every window's scores and detections.

## Reference-label results for every file

`YES` and `NO` indicate whether a supplied label was detected by the relevant profile. `Unsupported` means no trained output for that label; it is not a miss.

| ID | Original filename | Broad: detected? peak/threshold | Focused: detected? peak/threshold |
|---|---|---|---|
| QS50-021 | mixture motor engine + ambulance.mp3.mpeg | Engine: NO 0.012/0.100; Siren: NO 0.028/0.150 | Engine: NO 0.028/0.350; Siren: NO 0.695/0.900 |
| QS50-022 | mixture dog+conversation.mp3.mpeg | Dog: YES 0.259/0.100; Speech: unsupported | Dog: unsupported; Speech: YES 0.983/0.900 |
| QS50-023 | mixture horn + rain.mp3.mpeg | Vehicle horn: NO 0.003/0.100; Rain: NO 0.169/0.300 | Vehicle horn: NO 0.008/0.500; Rain: NO 0.785/0.900 |
| QS50-024 | mixture horn + traffic noise.mp3.mpeg | Vehicle horn: NO 0.017/0.100; Traffic noise: unsupported | Vehicle horn: NO 0.017/0.500; Traffic noise: unsupported |
| QS50-025 | mixture bird chirping+ambulance.mp3.mpeg | Bird vocalization: NO 0.062/0.100; Siren: NO 0.085/0.150 | Bird vocalization: unsupported; Siren: YES 0.964/0.900 |
| QS50-026 | mixture ambulance+ rain.mp3.mpeg | Siren: NO 0.028/0.150; Rain: NO 0.034/0.300 | Siren: NO 0.307/0.900; Rain: NO 0.424/0.900 |
| QS50-027 | mixture ambulance + traffic.mp3.mpeg | Siren: NO 0.075/0.150; Traffic noise: unsupported | Siren: NO 0.313/0.900; Traffic noise: unsupported |
| QS50-028 | mixture horn + talking.mp3.mpeg | Vehicle horn: NO 0.008/0.100; Speech: unsupported | Vehicle horn: NO 0.046/0.500; Speech: YES 0.993/0.900 |
| QS50-029 | mixture ambulance+conversation.mp3.mpeg | Siren: NO 0.136/0.150; Speech: unsupported | Siren: YES 0.990/0.900; Speech: YES 0.979/0.900 |
| QS50-030 | mixture horn+bird chirping.mp3.mpeg | Vehicle horn: NO 0.002/0.100; Bird vocalization: YES 0.107/0.100 | Vehicle horn: NO 0.008/0.500; Bird vocalization: unsupported |
| QS50-031 | mixture motorcycle engine +horn.mp3.mpeg | Engine: NO 0.008/0.100; Vehicle horn: NO 0.008/0.100 | Engine: NO 0.014/0.350; Vehicle horn: NO 0.022/0.500 |
| QS50-DIAG-001 | pressure cooker whistle.mp3.mpeg | Pressure cooker whistle: unsupported | Pressure cooker whistle: unsupported |
| QS50-DIAG-002 | door creaking.mp3.mpeg | Creak: NO 0.021/0.100 | Creak: unsupported |
| QS50-DIAG-003 | keyboard typing.mp3.mpeg | Computer keyboard: YES 0.443/0.200 | Computer keyboard: YES 0.995/0.900 |

## Profile comparison

| Diagnostic count | Broad | Focused |
|---|---:|---:|
| Files successfully processed | 14 | 14 |
| User-listed supported target mentions found | 3/19 | 6/18 |
| Mixtures where both supplied sounds are supported | 6/11 | 6/11 |
| Those mixtures with both targets detected somewhere in clip | 0/6 | 1/6 |
| Those mixtures with both targets detected in the same 4-second window | 0/6 | 1/6 |
| Detections not listed in filename labels | 25 | 21 |

The focused profile jointly detected **Siren and Speech** in QS50-029. The broad profile detected no complete pair among the six mixtures for which it supports both supplied sounds. The five other mixtures per profile include at least one unsupported class. These fractions are descriptive only: this small user-labelled batch lacks independently annotated source timing and verified class absences.

## Category-wise target retrieval

| Profile | User-supplied category | Detected / supported mentions | Missed mentions |
|---|---|---:|---:|
| broad | Bird vocalization | 1/2 | 1 |
| broad | Computer keyboard | 1/1 | 0 |
| broad | Creak | 0/1 | 1 |
| broad | Dog | 1/1 | 0 |
| broad | Engine | 0/2 | 2 |
| broad | Rain | 0/2 | 2 |
| broad | Siren | 0/5 | 5 |
| broad | Vehicle horn | 0/5 | 5 |
| focused | Computer keyboard | 1/1 | 0 |
| focused | Engine | 0/2 | 2 |
| focused | Rain | 0/2 | 2 |
| focused | Siren | 2/5 | 3 |
| focused | Speech | 3/3 | 0 |
| focused | Vehicle horn | 0/5 | 5 |

The vehicle-horn target was **not detected in any of the five new horn mixtures by either profile**. Siren was missed in all five relevant mixtures by broad; focused detected it in QS50-025 and QS50-029 and missed it in QS50-021, QS50-026 and QS50-027. Both profiles detected Computer keyboard in QS50-DIAG-003; broad missed Creak in QS50-DIAG-002. Pressure-cooker whistle is unsupported by both profiles. Traffic noise is an aspirational taxonomy entry but not a trained output of either profile. Broad has no trained Speech output; focused has no Dog, Bird vocalization or Creak output. These do not justify pretending those classes were tested as trained outputs.

## Other model detections to review

The following detections are **unlisted in the filenames**, but cannot be called confirmed false positives because the filenames do not verify absence of every other audible sound. For example, a human may hear contextual sounds not in the short label.

| ID | Profile | Additional detected classes |
|---|---|---|
| QS50-021 | broad | Crow, Frog |
| QS50-021 | focused | Train, Screaming |
| QS50-022 | broad | Laughter, Chicken, rooster |
| QS50-022 | focused | Screaming |
| QS50-023 | broad | Clapping, Toilet flush |
| QS50-023 | focused | Train |
| QS50-024 | broad | Frog |
| QS50-024 | focused | Train, Screaming |
| QS50-025 | broad | Crowing, cock-a-doodle-doo, Frog, Alarm clock |
| QS50-025 | focused | Speech, Screaming |
| QS50-026 | broad | Frog, Toilet flush |
| QS50-026 | focused | — |
| QS50-027 | broad | Frog, Toilet flush |
| QS50-027 | focused | Train |
| QS50-028 | broad | Laughter, Baby cry, infant cry, Cat, Chicken, rooster, Crowing, cock-a-doodle-doo |
| QS50-028 | focused | Siren, Screaming |
| QS50-029 | broad | Laughter, Crowing, cock-a-doodle-doo, Frog |
| QS50-029 | focused | Screaming |
| QS50-030 | broad | Laughter, Frog |
| QS50-030 | focused | Speech, Siren, Screaming |
| QS50-031 | broad | — |
| QS50-031 | focused | Speech, Train, Screaming |
| QS50-DIAG-001 | broad | Bird vocalization, bird call, bird song |
| QS50-DIAG-001 | focused | — |
| QS50-DIAG-002 | broad | — |
| QS50-DIAG-002 | focused | Speech, Train |
| QS50-DIAG-003 | broad | — |
| QS50-DIAG-003 | focused | Music |

## Intake quality and evaluation limits

- All 14 originals are 48 kHz stereo MP3 at a reported 320 kb/s and decode into 16 kHz mono PCM16 WAV analysis copies. Durations span 9.912–17.832 seconds. Every original and derivative has a recorded SHA-256 hash in the private append-only ledger.
- All 14 MP3 decodes reported a missing-header/invalid-packet warning, but completed. 5 decoded signals exceeded absolute amplitude 1.0 before PCM conversion; this may clip in the PCM16 copy and should be checked against untouched recorder exports. It does not invalidate that inference actually ran.
- Original file hashes are distinct within this batch, differ from the first 20 QS50 files, and do not exactly match hashes in the 14 local manifest JSONL files searched. This does not prove distinct acoustic sources or independence from all historical material.
- The 11 mixtures are in private QS50 slots 021–031 as **candidate** recordings. The three audible single-sound examples use `QS50-DIAG-001`–`003` outside the frozen quiet/unsupported slots. They are not quiet recordings.
- Because results were inspected, these 14 files are **exposed preliminary diagnostics** and cannot later be presented as an untouched final cohort. No checkpoint, threshold, split or historical result was changed. No training was performed.

The next scientifically useful step is independent listening with source timestamps, especially for the apparent misses and unlisted detections, then fresh untouched recordings if the reduced protocol's final-test claims are still required. These results support targeted diagnosis; they do not establish class-level precision, F1, unknown-sound rejection or formal two-source success rates.
