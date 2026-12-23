# QS50 horn recheck with the active models

The ten preserved 16 kHz mono analysis WAVs (`QS50-011`–`QS50-020`) were rerun individually through the **active broad and focused QuantaSound checkpoints**. All 20 profile scans succeeded. The input WAV hashes and both frozen checkpoint hashes matched the earlier run. Every class peak score and every detection matched the previous export exactly (maximum absolute score change **0.0**). No model, threshold, preprocessing, split or annotation was changed.

| Recording | User-supplied type | Broad Vehicle horn | Focused Vehicle horn |
| --- | --- | --- | --- |
| `QS50-011` | single honk | No | No |
| `QS50-012` | short car horn | No | No |
| `QS50-013` | multiple honk | No | No |
| `QS50-014` | motorcycle horn | No | No |
| `QS50-015` | auto rickshaw hornn | No | No |
| `QS50-016` | multiple car horn | **Yes** | No |
| `QS50-017` | long car horn | **Yes** | **Yes** |
| `QS50-018` | distant car horn | No | No |
| `QS50-019` | bus horn | No | No |
| `QS50-020` | truck horn | No | No |

**Result:** broad **2/10**, focused **1/10**, unchanged. The rejected final-block training trial previously reached 5/10 on these files, but it is not the active model because its validation false positives rose to 33/246 and its Horn F1 fell. Repeatedly scanning identical files with identical checkpoints cannot make the model learn. These user-labeled files remain an exposed preliminary diagnostic, not an untouched independent test.

`QS50_HORN_ACTIVE_MODEL_RECHECK.csv` records each recording/profile result, saved threshold, score, extra-detection count and timing. `QS50_HORN_ACTIVE_MODEL_RECHECK.json` includes all 47 broad and 11 focused class scores per recording and the exact comparison with the earlier export.
