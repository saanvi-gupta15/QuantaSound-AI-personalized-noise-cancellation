# Further horn learning attempt on the existing focused model

**Decision: keep the original checkpoint in the app.** I continued the same 11-output QuantaSound CNN; I did not create a new architecture or train on `QS50-011`–`QS50-020`. This second experiment updated the existing final convolution block and classifier while freezing the first three blocks. It used the existing uploader-grouped **train** split (28 weakly tagged Horn positives); the existing **validation** split selected the epoch. The ten user-labeled Horn files were checked only after the trial was fixed, and remain exposed diagnostic data. All original checkpoints and thresholds are unchanged.

## Development-data decision

The run used a fixed four-epoch plan, 640 source-train examples sampled per epoch, extra Horn-positive sampling and masked loss. The selected trained epoch was epoch 4. It raised validation Horn recall but increased false detections too much:

| Focused model, saved 0.50 Horn threshold | Horn TP / 8 | Horn FP / 246 known negatives | Horn precision | Horn recall | Horn F1 | Overall macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original checkpoint | 2 | 0 | 1.000 | 0.250 | **0.400** | **0.492** |
| Final-block trial | 7 | 33 | 0.175 | 0.875 | **0.292** | 0.454 |

The trial's known-negative Horn false-positive rate is **33/246 = 13.4%**. It misses the predeclared validation gate (improved Horn F1, false-positive rate at most 10%, and no material overall regression). Falling training loss and higher recall alone do not make it a better model. The run took **103 seconds** on CPU and peaked near **537 MB process RAM**. Its checkpoint SHA-256 is `b07170d95334d35f48111c9b0d5dd8e9d1d0427fedd85e72539760a7b80e9b73` and is marked **rejected / not deployed**.

## Diagnostic recheck on the ten Horn recordings

All ten valid 16 kHz mono WAVs processed successfully. The original focused profile detected Vehicle horn in **1/10**. The final-block trial detected it in **5/10** at the unchanged 0.50 threshold. The previous Horn-output-only trial detected **2/10** but also failed validation. The broad profile remains unchanged at **2/10**.

| ID | User label subtype | Original focused Horn score | Final-block trial Horn score | Trial detects Horn? |
| --- | --- | ---: | ---: | --- |
| `QS50-011` | single honk | 0.1245 | 0.3026 | No |
| `QS50-012` | short car horn | 0.1416 | 0.3656 | No |
| `QS50-013` | multiple honk | 0.4330 | 0.9648 | **Yes** |
| `QS50-014` | motorcycle horn | 0.1298 | 0.49999 | No |
| `QS50-015` | auto rickshaw hornn | 0.3483 | 0.8539 | **Yes** |
| `QS50-016` | multiple car horn | 0.3952 | 0.9384 | **Yes** |
| `QS50-017` | long car horn | 0.5493 | 0.9513 | **Yes** |
| `QS50-018` | distant car horn | 0.2470 | 0.3530 | No |
| `QS50-019` | bus horn | 0.2468 | 0.9433 | **Yes** |
| `QS50-020` | truck horn | 0.1028 | 0.3161 | No |

This is evidence that the existing network **can be made more sensitive** to some of these sounds, but the validation false positives show why the trial is unsuitable for integration. The ten diagnostic files must not select a threshold or training epoch. The candidate also changes other classifier outputs, so its 5/10 Horn count cannot be judged alone. In the ten Horn clips it produced 32 additional class-recording detections versus 34 for the original, but other class absences were not verified; these are not confirmed false-positive counts.

## Practical conclusion

The current bottleneck is sound evidence, not a missing CNN architecture: the 28 Horn-positive development crops are weakly tagged, with only eight Horn-positive validation clips. Additional training on that small set mostly trades misses for false alarms. Stereo downmixing reduces total signal level in some of these files, especially the motorcycle and truck clips, but that observation does not establish that downmixing caused the misses; preprocessing was not changed. To pursue reliable Horn recognition **without training on the ten QS50 files**, obtain new, source-disjoint Horn training recordings with exact audible event times and verified negative examples, then use a separate reviewed validation cohort for model selection. The 10 QS50 files can remain a diagnostic recheck, not an untouched final test.

**Reproducibility files:** `FOCUSED_HORN_LASTBLOCK_EXPERIMENT_SCRIPT.py`, `FOCUSED_HORN_LASTBLOCK_TRAINING_REPORT.json`, `FOCUSED_HORN_LASTBLOCK_REJECTED_TRIAL.pt`, `QS50_HORN_LASTBLOCK_TRIAL_COMPARISON.csv` and `QS50_HORN_LASTBLOCK_TRIAL_COMPARISON.json`. None replaces the service's focused checkpoint.
