# Horn avg/max pooling and waveform mixup: validation trial

**Decision: rejected; do not deploy or use for final-test prediction.** This was
an opt-in, randomly initialized 11-output trial on the unchanged
`eleven_class_uploader_grouped_v1.jsonl` split (2,236 train / 437 validation /
524 test). No pretrained weights, downloads, or 34 diagnostic recordings were
used. The test split was not evaluated for this trial.

## Change and selection

- The existing four convolution blocks fed concatenated adaptive average and
  maximum pooling, making the classifier input 512 rather than 256 units.
  The original average-only checkpoint format remains the default.
- On 50% of training `__getitem__` calls, two distinct training sources were
  mixed at a random primary-to-secondary SNR of 0–6 dB with a shared peak-safe
  scale. Positive labels were unioned; a class was negative only when both
  sources were observed negative; other classes stayed masked.
- The candidate used the previous run's seed 2026, batch size 16, capped
  positive weight 8, balanced sampling, Adam learning rate 0.001, and
  validation-loss epoch selection. Its per-class validation F1 threshold grid
  was 0.15–0.85 in steps of 0.05; ties favored the higher threshold.
- Twelve epochs ran on CPU. Epoch 10 had the best masked validation loss,
  **0.9407**. The requested 0.350 was not reached. The loss curve and full
  reports are in the local, Git-ignored
  `artifacts/horn_avgmax_mixup_trial_v1/` directory.

| Masked validation measure | Active focused profile, validation-retuned | Trial |
| --- | ---: | ---: |
| Vehicle horn F1 | 0.400 | 0.353 |
| Vehicle horn TP / FP / FN | 2 / 0 / 6 | 6 / 20 / 2 |
| Micro F1 | 0.545 | 0.355 |
| Macro F1 | 0.564 | 0.363 |
| Known-negative false positives, all classes | 209 | 765 |
| Hamming loss | 0.092 | 0.262 |

Ten of eleven classes selected the grid's 0.85 ceiling. A **read-only,
validation-only diagnostic** using a wider grid through 0.999 gave horn F1
0.400, micro F1 0.527, macro F1 0.521, and 224 known-negative false
positives. This diagnostic did not save or promote new thresholds. It shows
that the narrow grid explains some false alarms, but widening it alone does
not pass the stipulated gate.

The candidate checkpoint SHA-256 is
`9b1fbcb94c955b938bb4909055f0272ea33d8f93afe4b7f19cbb530eb06496fe`.
It is stored only under ignored `artifacts/`; neither active checkpoint nor
its thresholds changed. The broad and focused active checkpoint hashes remain
`a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`
and `cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38`.

## Interpretation and limits

The specified combination did not improve recognition under the required
validation gate. Continued optimization toward a numerical loss of 0.350 is
not justified by these class-level errors and false positives. The eight horn
positives in validation are weak candidate evidence, not independently
verified audible four-second events. This trial cannot establish real-world
horn or mixture performance.

The Python 3.12 installation used for the first interrupted attempt became
unavailable during the session. The completed run used an existing local
Python 3.12 runtime with an existing PyTorch 2.6 CPU package; no dependency
was installed. The active baseline reports came from their recorded earlier
environment, so a future controlled replication should pin one runtime.

Targeted model/data tests: 16 passed. The broader 54-test suite had two
unrelated Streamlit pilot-history test errors in this fallback environment and
one skip; those errors do not concern the candidate model, dataset mixing, or
threshold sweep. A headless plotting backend was added so future training
runs can save loss curves without a Tcl display.
