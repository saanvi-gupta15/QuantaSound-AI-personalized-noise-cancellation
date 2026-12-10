# Saanvi work: plan-to-branch gap audit

This audit compares section 4 of the QuantaSound implementation plan with `feature/audio-data-foundation`.

## Completed in the branch

| Planned responsibility | Branch evidence | Status |
|---|---|---|
| Broad taxonomy, canonical IDs and parent hierarchy | `data/taxonomy/quantasound_taxonomy.csv`, source files, `scripts/build_taxonomy.py` | Complete for label registry. All 527 labels are intentionally marked aspirational/unvalidated. |
| Dataset manifest and provenance/split fields | `data/manifests/recordings.schema.json`, `src/quantasound/dataset.py` | Complete as schema and loader. Real source recordings/manifests still need to be supplied. |
| Leakage-safe splits and mixed multi-label audio | `src/quantasound/data.py`, `scripts/build_mixtures.py` | Complete as tools; these have not been run on project audio. |
| Custom multi-label CNN, no pretrained weights | `src/quantasound/model.py`, `features.py`, `train.py` | Complete as implementation and synthetic smoke run. The smoke run is not a research result. |
| Weak-label mask and validation thresholds | `dataset.py`, `train.py` | Complete. Unknown labels are ignored by loss/metrics; thresholds are tuned only on validation data. |
| Held-out evaluation and class reports | `train.py` | Complete for masked micro/macro F1, per-class precision/recall/AP/support, mAP, Hamming loss, exact match on fully observed rows, per-class confusion counts, inference latency and CUDA memory. |
| Training record/checkpoint | `train.py` | Complete: best model and optimizer state, class order, feature setup, thresholds, seed, history and loss plot. |
| Random Forest comparison | `src/quantasound/baseline.py` | Complete as an optional baseline. It uses only fully observed rows and requires the CNN comparison to use the same subset/split. |
| Environmental Intelligence page | `app.py`, `inference.py` | Complete: WAV upload/microphone, waveform/spectrogram, confidence display and unvalidated/uncertain candidate separation. No placeholder inference. |
| README and clean technical branch | `README.md`, `feature/audio-data-foundation` | Complete and pushed. |

## Still needs real project inputs or evidence

- Collect or prepare legally usable audio, populate the recording manifest, and check the license/attribution fields against the actual sources.
- Review the dataset audit for class source counts, class balance, label quality, and storage/compute estimates before choosing the practical validated taxonomy.
- Run the mixture generator and inspect examples/stems; ensure each source was assigned to a split before mixing.
- Train on real data, compare with the Random Forest on the same fully observed rows, and report results over multiple seeds where feasible.
- Review held-out per-class evidence and deliberately change `recognition_validated` only for classes that meet the team’s predeclared acceptance criteria. The current 527-label registry has no validated classes.
- Check the application with a real trained checkpoint and microphone/browser permissions on the intended demo machine.
- Ayantika still owns literature review and paper writing; Saanvi must provide her the data, training, result and failure-case artifacts after real experiments.

No measured recognition performance is claimed by this audit. The six/final automated code checks and tiny synthetic trainer smoke run verify program behavior only; they do not establish broad sound recognition accuracy.
