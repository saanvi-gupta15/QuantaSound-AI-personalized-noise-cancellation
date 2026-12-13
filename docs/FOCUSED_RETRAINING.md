# Focused retraining after microphone failures

The deployed ESC-50 checkpoint is weak on overlapping microphone recordings. It has no trained Music or Speech output, and the held-out ESC-50 test contains only 3 Train and 9 Computer keyboard positives. Retraining on the same isolated ESC-50 clips cannot supply the missing labels or establish natural-mixture performance.

This separate experiment adds 781 selected [FSD50K](https://zenodo.org/records/4060432) source clips: 532 development-train, 93 development-validation, and 156 uploader-disjoint evaluation clips. It uses six AudioSet IDs already in the registry: Music, Speech, Computer keyboard, Siren, Train and Cat. Every selected clip has a recorded CC0 or CC BY license, uploader, source URL, original hash and converted-audio hash in `data/manifests/fsd50k_focus.jsonl`. The preparation excludes every Freesound source ID in the ESC-50 manifest. Its deterministic selection and counts are in `reports/focused_training/fsd50k_selection.json`. The raw recordings remain outside Git.

For each FSD50K clip, the script converts audio to 16 kHz mono and selects up to four seconds using maximum waveform RMS. This retains more of a prominent event than always taking the opening. Clip-level weak labels still do not guarantee the chosen crop contains every named event. The development labels may be incomplete; only the six focus classes are treated as observed for these examples. ESC-50 examples keep their original 47-class observed mask. The combined training manifest retains the original ESC-50 split, adds the FSD50K official split, and includes 80 train-only FSD50K mixtures; 80 validation and 80 test mixtures are generated separately for diagnostic overlap evaluation. All source stems stay under ignored `data/generated/`.

The candidate uses the repository's own randomly initialized four-block CNN with 527 output positions. Only 49 classes have positive training examples across these datasets. Training uses per-example masked binary cross-entropy, a capped positive-class weight, source-balanced sampling, Adam and validation-selected model weights. The script saves an on-disk state after each epoch for interruption recovery. No pretrained weights, embeddings or hosted model inference are used. The user's microphone samples are kept outside training and are external diagnostic cases.

The candidate is saved under ignored `artifacts/focused_candidate/`. `scripts/compare_focused_candidate.py` compares it to the deployed model on the original isolated ESC-50 test clips and the selected FSD50K evaluation clips. Replacing the deployed checkpoint requires no regression in ESC-50 micro F1, mean AP, top-choice accuracy or supported per-class F1, plus usable new Music and Speech results. Any user-recording improvement is descriptive because the clips have no event timestamps and were inspected before this experiment.

## First full-replacement attempt

The 12-epoch candidate improved on the selected FSD50K evaluation subset (micro F1 **0.612**, mean AP **0.664**) and on held-out synthetic FSD50K mixtures for four shared classes (micro F1 **0.525** versus the original model's **0.324**). It failed to preserve ESC-50 performance: isolated-clip micro F1 fell from **0.414** to **0.252**, mean AP from **0.496** to **0.345**, and top-choice accuracy from **50.7%** to **11.0%**. F1 decreased for 34 supported ESC-50 classes. The full replacement is **rejected** and the deployed checkpoint is unchanged. See `reports/focused_training/candidate_comparison.json` and `heldout_mixture_comparison.json`.

On the external recordings, it flagged Train and Siren but missed the reported keyboard and most Music; it also generated unrelated labels. These are qualitative checks of two user-described recordings, not a measured accuracy rate. Their raw audio and detailed reports stay outside Git. A separate six-output detector was also trained from random initialization. It reached **0.490** micro F1 on the selected FSD50K test subset and **0.370** micro F1 across the four observed focus classes on ESC-50 test clips. It missed Music, Speech and Train throughout the first user recording and missed keyboard and Music in the second. Its held-out keyboard and train F1 regressed against the original classifier, so it also remains undeployed.

To test whether the missing sounds are specifically caused by overlap, `scripts/build_targeted_mixtures.py` creates 420 more split-safe, peak-limited mixtures using two recipes: Speech + Music + Train and Computer keyboard + Music + Siren. It keeps exact source stems, gains and SNRs; 300 mixtures are for training, 60 validation and 60 test. Each original source stays in its preassigned FSD50K split. The corresponding model experiment is `scripts/train_targeted_mix_detector.py`. The user's recordings are not used as training sources.

## Targeted-mixture result and release decision

The 14-epoch six-output run selected epoch 13 by validation mean average precision. Its held-out synthetic-mixture micro F1 was **0.805** and mean average precision **0.937**, but isolated FSD50K test micro F1 was only **0.412** and mean average precision **0.519**. Its four observed ESC-50 classes reached micro F1 **0.239** and mean average precision **0.341**. The synthetic score does not establish natural-recording accuracy: it shares the training recipes and source dataset, though the source clips are split-disjoint.

On the first user recording after its opening four seconds, the candidate marked Speech in 13/13 windows and Music in 9/13, but Train in **0/13**. On the second, it marked Music and Siren in 5/6 windows each and Computer keyboard in 1/6. These window counts are diagnostic detections, not accuracy, because the recordings have no reviewed event timestamps. The candidate also regressed on held-out Computer keyboard, Siren, and Train against the deployed classifier; FSD50K test Music precision was **0.339** and Speech precision **0.383**. It fails the release gates and is **not integrated or deployed**. Its checkpoint remains under ignored `artifacts/targeted_mix_detector/`; the original 47-class checkpoint and Rayna API remain unchanged. See `reports/focused_training/targeted_mix_result.json` for the exact scores and gate decision.

The FSD50K development annotations are weak and the selected four-second crop may miss a labeled event. These limits, the small rare-class counts, and the mismatch between public clips and the demo microphone likely contribute to the failures. More copies of the two diagnostic recordings or a lower threshold would not provide an independent accuracy check. The next supervised experiment needs new, session-separated demo-device recordings with start/end times for the audible sounds and reviewed negatives; follow `docs/REAL_MICROPHONE_DATA_GUIDE.md`. Additional public clips can broaden training, but device recordings are still needed for validation.

Run from the repository root:

```powershell
python -m scripts.prepare_fsd50k_focus
python -m scripts.build_focused_experiment
python -m scripts.train_focused_candidate --epochs 12 --batch-size 16 --seed 2026
python -m scripts.compare_focused_candidate
python -m scripts.evaluate_focused_mixtures
python -m scripts.train_six_sound_detector --epochs 14 --batch-size 16 --seed 2030
python -m scripts.build_targeted_mixtures
python -m scripts.verify_targeted_mixtures
python -m scripts.train_targeted_mix_detector
```

The dataset citation is Fonseca et al., “FSD50K: An Open Dataset of Human-Labeled Sound Events,” IEEE/ACM TASLP 30 (2022), DOI [10.1109/TASLP.2021.3133208](https://doi.org/10.1109/TASLP.2021.3133208). FSD50K is a curated CC BY dataset whose clips retain their own Freesound licenses; the [official record](https://zenodo.org/records/4060432) explains those terms. This experiment uses a small selected subset, so its results must not be described as a full FSD50K benchmark or universal sound recognition.
