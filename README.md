# QuantaSound — AI Personalized Noise Cancellation

QuantaSound is a research prototype combining broad multi-label environmental sound recognition, personalized adaptive audio processing, and a simulated QAOA configuration optimizer. The shared app now connects the three components for a controlled software demonstration. See the [project conclusion and handover](docs/PROJECT_CONCLUSION_AND_HANDOVER_V1.md) for accepted integration scope, measured results, and remaining research evidence requirements.

**Current ML handoff:** see [the integration API and fixture guide](docs/FINAL_ML_INTEGRATION_HANDOVER.md), [the 34-recording diagnostic protocol](docs/REAL_WORLD_34_DIAGNOSTIC_PROTOCOL_V1.md), [results and exports](docs/real_audio_34_v1/README.md), [blind review instructions](docs/REAL_WORLD_34_REVIEW_HANDOFF.md), and [completion status](docs/ML_34_COHORT_COMPLETION_STATUS.md). The earlier 50- and 110-recording plans remain historical. The 34 supplied recordings have already been exposed to model predictions and are not an untouched final test. Raw user audio is local and excluded from Git; the reports and hash roster are shareable without it.

## Model built from scratch

The classification models are implemented in PyTorch, initialized with random weights, and trained on licensed/available audio data. **No pretrained model, pretrained weights, model API, imported embeddings, or internet-hosted inference is used as the project classifier.** Publicly available datasets and label metadata may be used as training/evaluation data after license and provenance review; this is distinct from importing a pretrained model. The AudioSet taxonomy files in `data/taxonomy/` define labels only.

The aspirational label vocabulary uses all 527 AudioSet annotated classes. That is a taxonomy goal, not a claim that all classes are already trainable or recognized. `quantasound_taxonomy.csv` marks every class unvalidated. Promoting recognition, source-separation, or cancellation capability requires separate evidence. QuantaSound will report its practical validated subset and will not claim universal recognition.

## Implemented data and taxonomy foundation

- Official AudioSet class IDs and hierarchy metadata, with a generated 527-row QuantaSound registry.
- Dataset recording-manifest schema with source/group IDs, provenance, license, split, and labels.
- Deterministic source-group splitting to reduce train/test leakage.
- Synthetic mixture utility that retains exact scaled stems and creates controlled SNR mixtures.

### Build the taxonomy

```powershell
python scripts/build_taxonomy.py
```

This reads the checked-in metadata and writes `data/taxonomy/quantasound_taxonomy.csv`. It does not download or instantiate any model.

### Data policy

- Preserve benchmark-provided folds when reproducing a published benchmark.
- For combined/custom data, assign original recordings, speakers, videos, or sessions to splits before making crops or mixtures.
- Keep weak/missing labels distinct from verified negatives.
- Store source stems, gains, delays, and random seeds for synthetic mixtures.
- Audit dataset licenses, attribution, label mappings, and redistribution rights before use.

## Scope boundaries

Sound classification identifies labels in a mixture; it does not separate their waveforms. Selective cancellation requires suitable correlated references or a separately validated source-separation estimate. Recorded-file denoising, live microphone playback, simulated acoustic ANC, and physical ANC are distinct modes and must be labeled accurately. QAOA runs on a simulator and selects processing configurations; it does not process audio samples or establish quantum advantage.

## Team ownership

- **Saanvi:** taxonomy, datasets, custom multi-label classifier, evaluation, and Environmental Intelligence UI.
- **Rayna:** LMS/RLS, source references/separation, adaptive preference learning, and ANC processing.
- **Trisha:** QUBO/QAOA simulation and classical comparison.
- **Niveditha:** quantum formulation and research.
- **Ayantika:** audio/ML/DSP/personalization research and paper coordination.

This Saanvi implementation is on `feature/audio-data-foundation`; teammates should use their own branches and integrate through reviewed handoffs.

## Train the custom model

Install dependencies into a Python 3.11+ environment, prepare the manifest described by `data/manifests/recordings.schema.json`, and place accessible WAV recordings at the manifest paths. Keep original recording/source groups in one split. The trainer requires non-empty train, validation, and test sets; it selects per-class thresholds on validation and reports final metrics on the held-out test split.

### First real-audio run with ESC-50

The initial reproducible run uses the official [ESC-50 dataset](https://github.com/karolpiczak/ESC-50): 2,000 five-second environmental recordings across 50 categories, with five benchmark folds. It is licensed CC BY-NC 3.0; retain its license and attribution, and do not use it for a commercial product without separate rights review. Audio is downloaded locally and is intentionally excluded from Git. The AudioSet 527-class registry remains the output vocabulary, while `data/taxonomy/esc50_audioset_mapping.csv` maps only defensible ESC-50 categories into it. Unmapped categories are excluded. These 47 mapped categories are a starting trained subset, not universal recognition.

From the repository root in PowerShell:

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe -L --fail -o data/raw/esc50-master.zip https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master
Expand-Archive -Path data/raw/esc50-master.zip -DestinationPath data/raw -Force
python scripts/prepare_esc50.py
python scripts/audit_dataset.py --manifest data/manifests/esc50_source_recordings.jsonl --output artifacts/esc50_data_audit.json
python scripts/build_mixtures.py --sources data/manifests/esc50_source_recordings.jsonl --output-dir data/generated/esc50_group_stratified --count-per-split 150 --seed 42
python scripts/build_esc50_experiment_manifest.py
python scripts/verify_esc50_assets.py
python -m src.quantasound.train --manifest data/manifests/esc50_experiment.jsonl --output-dir artifacts/esc50_custom_cnn --epochs 12 --batch-size 16 --seed 42
python -m src.quantasound.baseline --manifest data/manifests/esc50_experiment.jsonl --output artifacts/esc50_random_forest.json --trees 50 --seed 42
python scripts/package_esc50_results.py
```

The preparation script records the benchmark fold but searches a fixed seed range for deterministic, stratified 60/20/20 splits by original Freesound `src_file`, requiring at least 10 training positives and 3 validation/test positives per mapped class. The same source ID occurs in multiple benchmark folds, so splitting by fold alone would leak excerpts of a source; grouping by source ID keeps each source in exactly one split. The script records file hashes and provenance, and marks labels weak: only the mapped ESC-50 label subset is observed; the other AudioSet classes remain unknown. Mixtures are made only from sources in their existing split. Every synthetic mixture stores its exact scaled WAV stems, crop offsets, gains, and SNRs. The experiment manifest uses training mixtures and original clips for training, and clean source-group validation/test recordings for model selection and final evaluation. Keep the downloaded archive's `LICENSE` with the local dataset.

### What recordings the project needs

For environmental recognition, use real WAV recordings with source identity, recording/device and environment metadata, and one or more reviewed sound-event labels. Include varied examples of traffic, horns/engines, fans and HVAC, household appliances, construction, speech, alarms, animals, weather, and quiet/background conditions. Include both isolated events and overlapping mixtures, with the component labels and approximate relative levels known. Diversity across distances, rooms, microphones, and signal-to-noise ratios matters more than simply collecting many near-duplicates. Keep originals and related segments from the same source in one split. Record the source URL, license, attribution, sample rate, channels, duration, and any label uncertainty.

For a future live or physical ANC study, collect synchronized playback/reference-microphone recordings and the desired/undesired signal or user preference labels at the device's native rate. Short environmental classification clips alone do not train an adaptive controller, prove live denoising, source separation, or physical acoustic cancellation.

```powershell
python -m pip install -r requirements.txt
python scripts/build_taxonomy.py
python scripts/audit_dataset.py --manifest data/manifests/recordings.jsonl
python scripts/build_mixtures.py --sources data/manifests/source_recordings.jsonl --output-dir data/generated
python -m src.quantasound.train --manifest data/manifests/recordings.jsonl --epochs 20
python -m src.quantasound.baseline --manifest data/manifests/recordings.jsonl
streamlit run app.py
```

The custom CNN, STFT/log-Mel frontend, random initialization, training loop, and inference are implemented in this repository. There is no pretrained model loader or model download. The model creates 527 output logits to match the registry. Manifest rows must identify labels as `complete` or `weak`; weak rows list `observed_labels`. Training loss and evaluation metrics mask unobserved classes, and missing weak labels are never treated as negatives. Classes with no held-out support remain unvalidated.

The tracked research checkpoint is `models/esc50_custom_cnn.pt`, produced from random initialization on the mapped ESC-50 data. Raw recordings, generated mixtures, and stems are excluded from Git. The app loads this checkpoint and displays research candidates for trained classes; the registry has no validated recognition claims yet.

A separate, randomly initialized **11-output** candidate was trained on locally available ESC-50 and focused FSD50K audio after assigning Freesound uploaders globally to splits. Run details, per-class results, label assumptions, and the decision to keep it experimental are in `docs/ELEVEN_CLASS_CANDIDATE_REPORT.md`. Research checkpoint copies are under `models/experimental/`; full training outputs remain ignored under `artifacts/eleven_class_uploader_grouped_v1/`. The Environmental Intelligence page offers an **Analyze with 11-sound candidate** action and both validation threshold versions. The installed 527-output model remains unchanged.

The first held-out source-group experiment measured **micro F1 0.4137** and **mean average precision 0.4962** for the custom CNN across 47 mapped classes. The 50-tree-per-class Random Forest baseline measured 0.3215 and 0.3781 on the same split and observed-label mask. See `docs/SAANVI_DATA_TRAINING_HANDOFF.md` and `reports/esc50/` for the protocol, per-class metrics, plots, failures, and limitations. These are research results on a small single-category dataset, not open-world or ANC performance.

The dataset audit writes class-level positive/observed and distinct source-group counts per split, identifies coverage gaps and missing files, and estimates model/storage needs before training. The trainer exports validation and test metrics, per-class 2×2 confusion counts, latency and CUDA memory where available, the best optimizer/model checkpoint, and a loss-curve plot. Audio recording is available through the browser microphone when a trained checkpoint is installed.

The Random Forest baseline uses mean, standard deviation, and 10th/90th percentile summaries of the same custom log-Mel features. It fits one binary forest per class using only rows where that class is observed, so its validation and held-out metrics use the same split and weak-label mask as the CNN. Report per-class support with aggregate metrics; do not treat unobserved classes as negatives.

## Classifier handoff to Rayna

`predict_for_processing(audio, sample_rate, audio_id=None)` in `src/quantasound/inference.py` returns a JSON-ready context with `noise_type`, `confidence`, full trained-class `probabilities`, a multi-label `detections` list, stable class IDs, and capability/status flags. It uses the unchanged deployed ESC-50 checkpoint. Scores are uncalibrated research candidates and do not assert that cancellation is available. See [Rayna's classifier handoff](docs/RAYNA_CLASSIFIER_HANDOFF.md) and the actual [demo JSON](reports/esc50/rayna_demo_prediction.json).

```powershell
python -m scripts.predict_for_rayna data/raw/ESC-50-master/audio/1-13572-A-46.wav --audio-id scene_001 --output artifacts/scene_001_prediction.json
```

Zero-retraining pooling and class-prior adjustments were evaluated with the validation split; the small held-out F1 increase came with lower top-choice accuracy, so they were not deployed. A separate fine-tune of the team's own checkpoint improved aggregate held-out results but reduced F1 for 10 classes; the original checkpoint remains installed per the no-degradation requirement. Both experiments are exploratory because this test split has already been inspected. Reproduce the comparisons with `python -m scripts.evaluate_esc50_postprocessing` and `python -m scripts.finetune_esc50`; see `reports/esc50/improvement_review.json` for the decision.

## Independent completion checks

The shared app shell offers taxonomy search, a validated in-memory `AudioPacket`, original audio playback, waveform and spectrogram, all trained-class scores, and a downloadable classification-only report. Personalized ANC Studio routes to Rayna's offline adaptive processor; Quantum Lab routes to Trisha's simulator when its listed Qiskit dependencies are available. Controlled Integration Demo joins one synthetic fixture through SoundContext, the recorded QAOA configuration choice, and ANC processing with an aligned oracle reference. It does not use classifier scores to choose an ANC filter or establish real-world cancellation. A near-silence guard suppresses hallucinated labels on input with normalized RMS below 0.0001; the audit found no ESC-50 source clip below that level. White-noise stress audio can still receive a research-candidate label, so the app makes no open-set recognition claim.

The held-out synthetic-mixture evaluation is separate from the isolated-clip benchmark. It uses the existing checkpoint and fixed thresholds on mixtures constructed only from their assigned source-group split, with source stems saved locally. The resulting poor overlap performance is disclosed in `reports/esc50/heldout_mixture_metrics.json`; it is not a source-separation or ANC score. Source-group bootstrap intervals and repeated-seed results are recorded separately under `reports/esc50/`. The editable `per_class_results.csv` and `saanvi_result_summary.png` are generated from saved metrics.

The microphone failures prompted separate, from-scratch training experiments using a license-tracked [FSD50K](https://zenodo.org/records/4060432) selection for Music, Speech, computer keyboard, Siren, Train and Cat. A targeted run also trained on 420 source-disjoint synthetic mixtures. It reached 0.805 micro F1 on held-out synthetic mixtures but only 0.412 on selected FSD50K isolated test clips and missed Train throughout the first supplied microphone recording. The candidate failed the no-regression gate and is not deployed. See the [method, exact results, and reproduction commands](docs/FOCUSED_RETRAINING.md). Improving and validating the requested real-device sound recognition needs new, event-labeled, session-separated [microphone recordings](docs/REAL_MICROPHONE_DATA_GUIDE.md).

An additional [three-sound recognition experiment](docs/THREE_SOUND_RECOGNITION.md) trains from scratch on Train, Siren, and Screaming using three supplied MP3s plus source-separated public data. The experimental detector can scan a new WAV, MP3, MP4, or M4A file with `python -m scripts.evaluate_three_sound_composite PATH_TO_AUDIO`. Its weights are in `models/experimental/`; it is separate from the app classifier because it still misses Train in a real overlapping recording. The three supplied MP3s are training examples, so detecting those files afterward is not an accuracy test.

To try [one mixed recording across the whole clip](docs/FULL_CLIP_MIXED_AUDIO.md), upload it on the Environmental Intelligence page and click **Analyze whole audio**. The page shows multi-label candidates by time window and lets you enter the sounds actually audible to see which were flagged, missed, or unsupported. It scans 48 distinct trained classes in the current installation, including the three-sound experimental detector; Music and Speech remain untrained.

One user-supplied 30.336-second microphone recording with reported overlapping talking, background music and a moving train was tested with the unchanged checkpoint. The app-equivalent first four seconds returned no detection. A diagnostic scan of all 15 overlapping four-second windows missed `Train` throughout and falsely marked `Laughter` in three windows. Speech and music have no trained output in this checkpoint. This is one failure example, not a real-world accuracy estimate; see [the microphone validation note](docs/MICROPHONE_VALIDATION.md). To run the same local check on your own WAV, MP3, MP4 or M4A file, use `python -m scripts.evaluate_microphone_audio PATH_TO_AUDIO --expected 'human description'`. MP3/MP4/M4A decoding needs optional `imageio-ffmpeg`. Keep recordings and generated reports in ignored `artifacts/` rather than committing them.

Use `requirements-lock-win-py312.txt` and [the environment note](docs/ENVIRONMENT.md) to reproduce this Windows/Python 3.12 setup. The [architecture and module boundaries](docs/SAANVI_ARCHITECTURE.md), [Rayna's schema](data/schemas/sound_context.schema.json), and [final research handoff](docs/SAANVI_FINAL_HANDOFF.md) are versioned alongside the code.

```powershell
python -m scripts.evaluate_edge_cases
python -m scripts.evaluate_esc50_mixtures
python -m scripts.bootstrap_esc50
python -m scripts.repeat_seed_esc50
python -m scripts.export_per_class_results
python -m scripts.plot_saanvi_summary
python -m scripts.make_integration_fixture
python -m scripts.verify_saanvi_release
$env:PYTHONPATH='src;.'
python -m unittest discover -s tests
streamlit run app.py
```


## Human ground truth and research validation

The exact-crop review workflow is documented in
[`docs/GROUND_TRUTH_EVALUATION_PROTOCOL_V1.md`](docs/GROUND_TRUTH_EVALUATION_PROTOCOL_V1.md).
Its tracked review manifest covers 3,197 recordings; independent annotations
and adjudications are stored in ignored local history. Run
`python -m scripts.ground_truth_workflow status` to inspect progress, then use
the Streamlit **Crop Review** page for listening. The 110-recording collection
plan is in [`docs/REAL_COLLECTION_PROTOCOL_V1.md`](docs/REAL_COLLECTION_PROTOCOL_V1.md).
For a faster first pass, the [50-recording free-text pilot](docs/PILOT_50_ANNOTATION.md)
uses the same append-only history. Run `python -m scripts.ground_truth_workflow pilot-init`,
then `python -m streamlit run app.py` and choose **50-Recording Pilot**.
The [22-label clarification step](docs/PILOT_50_CLARIFICATION.md) uses the same
pilot page and a separate append-only decision history.
The research evidence and remaining human tasks are recorded in
[`docs/RESEARCH_EVIDENCE_READINESS_V1.md`](docs/RESEARCH_EVIDENCE_READINESS_V1.md).
No crop or new-session recording is currently human-adjudicated.

The current two-profile recognition API and demonstration commands are in docs/ML_SYSTEM_CONTINUATION.md.
