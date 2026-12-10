# QuantaSound — AI Personalized Noise Cancellation

QuantaSound is a research prototype combining broad multi-label environmental sound recognition, personalized adaptive audio processing, and a simulated QAOA configuration optimizer. This repository is being implemented in three Saanvi work blocks: (1) taxonomy and dataset foundation, (2) custom model and training/evaluation pipeline, and (3) inference, integration, and Environmental Intelligence interface.

## Model built from scratch

The classification model will be designed and implemented by the project team in PyTorch, initialized with random weights, and trained on licensed/available audio data. **No pretrained model, pretrained weights, model API, imported embeddings, or internet-hosted inference is used as the project classifier.** Publicly available datasets and label metadata may be used as training/evaluation data after license and provenance review; this is distinct from importing a pretrained model. The AudioSet taxonomy files in `data/taxonomy/` define labels only.

The aspirational label vocabulary uses all 527 AudioSet annotated classes. That is a taxonomy goal, not a claim that all classes are already trainable or recognized. `quantasound_taxonomy.csv` marks every class unvalidated. Promoting recognition, source-separation, or cancellation capability requires separate evidence. QuantaSound will report its practical validated subset and will not claim universal recognition.

## Current block: data and taxonomy foundation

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

```powershell
python -m pip install -r requirements.txt
python scripts/build_taxonomy.py
python -m src.quantasound.train --manifest data/manifests/recordings.jsonl --epochs 20
streamlit run app.py
```

The custom CNN, STFT/log-Mel frontend, random initialization, training loop, and inference are implemented in this repository. There is no pretrained model loader or model download. The initial model creates 527 output logits to match the registry; classes with insufficient labels require masked/curated data before their metrics can support recognition claims. Missing weak labels must not be treated as reliable negatives. This initial trainer uses fully observed multilabel targets, so curate a fully labeled practical subset (or extend the loss to honor observed-label masks) before training on incomplete weak-label corpora.

The app intentionally shows no predictions until a locally trained checkpoint exists. Checkpoints and raw datasets are excluded from Git; preserve the run report, training config, and source manifest with experiment artifacts.
