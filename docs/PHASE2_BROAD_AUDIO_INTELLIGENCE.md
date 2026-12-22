# Phase 2: broad audio intelligence foundation

**Status:** implemented research foundation, 22 December 2026. This is separate from the deployed Streamlit inference path. No external account was created, no dataset or pretrained weight was downloaded, no paid service was used, and no long training run was started.

**Frozen asset check, before and after implementation:** `models/esc50_custom_cnn.pt` SHA-256 `a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`; the ignored original-checkout `artifacts/stage3/checkpoint1_baseline_outputs.json` SHA-256 `4ff678f259a122f2dd582a9d89a290de088a0a67817e904a1d2cfffad61aebd6`. The latter is not copied into the feature worktree. Existing Git history and baseline reports are unchanged.

## Executive decision

The current 527-logit checkpoint is an immutable baseline, not 527-class validated recognition. Its historical ESC-50 micro F1 is 0.414 and mAP 0.496; synthetic ESC-50 mixture micro F1 was about 0.167. The separate 11-class candidate remains exploratory: held-out candidate-tag micro F1 0.466 on a different split, with no verified exact-crop labels and a vehicle-horn failure. These numbers do not establish broad real-world recognition. The defensible direction is a modular system with distinct evidence for sound identity, event timing, unknown status, separation, user intent, and actual attenuation. The [Phase 0 plan](BROAD_AUDIO_RESEARCH_PLAN.md) remains the architecture rationale; this document records the Phase 2 implementation and a more detailed dataset/compute decision.

## Intended architecture

```mermaid
flowchart LR
  A[Versioned audio + source identity] --> P[Streaming decode and features]
  P --> E[Shared audio representation]
  E --> T[Hierarchical multi-label tags]
  E --> D[Polyphonic event timeline]
  E --> U[Unknown / OOD assessment]
  E -. optional research comparator .-> V[Text-audio retrieval]
  T --> C[Evidence-aware sound context]
  D --> C
  U --> C
  V --> C
  C --> R[Preference and protection policy]
  A --> S[Independent separator]
  C --> S
  S --> R
  R --> N[Rayna's ANC / adaptive filtering]
```

The supported-class head must be data-driven, not fixed at 11 or automatically set to 527. Hierarchy is a mapping and consistency mechanism, not a way to fabricate child-level positives. The temporal head outputs simultaneous event intervals, while clip tags answer presence at recording level. A novelty detector can abstain, and text-audio similarity can suggest descriptions, but neither is evidence that every unfamiliar sound has been identified. Source separation produces waveforms only when a separator actually runs. A preference policy says what to preserve or suppress; Rayna's processing must separately prove attenuation and protected-sound preservation. QAOA stays separate.

**Model alternatives.** Start with a small random-init CNN/CRNN to check the data and loss pipeline, then compare a larger representation encoder if licensed data and free GPU capacity become available. PANNs, HTS-AT and BEATs are strong literature comparators for representation and SED, and CLAP for audio-text retrieval, but importing their weights into the project core would conflict with the earlier random-init policy. Such a comparator, parameter-efficient tuning, and any distillation are explicitly separate, disclosed research tracks until approved. A 527-output layer trained on sparse, noisy labels would add apparent breadth without support. A full transformer trained from scratch on a few thousand local clips is unlikely to be defensible.

**Temporal alternatives.** Sliding windows are a coarse fallback; a framewise model trained with verified onset/offset labels is the selected route. Weak clip tags can train a multiple-instance objective on a *complete source clip*, but must not be copied onto a cropped window. Strong positive/negative event labels need a separate mask. Event scores require threshold and postprocessing selection on validation only.

**Separation alternatives.** Start a controlled baseline with mixture-consistent time-frequency masks and one-to-four aligned stems; compare waveform models and text-conditioned separation only with proper paired data and compute. FUSS is useful for this controlled stage, but its synthetic mixes cannot prove live arbitrary-source performance. MixIT avoids clean stems but can over-separate, and text-conditioned models such as AudioSep already constitute prior art. The real-mixture stage needs blind listening, artifacts/leakage assessment, and protected-sound tests.

## Dataset comparison and acquisition order

Sizes below are published compressed release figures when confirmed. `unknown` means that a version-specific download budget must be checked before requesting approval. Extracted audio and caches can be much larger. None of these sources was acquired in Phase 2.

| Source | Scale; labels; overlap | Stems / task fit | Rights and practical storage | Decision |
| --- | --- | --- | --- | --- |
| [AudioSet](https://research.google.com/audioset/) | 2,084,320 ten-second segments; 527 annotated classes; weak multi-label real audio. [Strong labels](https://research.google.com/audioset/download_strong.html) cover 103,463 train and 16,996 eval clips, but only a subset of original class IDs. | Real overlap and onset/offset labels in strong subset; no isolated stems. Recognition and SED. | [Metadata CC BY 4.0, ontology CC BY-SA 4.0](https://research.google.com/audioset/download.html); actual YouTube audio availability/rights vary. Full raw audio size not fixed or guaranteed. | First external **metadata-only** candidate, quarantined by video until uploader and rights are resolved. Preserve official partitions. |
| [FSD50K](https://zenodo.org/records/4060432) | 51,197 clips, 200 classes, 108.3 hours; weak multi-label, variable duration, eval labels more complete than dev. | Real co-occurrence, no guaranteed isolated stems; primary broad supervised complement to AudioSet. | Per-clip CC0/BY/BY-NC/Sampling+; dataset-level CC BY. Official compressed release 24.7 GB. Full local copy exceeds present disk. | Prioritize selective licensed subsets or a separately approved free notebook data plan; dedup Freesound IDs across corpora. |
| [WavCaps](https://github.com/XinhaoMei/WavCaps) | About 400k audio-caption pairs from four sources; machine-assisted weak descriptions; real multi-event descriptions possible. | Audio-text representation and retrieval; no clean stems. Captions are not exhaustive labels. | Project states academic use only; component source terms differ. Total chosen host/version bytes not yet verified. | Research-only candidate after license and provenance filter; watch overlaps with AudioSet/Freesound. |
| [Clotho 2.1](https://zenodo.org/records/4783391) | 6,974 clips, five human captions each; no class taxonomy. | Human-caption retrieval/evaluation, not direct multi-label ground truth; no stems. | Freesound file-specific rights; captions have separate terms. Published validation archive 1.3 GB; full selected archive budget needs file-by-file check. | Independent retrieval test after Freesound source deduplication. |
| [Freesound](https://freesound.org/help/faq/) | Open-ended audio pool with uploader descriptions/tags of varying quality. | Isolated source candidates must be listened to; can yield controlled stems. | Per-file CC0/BY/BY-NC and attribution; no fixed total size. | Selective intake only, with source/uploader identity and rights per file. |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | 2,000 clips, 50 primary classes, one main five-second label; locally present in original checkout. | Single-event benchmark; no stems or broad overlap evidence. | Dataset CC BY-NC 3.0, original Freesound provenance. | Keep official five-fold benchmark distinct from unified research splits. |
| [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) | 8,732 excerpts, 10 urban classes, official ten folds; related excerpts share an original Freesound ID. | Urban robustness; no clean stems, limited breadth. | [CC BY-NC 3.0](https://urbansounddataset.weebly.com/index.html); official site does not give a reliable current archive size. | Later independent urban benchmark; do not reshuffle folds. Large download still gated. |
| [FUSS](https://zenodo.org/records/4012661) | One-to-four-source synthetic soundscapes from 23 hours of source audio across 357 classes. | Aligned stems and mixtures, ideal controlled separation test; synthetic only. | CC0 underlying source audio, curated dataset CC BY; dry mixture archive 8.9 GB, full record 25.2 GB. | Gated separation dataset, not current local storage. Exclude shared FSD originals from independent tests. |
| [DESED / DCASE 2024 Task 4](https://dcase.community/challenge2024/task-sound-event-detection-with-heterogeneous-training-dataset-and-potentially-missing-labels) | Domestic SED with weak, strong, synthetic, real and soft-label subsets; narrower taxonomy, heterogeneous missing labels. | Event timing/polyphony and synthetic controlled sources; real events have no isolated stems. | Component rights differ; published evaluation set around 2.5 GB, full training budget requires release-specific review. | Temporal benchmark with its own official protocol, not a broad 527-class proxy. |
| [DCASE 2024 Task 9](https://dcase.community/challenge2024/task-language-queried-audio-source-separation) | Language-queried separation benchmark with synthetic and real evaluation. | Useful for query-based separation and blind listening; [real eval](https://zenodo.org/records/11425256) lacks original clean source stems. | Version-specific source and competition terms; real eval archive listed at 55 MB, synthetic/other portions need separate budget. | Later text-conditioned separator evaluation, never a substitute for SI-SDR references on real mixtures. |

LibriSpeech and FMA may help speech/music diversity, but their labels do not establish broad environmental recognition. Their speaker/artist identity and exact release terms must be handled before mixing them into research splits. The recommended order is: (1) local and small external metadata with zero audio transfer, (2) rights-filtered diverse training sources and strong timing benchmark after a **single concrete large-download proposal**, (3) FUSS or comparable aligned stems after a separate storage/compute plan. Use original source/video IDs, uploader/session IDs, hashes and acoustic fingerprints to detect cross-corpus repeats. Preserve original benchmark folds in separate reports.

## Free compute and training plan

[Colab FAQ](https://research.google.com/colaboratory/faq.html) says free GPU availability and quotas fluctuate, with sessions at most 12 hours depending on usage and availability. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks) currently describe 12-hour CPU/GPU sessions, 20 GB saved output, and accelerator queues; its [GPU guide](https://www.kaggle.com/docs/efficient-gpu-usage) describes a quota around 30 hours per week, which can vary. The user's permission covers free accounts but does not authorize creating an account on their behalf. Before a cloud run, measure actual account quota, GPU type, disk and data rights, then record the environment and cost as ₹0.

Use shard-level, on-demand decoding and log-Mel computation instead of caching all features. A 128×251 float32 tensor is roughly 126 KiB; millions of cached windows would consume hundreds of GiB. Place only source-safe shards in a free runtime; train with `num_workers=0` first on Windows, then benchmark workers on the notebook. Save model and optimizer state, RNG state, class order, thresholds, manifest/split hashes, epoch and source-shard position after short intervals to a permitted durable store. Re-run deterministic validation after resume. Keep the untouched test offline from threshold selection. A small student can reduce inference cost only after a qualified teacher; distillation must be disclosed and separately approved if the teacher uses pretrained weights. A parameter-efficient adapter likewise depends on a licensed, approved pretrained encoder.

**Current local feasibility observation:** `data/research/phase2_cpu_feasibility_v1.json` records one cold batch of random [2, 1, 128, 251] inputs through the research CNN with 50 outputs: 22,162 parameters, ~88.6 kB raw float32 parameters, 37 ms forward, 46 ms backward, and ~399 MB process peak working set. This is a tiny shape/resource probe, **not** an epoch, model quality result, or guarantee for broad training.

## Implemented independent foundation

| Component | Evidence |
| --- | --- |
| Unified metadata | `research_clip_v1` schema and `phase2_local_research_manifest_v1.jsonl` represent original source, uploader group, split, rights, label evidence, event intervals, mixture recipe seed/shared gain, sources and exact stem offsets/gains/references. |
| Ingestion | `build_phase2_research_manifest.py` deduplicates local recording rows and preserves split assignments. `ingest_audioset_metadata.py` can parse an externally supplied official AudioSet CSV without fetching audio; unresolved uploader/video rights remain unassigned. |
| Leakage and labels | `records.py` checks original source, uploader group, content-hash and mixture component split conflicts; quarantines unclear identity; `label_vectors` masks unknown/uncertain labels. Only weak *source-clip* positives were imported. |
| Preprocessing | Bounded local PCM WAV decoding, amplitude/finiteness checks, 16 kHz mono resampling, deterministic overlapping log-Mel windows, true interval bounds and tail padding. |
| Model interface | `ModelSpec`, `ModelOutput`, `AudioUnderstandingModel`, and a random-init `SmallFrameCNN` with dynamic class count and frame plus clip logits. It is a CPU feasibility baseline, not the selected final encoder. |
| Training | `train_phase2_verified.py` requires reviewed exact four-second crop labels in both train and validation, applies masked BCE, selects thresholds on validation, stores ordered class IDs and manifest digest in a research-only checkpoint. It saves model and optimizer state after each epoch and resumes with `--resume` only when experiment identity matches. It refuses the current weak-only manifest. |
| Evaluation | `evaluate_phase2_verified.py` loads saved thresholds, verifies the manifest digest, and requires an explicit flag before test access. Metrics include masked micro/macro F1, per-class errors/support/AP, Hamming/exact match, event IoU F1, Brier/ECE, OOD AUROC/AP, SI-SDR improvement and mixture reconstruction RMSE. No deployment hook was added. |

The generated local manifest has **3,197 recording rows, 2,743 distinct Freesound sources and 1,286 uploader groups**. It reports zero source, uploader and recorded-hash split conflicts, and 12 non-Freesound diagnostic rows excluded. It has no verified exact-crop labels, so a broad supervised training result would currently be unjustified. The generated manifest is metadata-only; source audio stays under ignored `data/raw` in the original checkout and is absent from the separate feature worktree.

The numeric metric helpers do not themselves certify ground-truth quality. Call them with independently verified evaluation masks and source-disjoint samples. Brier/ECE on raw sigmoid outputs diagnose calibration; scores become calibrated probabilities only after a separately fitted validation calibration model and independent test. SI-SDR is undefined for silent references, and real mixtures without reference stems require listening/artifact measures instead.

Reproduce the safe package from the repository root:

```powershell
python scripts/build_phase2_research_manifest.py
python scripts/benchmark_phase2_model.py
$env:PYTHONPATH='src'
python -m pytest -q tests/test_phase2_research.py
```

No command above downloads audio or starts a long run. The trainer needs a new, reviewed manifest with `exact_crop` evidence and explicit crop start/duration. It cannot train the current local weak-only manifest. The AudioSet adapter needs a user-provided metadata CSV and writes unassigned, quarantined rows; it does not download YouTube audio.

**Verification completed:** the complete repository suite passed (`39 passed`); the generated 3,197-row manifest validated against `research_clip_v1.schema.json`; a tiny verified synthetic fixture completed one training epoch, saved a research checkpoint, and resumed to a second epoch. No project dataset was used in that smoke training. The checkpoint and baseline hashes above matched again after implementation.

## Evaluation and paper protocol

Keep six reports: single-sound, two-source synthetic, three-or-more-source synthetic, real overlapping, novel/OOD, and device/session transfer. Strong real event labels require at least two listeners plus adjudication; previously inspected clips are diagnostics. Use official folds in independent benchmark reports. Report per-class TP/FP/FN and group-bootstrap confidence intervals, not only aggregate F1. Compare the from-scratch frame CNN/CRNN against a feature baseline on exactly the same split; if approved, compare frozen PANNs/BEATs/CLAP/HTS-AT representations with data provenance and contamination warnings. Ablate hierarchy, weak-label MIL, strong timing, unknown gate, controlled mixtures, source-conditioned separation, and preference routing. Measure full-pipeline latency and protected-sound errors. Synthetic SI-SDR and real blind listening remain separate evidence.

Candidate paper direction: **evidence-aware routing of uncertain event timelines to separation and a preservation-aware suppression policy**. This is a hypothesis, not a result or a patent claim. A matched baseline must show improvements in protected-event preservation, separation quality, and end-to-end latency on independent real recordings before a contribution can be asserted. See [prior-art evidence log](PHASE2_PRIOR_ART_EVIDENCE.md). WIPO warns that public disclosure before filing can affect patent novelty; obtain qualified advice before disclosing any genuinely new mechanism.

## Next approval package boundaries

The completed Phase 2 package needs no additional approval. The next **download/training** package is gated by the user's explicit rules: specify the exact dataset version and files, compressed plus extracted/cache bytes, license filtering, free account and observed quota, projected runtime/checkpoint size, and why existing local data cannot answer the hypothesis. For example, the full FSD50K release is 24.7 GB compressed and FUSS dry mixtures are 8.9 GB compressed, so neither fits the local disk plan. No free GPU is assumed available. Do not touch the deployed checkpoint or Checkpoint 1 artifact, and do not integrate the research model into the app without separate approval.
