# Final ML integration handover — 22 December 2026

## What runs now

The existing Environmental Intelligence Streamlit page, callable service, and CLIs use the preserved project checkpoints. The **broad** profile is the 527-head ESC-50 CNN with **47 trained outputs**. The **focused** profile is the separate 11-head weak-label research CNN. Both can report multiple thresholded classes from one four-second window; a whole-clip scan reports overlapping windows every two seconds. Their scores are independent, uncalibrated sigmoid research scores and must never be averaged, ranked across profiles, or used as automatic ANC commands. No class has independent real-world validation yet. The 527-class AudioSet registry is an aspirational vocabulary, not a 527-class trained recognizer.

No model was trained, replaced, or changed in this handover. The only service change is additive provenance (`recognition_profile` and `checkpoint_sha256`) in SoundContext v1. The original v1 fields and schema ID remain. The CLI now reuses the app's existing WAV/MP3/MP4/M4A reader. No preprocessing or inference pipeline was duplicated.

| Preserved artifact | SHA-256 |
|---|---|
| `models/esc50_custom_cnn.pt` | `a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1` |
| `models/experimental/eleven_class_cnn.pt` | `cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38` |
| `artifacts/stage3/checkpoint1_baseline_outputs.json` (ignored, local) | `4ff678f259a122f2dd582a9d89a290de088a0a67817e904a1d2cfffad61aebd6` |

## Launch and call

From the repository root in the existing Python environment:

```powershell
python -m streamlit run app.py
```

Select **Environmental Intelligence**, upload or record audio, select exactly one recognition profile, and choose **Analyze whole audio**. The page shows playback, waveform, spectrogram, all selected-profile scores, thresholded candidates, scan windows and model provenance. It explains that a sound label does not supply an isolated waveform or cancellation reference. Use the `tests/fixtures/integration_audio_v1/mix_3.wav` fixture for a reproducible contract demo; its synthesized signals have no environmental sound truth.

The callable single-window API accepts a validated `AudioPacket`. Its input waveform may retain the original sample rate and channel count; the model's internal copy is mono 16 kHz. `audio_id` joins predictions to the original waveform. `scan_sound_context` covers longer recordings. Example:

```python
from pathlib import Path
from src.quantasound.contracts import AudioPacket
from src.quantasound.service import predict_sound_context, scan_sound_context

packet = AudioPacket.from_wav_bytes(
    Path("tests/fixtures/integration_audio_v1/mix_3.wav").read_bytes(),
    "controlled_fixture", "controlled_3_source_v1")
broad = predict_sound_context(packet, "broad")
focused_scan = scan_sound_context(packet, "focused")
```

```powershell
python -m scripts.predict_for_rayna tests/fixtures/integration_audio_v1/mix_3.wav --model broad --audio-id controlled_3_source_v1 --output artifacts/final_ml_handoff/broad.json
python -m scripts.predict_for_rayna tests/fixtures/integration_audio_v1/mix_3.wav --model focused --audio-id controlled_3_source_v1 --output artifacts/final_ml_handoff/focused.json
python -m scripts.evaluate_full_clip tests/fixtures/integration_audio_v1/mix_4.wav --profile focused --output artifacts/final_ml_handoff/scan.json
```

The authoritative `SoundContext` v1 schema is `data/schemas/sound_context.schema.json`; the original-waveform metadata schema is `data/schemas/audio_packet.schema.json`. `probabilities_by_class_id` contains a score for **each trained output in the selected profile**; `detections` contains every class above its own saved threshold. `noise_type` and `confidence` are a convenience view of the top thresholded candidate, possibly null. `confidence_kind=uncalibrated_sigmoid_score`, so the displayed value is not an empirical probability of correctness. `status` may be `research_candidate`, `no_detection`, or `silence` with the present checkpoints. `automatic_control_allowed=false`; source separation and cancellation flags are false. A single-window context starts at zero and ends no later than four seconds; whole-recording timing lives in `scan_sound_context(...)["windows"]`.

## Class IDs, evidence and data

`data/taxonomy/profile_output_classes_v1.csv` is the exact per-profile class ID and name handoff, in checkpoint output order: 47 broad rows and 11 focused rows. `data/taxonomy/class_registry_evidence_v1.jsonl` is the 527-row evidence registry with source IDs, data provenance, license, label mapping, split support, recognition status and exact-crop review counts. The 50 distinct trained class IDs across both profiles are **experimental and unvalidated**, and the remaining registry rows are aspirational. The profile CSV is a snapshot of the two checkpoint/taxonomy pairs, not a merged score space.

The focused IDs are: Speech `/m/09x0r`; Music `/m/04rlf`; Siren `/m/03kmc9`; Train `/m/07jdr`; Computer keyboard `/m/01m2v`; Cat `/m/01yrx`; Screaming `/m/03qc9zr`; Vehicle horn `/m/0912c9`; Engine `/m/02mk9`; Rain `/m/06mb1`; Vacuum cleaner `/m/0d31p`. Broad-only names and IDs are in the profile CSV. The deployed checkpoint has no trained Speech, Music or Screaming output. Use the matching taxonomy file for each checkpoint; never substitute class order between profiles.

## Rayna package

Share these repository files/directories:

1. `data/schemas/audio_packet.schema.json` and `data/schemas/sound_context.schema.json`;
2. `data/taxonomy/profile_output_classes_v1.csv` and `data/taxonomy/class_registry_evidence_v1.jsonl`;
3. `src/quantasound/contracts.py`, `src/quantasound/service.py`, and `scripts/predict_for_rayna.py` with the installed model/taxonomy files;
4. all of `tests/fixtures/integration_audio_v1/`, especially `manifest.json`, `src_*.wav`, `mix_2.wav`, `mix_3.wav`, `mix_4.wav`, each `mix_*_stem_*.wav`, and each `mix_*_unwanted_reference.wav`;
5. `tests/fixtures/integration_audio_v1/sound_context_broad_mix3.json` and `sound_context_focused_mix3.json`.

The four source files are **generated source signals**, not environmental source recordings. Each 4.00-second file is a 16 kHz, mono, IEEE float32 WAV. The manifest records seed, source IDs, descriptive signal labels, onset offsets, requested SNRs, achieved per-source gain, shared peak-safe gain, SHA-256, and every mixture/stem/reference path. The sum of stems reconstructs each mixture; the unwanted reference is the sum of stems 1 onward, with stem 0 designated desired. These files support controlled DSP/ANC alignment and preservation tests, not environmental recognition accuracy or ANC performance claims. Real dataset audio remains local under `data/raw/`; review source license and exact-crop labels before sharing it outside the research environment.

## Trisha package

Share `data/schemas/sound_context.schema.json`, `data/taxonomy/profile_output_classes_v1.csv`, `src/quantasound/service.py`, `tests/fixtures/integration_audio_v1/sound_context_broad_mix3.json`, `tests/fixtures/integration_audio_v1/sound_context_focused_mix3.json`, and `docs/TEAM_INTEGRATION_HANDOVER_V1.md`. Trisha can consume selected-profile class-ID scores as research context, paired with `audio_id` and `model_version`. The scores have no demonstrated calibration and do not measure objective value, sound reduction or user preference. Rayna and Trisha have not yet accepted this contract; no response is imputed.

## Evaluation and actual verification

| Evidence category | Actual result | Interpretation |
|---|---|---|
| Historical broad ESC-50 source-split experiment | Micro F1 0.414; macro F1 0.411; mAP 0.496; top-1 0.507 | 47 trained outputs; earlier benchmark, not independent real-world proof |
| Historical broad synthetic ESC-50 mixtures | About 0.167 micro F1 | Synthetic only; real-mixture generalization failed in earlier diagnostics |
| Post hoc broad synthetic mixture breakdown | 2-source 0.222 (63), 3-source 0.145 (41), 4-source 0.131 (46) micro F1 | Previously inspected set; not untouched or independent |
| Focused uploader-grouped candidate-tag test | Micro F1 0.466; macro F1 0.397; mAP 0.486; Hamming loss 0.125; exact match on fully observed rows 0.271 | Weak clip tags, unverified four-second acoustic truth; not directly comparable with broad split |
| Focused feature-based Random Forest comparator | Micro F1 0.423 on same candidate-tag split | Historical report; model estimator was not saved |
| Verified exact-crop ground-truth evaluation | None | Zero independently reviewed/adjudicated crops in existing 3,197-item manifest |
| Untouched new-session real-world evaluation | None | The 110 planned recordings have not been collected |

This handover's **integration verification** passed 38 unit/integration tests using `$env:PYTHONPATH='src'; python -m unittest discover -s tests -v`. The new tests verify both checkpoint profiles and schema, silence, 0.25/4/6-second timing, invalid WAV and nonfinite input rejection, MP3/M4A/MP4 decoding, both CLI exports, all 19 controlled WAV checksums, 16 kHz mono float32 format, peak range, FFmpeg decode, stem reconstruction, and checked-in example JSON. The CLI generated broad and focused JSON, and whole-clip scan JSON. The live Streamlit page accepted `mix_3.wav`, displayed its audio and waveform, and completed broad and focused scans with separate model versions; it also decoded and scanned an MP3. On the synthetic 3-source signal, the CLI flagged one broad and six focused candidates. On the older synthetic tone fixture, the callable API flagged two broad and six focused candidates. Those are **false-positive diagnostics**, not correct environmental detections. The observed wall time for a command includes loading/decoding and is not a benchmark of model latency; each JSON reports its own local `inference_ms`.

Known failure risks: Vehicle horn has 0 true positives, 4 false negatives and 5 false positives over four tagged focused test positives (AP 0.024); Engine has two true positives and 16 false positives over six tagged positives. Weak tags may be absent from the exact crop. The current sigmoid scores and thresholds are not calibrated on adjudicated validation data. Silence rejection covers digital/near silence, not open-set or unfamiliar-sound rejection. The Streamlit UI makes no separation or ANC claim. Previously inspected recordings and mixtures cannot become an untouched final test. Full class-level metrics, loss curves and individual errors remain in `docs/ELEVEN_CLASS_CANDIDATE_REPORT.md` and historical reports; patent or paper claims must retain these evidence qualifiers.

## Short human checklist

1. **Priority crop review:** two independent listeners mark exact four-second `present`/`absent`/`uncertain`, with start/end times, first for Vehicle horn, Engine, Rain, Vacuum cleaner and their likely confusions, then Siren/Music/Speech and diverse overlaps. Adjudicate disagreements; keep uncertain cells masked. Use the existing review queue and `ground_truth_workflow.py`. Freeze reviewed validation and test subsets before any recalibration or new claim. Full 3,197-crop review is a broader evidence goal, not a prerequisite to use this integration package.
2. **New recordings:** collect the 110 planned new-session/device recordings under `docs/REAL_COLLECTION_PROTOCOL_V1.md` (80 overlaps, 20 single, 10 quiet/unknown). Record consent, device, session and source count. Two independent listeners annotate and a third adjudicates. Keep these recordings untouched until the protocol, thresholds and analysis are frozen.
3. **Team acceptance:** Rayna verifies all three mixtures, aligned stems, unwanted references, `audio_id` join and DSP timing; Trisha verifies schema/profile parsing and class-ID score handling. Each records accepted schema version, fixture manifest hash, checks, requested changes and explicit acceptance in the existing team decision process.

No human annotations, new recordings, independent real-world metrics, or team approvals were invented. No retraining, model replacement, dependency installation, or dataset download was performed.
