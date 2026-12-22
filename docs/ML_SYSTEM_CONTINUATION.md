# Continuing the existing QuantaSound ML system

## Model decision

The default **broad** profile keeps `models/esc50_custom_cnn.pt` exactly as
frozen (SHA-256 `a1a5f8e3f6f5ebc21139f47da12db09944c5a5e5a5410f880ab9fb15895ef0a1`).
It is the project's four-block CNN with 527 AudioSet-indexed outputs, but only
47 outputs have ESC-50 training evidence. Its historical isolated test micro
F1 is 0.414, macro F1 0.411 and mAP 0.496 on its original source-group split.
The historical synthetic-mixture test micro F1 is 0.167. Uploader overlap and
lack of exact crop review prevent real-world validation.

The optional **focused** profile uses the existing 11-output checkpoint at
`models/experimental/eleven_class_cnn.pt` (SHA-256
`cf42243a90357ede89787ee8ecae0e522185657cf7eaa7e53046177dbb052c38`).
It uses the same architecture and preprocessing, trained on the 3,197 local
ESC-50/FSD50K recording manifest with global uploader-disjoint splits and
masked weak labels. Its reported test micro F1 is 0.466, macro F1 0.397 and
mAP 0.486. These are dataset-tag results, not adjudicated exact-crop truth.
Vehicle horn has zero F1 on four tagged test positives; Engine has six tagged
positives and 16 false positives. The focused and broad metrics use different
splits and cannot rank the checkpoints against each other.

Both checkpoints remain intact. Neither is calibrated or approved for automatic
control. The older three-sound detector, retuned 11-output threshold checkpoint,
Random Forest report and training artifacts remain in the branch for historical
comparison. No model was retrained in this continuation: the annotation
history has zero human-reviewed crops, and repeating the same weak-label run
would not improve the evidence. No new class was marked validated. The 527
registry remains aspirational; the two profiles are not combined into a
fictional 50-output model.

## What changed

`src/quantasound/service.py` is the single public entry point for both
preserved checkpoints. It verifies their SHA-256 before loading and returns the
existing SoundContext v1 JSON through `predict_sound_context(packet, profile)`.
`scan_sound_context(packet, profile)` reuses the existing overlapping-window
scanner and includes recording-level window offsets, per-window class-ID scores,
model version and checkpoint provenance. Profiles are selected explicitly:
`broad` by default or `focused` for the 11-class research experiment. Their
uncalibrated scores are not blended or compared across models.

The existing log-Mel frontend now caches its fixed window and filterbank; a
fixture's feature tensor was exactly equal before and after this change. The
silence guard now measures the same first four seconds consumed by the model.
On a warm, local four-second synthetic fixture, 10 repeated CPU calls had
median end-to-end times of 10.04 ms (`broad`) and 8.35 ms (`focused`),
including feature extraction but excluding WAV decoding. This is a narrow
latency observation, not a device or streaming guarantee.

The existing Streamlit Environmental Intelligence page and whole-clip CLI use
the same profile selection and JSON path. The page shows playback, waveform,
log-Mel spectrogram, multiple thresholded candidates, peak scores, window
timing, supported status and model version. It does not present classification
as separation or cancellation. The legacy three-sound detector is available
only through the CLI's explicit comparison flag, with separate results.

The existing synthetic ESC-50 mixture evaluator now writes a *new* report at
`reports/esc50/heldout_mixture_metrics_by_source_count.json` and preserves the
historical `heldout_mixture_metrics.json`. On the previously inspected test
mixtures, micro F1 is 0.222 for 63 two-source clips, 0.145 for 41 three-source
clips and 0.131 for 46 four-source clips. This is post hoc descriptive
stratification, not a new untouched test or a validated improvement.

## Demonstration

Run the app with `streamlit run app.py`, upload or record a sample, choose
**Broad** or **Focused**, and select **Analyze whole audio**. Inspect the
candidate table, per-window timing and score table. Download the classification
report JSON. For a callable interface:

```python
from src.quantasound.contracts import AudioPacket
from src.quantasound.service import predict_sound_context, scan_sound_context

packet = AudioPacket.from_wav_bytes(open("sample.wav", "rb").read(), "demo", "demo:001")
first_window = predict_sound_context(packet, "broad")
whole_recording = scan_sound_context(packet, "focused")
```

For a file-based Rayna/Trisha handoff:

```powershell
python -m scripts.predict_for_rayna sample.wav --audio-id demo:001 --model broad --output artifacts/demo_context.json
python -m scripts.evaluate_full_clip sample.wav --profile focused --output artifacts/demo_scan.json
```

`first_window` conforms to `data/schemas/sound_context.schema.json` and gives
independent scores by stable class ID, multiple detections, thresholds on
crossed detections, model/taxonomy versions and original audio ID. The
recording scan reports each window's start/end relative to the original audio.
Rayna must receive the original `AudioPacket` separately for DSP; neither
score map contains an isolated waveform. Trisha can consume the same JSON as
context. Team acceptance is still pending.

## Remaining evidence work

The 3,197 exact-crop review index, append-only review workflow, 110-recording
collection plan and frozen evaluation tools are in place. Two independent
listeners and a third adjudicator have not yet reviewed the crops. The 110
new-session recordings have not been collected. Calibration and any threshold
change must use reviewed validation data only; the final real-mixture test
must remain untouched. Rare-class support, false positives on unfamiliar
sounds and the drop on three/four-source mixtures remain the main measured
limits. A no-regression decision for any future checkpoint must be based on
class-level evidence from a fresh, source-disjoint evaluation.
