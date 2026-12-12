# Saanvi → Rayna: classifier output

The current ESC-50 CNN can supply sound context without Rayna's DSP module or Trisha's optimizer. It was initialized and trained by this project; no external model weights are loaded. The deployed checkpoint remains `models/esc50_custom_cnn.pt`. An exploratory fine-tune improved aggregate metrics but weakened 10 classes, so it was not installed.

## Python interface

```python
import numpy as np
from src.quantasound.inference import predict_for_processing

# audio is the original finite float32 waveform, samples x channels if stereo.
context = predict_for_processing(audio, sample_rate=44100, audio_id="scene_001")
```

From the repository root, a WAV file can be converted to JSON without writing Python:

```powershell
python -m scripts.predict_for_rayna data/raw/ESC-50-master/audio/1-13572-A-46.wav --audio-id scene_001 --output artifacts/scene_001_prediction.json
```

See `reports/esc50/rayna_demo_prediction.json` for an actual output produced by the deployed checkpoint on a held-out church-bell recording. Its primary score is about 0.38, not a fabricated high confidence value. `Siren` also crossed its threshold in that example.

## JSON contract

| Field | Meaning |
|---|---|
| `noise_type` | Highest-scoring trained class that crosses its saved validation threshold, or `null`. Uses the model's actual display name. |
| `confidence` | That class's raw sigmoid score, or `null`. It is **not calibrated** as a probability of correctness. |
| `probabilities` | Scores for **all 47 trained classes**, keyed by display name. These are independent multi-label scores and do not sum to 1. |
| `probabilities_by_class_id` | The same scores keyed by stable AudioSet class ID. Prefer this map for program logic. |
| `detected_sounds` / `detections` | Every trained class above its saved threshold; each detection has an ID, score, threshold and capability/status flags. Multiple sounds may be listed. |
| `status` | `research_candidate`, `validated`, `no_detection`, or `silence`. The current registry has no validated recognition classes. |
| `input_rms` | RMS of the normalized mono input. Values below 0.0001 are treated as near silence and receive no label. |
| `automatic_control_allowed` | `false` for the current checkpoint. A sound label alone does not imply a usable source reference or cancellation capability. |
| `sample_rate` / `classifier_sample_rate` | Original input rate / internal recognition rate (16 kHz). Pass the original audio separately to the DSP engine at its appropriate rate. |
| `analysis_window_start_s` / `analysis_window_end_s` | The classifier currently uses the first up-to-4 seconds. Whole-clip pooling did not justify changing the deployed model. |
| `audio_id`, `model_version`, `taxonomy_version` | Identifiers for joining outputs and rejecting mismatched contexts. Model and taxonomy version strings include content-hash prefixes. |

Only trained class scores are returned. The 527-class registry is the aspirational vocabulary; 480 entries have no ESC-50 training evidence. In particular, do not expect a `traffic` or `speech` key from this checkpoint. Rayna can use the real candidate scores to develop context-dependent processing, but should require an available reference or a separately validated separation estimate before claiming selective cancellation. JSON contains no source waveform; the original audio and optional mixture stems must be passed separately.

For a self-contained signal-processing fixture, `tests/fixtures/manifest.json` points to a four-second mixture, desired and unwanted stems, and an exact correlated unwanted reference. It uses generated tones with no semantic sound labels; it tests audio handoffs and reference behavior, not classifier accuracy. Real ESC-50 synthetic mixture manifests and stems can be regenerated with the commands in README, but raw dataset derivatives are not checked into Git.

The versioned JSON is checked by `data/schemas/sound_context.schema.json`. `AudioPacket.from_wav_bytes` in `src/quantasound/contracts.py` provides validated waveform and metadata for the shared app session. The existing low-level `predict_audio(audio, sample_rate, model, checkpoint, taxonomy, device)` remains available for evaluation code. The adapter calls it with the same saved checkpoint; the only input guard added later suppresses labels for near-silent audio.
