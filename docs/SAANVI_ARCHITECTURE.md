# Saanvi's implemented architecture and team boundaries

```mermaid
flowchart LR
    A[ESC-50 WAVs and license] --> B[Source manifest and 47-to-527 taxonomy mapping]
    B --> C[Source-group train / validation / test split]
    C --> D[Train-only synthetic mixtures with saved stems]
    C --> E[Shared 16 kHz, 4 s log-Mel frontend]
    D --> E
    E --> F[Four-block CNN, random initialization]
    F --> G[Validation thresholds and held-out metrics]
    G --> H[Deployed research checkpoint]
    I[Uploaded or recorded WAV] --> J[Versioned AudioPacket]
    J --> K[Silence guard and shared frontend]
    H --> K
    K --> L[SoundContext JSON: real class IDs, scores, status]
    L --> M[Environmental Intelligence page]
    L -. future integration .-> N[Rayna: reference-aware DSP and preferences]
    L -. future integration .-> O[Trisha: optimizer context]
    J -. original audio, separate from JSON .-> N
```

## Implemented interface

`AudioPacket.from_wav_bytes` validates, scales and keeps the original waveform in session memory. Its JSON metadata contains IDs, sample rate, channels, duration, scaling and the original file hash, without embedding an audio array.

`predict_for_processing(packet.samples, packet.sample_rate, packet.audio_id)` returns the versioned sound context checked by `data/schemas/sound_context.schema.json`. The `probabilities` map contains all **47 trained** display names, while `probabilities_by_class_id` is the stable machine interface. Scores are independent and uncalibrated. `detections` contains every class crossing its saved validation threshold; `noise_type` is the highest-scoring such class. The current registry labels them research candidates.

The classifier resamples to 16 kHz and evaluates the first 4 seconds. The original recording keeps its native rate for later DSP. A near-silent input (RMS below 0.0001 in normalized float32 units) is marked `silence` rather than sent through the CNN. This threshold is below the observed RMS of every ESC-50 source clip in the current experiment.

## Capability boundaries

The CNN returns class scores, **not source waveforms**. Synthetic mixtures retain ground-truth stems as separate local artifacts. Classification, source separation, recorded-file denoising, live processing, simulated acoustic ANC, physical ANC and QAOA simulation have different evidence requirements. The current Saanvi branch implements classification and exports data to the other modules. The `automatic_control_allowed` field remains false because class scores alone cannot establish a correlated reference or safe processing configuration.

The shared app shell has Environmental Intelligence plus explicit slots for Rayna's and Trisha's pages. Their real results will be connected after their branches arrive. No placeholder cancellation or quantum metrics are presented as measurements.
