# Rayna and Trisha integration handover v1

**Status:** the ML, offline ANC and Quantum Lab components are routed in the shared app. Rayna accepted the tested manual ANC Studio and controlled-demo paths; her separate SoundContext schema/timestamp sign-off was not explicit. Trisha accepted AudioPacket/SoundContext v1.0 and the tested Quantum Lab and controlled-demo paths on 2026-12-29, subject to the documented research limits. The fixture bridge remains a synthetic-signal demonstration. See `TEAM_INTERFACE_ACCEPTANCE_V1.md` for exact scope and artifact hashes.

The callable entry point is `src.quantasound.service.predict_sound_context(packet, profile="broad")`;
`profile="focused"` selects the existing 11-output research checkpoint. Both
produce SoundContext v1 without blending model scores. The original waveform
is carried as an `AudioPacket`, with `audio_id`, original
sample rate, samples × channels float32 in `[-1,1]`, source and optional SHA-256.
Its JSON metadata is defined by `data/schemas/audio_packet.schema.json`; sample
arrays travel separately. The classifier result is the JSON `SoundContext`
defined by `data/schemas/sound_context.schema.json`. The two objects join on
`audio_id`. Use the original audio for DSP and playback; the classifier's
16 kHz internal copy is only an input to recognition.

Required `SoundContext` fields include schema/model/taxonomy versions,
`audio_id`, original and classifier sample rates, analysis window start/end in
seconds from the start of the original recording, independent class-ID score
map, all thresholded `detections`, primary `noise_type` and `confidence`,
status, input RMS, and inference time. The full schema is authoritative.
`probabilities_by_class_id` is the stable programmatic map; display-name
`probabilities` is for UI. Scores are uncalibrated sigmoid outputs and do not
sum to one. `detections` can contain several classes, each with its own
threshold and validated/research status. `confidence_kind` explicitly says
`uncalibrated_sigmoid_score`. `status` can be `research_candidate`,
`validated`, `no_detection` or `silence`. Current models never grant automatic
control: `automatic_control_allowed=false`. `separation_available` and
`cancellation_available` remain false unless independently established.
New contexts also include optional, additive `recognition_profile` (`broad` or
`focused`) and the pinned `checkpoint_sha256`. Consumers should reject a
profile/hash mismatch and never combine scores from the two profiles.
They may also include `threshold_version`: `checkpoint-saved-v1` for broad or
`focused-validation-retuned-v1` for focused. The v1 schema accepts this
versioned field; older checked-in examples without it remain valid.

The schema rejects unlisted fields (`additionalProperties` is false). A
future event-timing revision needs a new schema version. A
four-second clip result uses `analysis_window_start_s=0` and
`analysis_window_end_s≤4`. `scan_sound_context` supplies a separate recording
scan JSON with each window's `start_s`/`end_s` relative to the original audio,
plus class-ID scores and detections. The v1 SoundContext describes only the
first local four-second window; do not interpret its zero start as the timing
of every full-recording detection. Rayna should verify references and stem alignment independently;
Trisha should treat the score map as context for optimization, not as an
objective value or cancellation measurement.

Valid machine-generated examples are in
`tests/fixtures/audio_packet_metadata_v1.json` and
`tests/fixtures/sound_context_eleven_v1.json`, both from
`tests/fixtures/mixture.wav`. The mixture contains synthetic tones without
semantic sound truth. Its candidate detections are useful for contract tests
and false-positive review, not a recognition benchmark.

The expanded controlled DSP package is in `tests/fixtures/integration_audio_v1/`.
Its `manifest.json` records four generated source signals, aligned stems,
two-, three- and four-source mixtures, unwanted references, gains, offsets,
seed and hashes. `sound_context_broad_mix3.json` and
`sound_context_focused_mix3.json` are valid examples for the same `audio_id`.
The generated signals are not human-labeled environmental recordings.

The shared app's **Controlled Integration Demo** and
`src/quantasound/integration_demo.py` use one fixture `audio_id` across
SoundContext, the recorded QAOA selection in
`experiments/anc_qaoa_evaluation_summary.json`, and Rayna's
`process_audio(...)` with the fixture's aligned reference and desired stem.
The bridge verifies fixture hashes, the selected configuration against the
ANC parameter sweep, and SoundContext against its schema. It does not rerun
QAOA, infer a filter from classifier scores, or evaluate recognition on real
environmental sounds. Quantum Lab remains the separate interface for running
the optimizer when its Qiskit dependencies are installed.

To exercise the joined fixture without changing any model or dataset:

```powershell
$env:PYTHONPATH='src'
python -c "from quantasound.integration_demo import run_controlled_fixture_demo; r=run_controlled_fixture_demo('focused'); print(r['report']['audio_id'], r['report']['optimization']['filter_config'], r['report']['processing']['metrics'])"
python -m streamlit run app.py
```

Integration check on the Windows Python 3.13 CPU environment: the `tests/`
unittest suite passed 72 tests, all 18 function-style tests under
`experiments/` passed, and Streamlit's app test opened all routed pages and
ran Quantum Lab's QAOA/classical button without an exception. The controlled
bridge ran the two-, three- and four-source fixtures. These are software and
synthetic-signal checks, not independent real-world acceptance results.
The pilot/ground-truth tests require raw WAVs and append-only review records
that are deliberately Git-ignored. On a clean checkout, those specific tests
report skips with an explicit reason; they still run on the source-data
machine. A clean-checkout skip is not evidence that human review succeeded.

Validate the original examples with:

```powershell
python -c "import json; from jsonschema import validate; from pathlib import Path; s=Path('data/schemas'); f=Path('tests/fixtures'); validate(json.loads((f/'sound_context_eleven_v1.json').read_text()),json.loads((s/'sound_context.schema.json').read_text())); validate(json.loads((f/'audio_packet_metadata_v1.json').read_text()),json.loads((s/'audio_packet.schema.json').read_text()))"
```

Consumers should reject unknown schema versions, missing IDs, mismatched
`audio_id`, impossible timestamps or sample rates, and an unfamiliar model or
taxonomy version. The collaborators' reported checks, accepted scopes and
remaining Rayna schema/timestamp confirmation are recorded in
`TEAM_INTERFACE_ACCEPTANCE_V1.md`. Those interface checks do not establish
real-world recognition, physical ANC or quantum advantage.
