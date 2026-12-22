# Class evidence and team interface, 22 December 2026

## Registry

Run `python scripts/build_class_registry_evidence.py` from the repository root.
It writes `data/taxonomy/class_registry_evidence_v1.jsonl` and a hash-bearing
summary. Each of the 527 canonical AudioSet classes records its ID, parent IDs,
recognition status, exact crop review counts, and experiment-specific evidence.
For a class with data, evidence includes source IDs, unique source and recording
counts, independent group counts by split, original label mapping text, license
text, manifest hash and checkpoint hash. The script excludes synthetic mixtures
from independent source counts. ESC-50 source grouping and the later global
uploader grouping remain separate experiments; their split counts must not be
combined. Dataset and clip tags are candidate labels, not acoustic verification.

The current registry has **50 unique classes with training evidence across two
separate models**: 47 outputs trained by the deployed ESC-50 checkpoint and 11
outputs by the experimental checkpoint, with overlap. It has **zero validated
classes** and zero reviewer-confirmed positive exact crops. The two models do
not form a single 50-output classifier. The Environmental Intelligence taxonomy
search displays experiment and candidate-source evidence.

## Interface offered to Rayna and Trisha for agreement

`src.quantasound.contracts.AudioPacket` carries the original audio ID, original
sample rate, channel count, normalized float32 samples and source hash.
`src.quantasound.inference.predict_for_processing` emits the versioned JSON
specified by `data/schemas/sound_context.schema.json`. Consumers should join
by `audio_id` and reject unfamiliar `schema_version`, `model_version` or
`taxonomy_version`. Use `probabilities_by_class_id` for stable class identity;
these are independent, uncalibrated sigmoid scores. `detections` lists every
trained class above its saved validation threshold. `status` distinguishes
research candidates, no detection and silence. Current outputs set
`automatic_control_allowed=false`.

For a file handoff, run `python -m scripts.predict_for_rayna INPUT.wav --audio-id ID --model eleven --output OUTPUT.json`. The default `--model deployed` uses the unchanged ESC-50 checkpoint; `eleven-retuned` is exploratory because its test set was already inspected. The eleven-class option exports all 11 class-ID scores and multiple threshold crossings in the same schema.

Rayna receives the original audio packet separately from this JSON. For a
controlled mixture, `tests/fixtures/manifest.json` gives mixture, desired stem,
unwanted stem and correlated reference paths; semantic sound labels are not
assigned to those synthetic tones. A classifier score does not contain a stem
or an ANC reference. Trisha may consume the same class-ID score map as context
for her optimizer, while the optimizer's objective and action selection remain
separate. This contract is ready for Rayna and Trisha to confirm; no agreement
from them is recorded in this branch.

## Evidence needed for a paper or patent claim

The existing 11-class run is a reproducible from-scratch experiment with a
same-split feature baseline and published per-class failures in
`docs/ELEVEN_CLASS_CANDIDATE_REPORT.md`. Its ESC-50 and FSD50K exact crop labels
are unreviewed. Its held-out test was already inspected during threshold
exploration. The 110 new-session real recordings specified in the handoff are
not in this repository. Consequently, the current data support an experimental
method and measured weak-label results, not dependable real-world multi-sound
recognition. A stronger claim requires adjudicated exact crop labels, a frozen
fresh real-mixture test, independent source support per class, and measured
class-level errors and uncertainty. The checkpoint should only be replaced
after explicit no-regression criteria are set and met.

UrbanSound8K, LibriSpeech and FMA have no local audio in this branch. Their
routes can be audited, but their absence cannot be treated as training evidence.
Dataset acquisitions require license review and sufficient disk; the current
machine was last measured around 8 GB RAM and 9 GB free storage. Neither the
AudioSet vocabulary nor synthetic copy count expands measured class support.
