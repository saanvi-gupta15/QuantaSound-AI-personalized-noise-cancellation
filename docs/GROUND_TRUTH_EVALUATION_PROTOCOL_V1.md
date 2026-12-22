# Ground truth and evaluation protocol v1

## Annotation unit and independence

The immutable review index has 3,197 exact four-second crops. Each row carries
recording/source ID, local audio path and SHA-256, source uploader, original dataset tag,
license evidence, and the experimental split for traceability. Session IDs are
not available for these Freesound items. The Streamlit **Crop Review** page
presents 50-crop batches and plays the exact resampled model input. Two named
reviewers listen independently. The page withholds model predictions until a
third reviewer has adjudicated the crop. Dataset tags are visible in a collapsed
panel but remain unverified hints. A reviewer must choose a state for all 11
target classes; multiple `definitely_present` states are allowed.

States are `definitely_present`, `definitely_absent`, `uncertain`,
`inaudible_or_ambiguous`, and `not_assessable`. `Definitely_absent` requires a
clear, assessable listen; missing tags, masking by louder sounds and weak crop
labels do not establish absence. Record overall confidence, other audible
sounds and notes. For a present event, record one or more `[start_s, end_s]`
intervals when practical. The full annotation history is append-only JSONL,
with reviewer ID, UTC time and event ID. A repeated reviewer submission is a
new history event; the latest version per reviewer is used for adjudication.
The third reviewer sees both independent decisions, resolves disagreements,
and records a final state for every class. Completed crops remain locked. The
final manifest preserves the adjudication event ID as provenance. No model
output or dataset tag is copied into ground truth automatically.

`data/schemas/human_annotation_event_v1.schema.json` and
`data/schemas/adjudicated_ground_truth_v1.schema.json` define the versioned
records. The annotation history and exported ground truth are ignored by Git
because they may contain human judgments and sensitive notes. Reviewer IDs
are self-declared in this local interface; a coordinator must keep a restricted
roster verifying that the three IDs represent distinct people. Run one app
process against the history file and back it up after each review batch. Back them up in
approved restricted storage. The tracked review index has no human decisions.

## Commands

From the repository root:

```powershell
python -m scripts.ground_truth_workflow init
streamlit run app.py
python -m scripts.ground_truth_workflow status
python -m scripts.ground_truth_workflow agreement
python -m scripts.ground_truth_workflow leakage
python -m scripts.ground_truth_workflow export-draft
python -m scripts.ground_truth_workflow freeze --output data/manifests/ground_truth_v1/ground_truth_frozen_v1.jsonl
```

`init` must not be run over a nonempty history. `status` reports unreviewed,
one-review, two-review and adjudicated counts plus class disagreements.
`agreement` reports per-class raw agreement and Cohen kappa on paired definite
present/absent decisions; ambiguous pairs are counted separately. `leakage`
checks source and uploader identity across the experimental splits. The current
index has zero conflicts but all 3,197 session IDs are unknown; uploader is
the conservative grouping unit. `export-draft` retains null final labels for
unadjudicated rows. `freeze` rechecks every source-audio hash and refuses to run until all 3,197 crops have two
independent reviews and third-person adjudication, with zero known split
conflicts. It writes content and history hashes. Existing test clips and
threshold tuning were already inspected, so this retrospective collection is
not a new untouched real-world test.

## Preregistered evaluation rule

Freeze this protocol before viewing any new final real-recording predictions.
Use only definite present/absent states in binary metrics; uncertain,
inaudible/ambiguous and not assessable are masked. Report micro and macro F1,
per-class precision/recall/F1, positive and negative support, AP, 2×2 counts,
observed-cell Hamming loss and exact match only on fully observed rows. Macro
F1 includes classes with both positive and negative support; list zero-support
classes separately. Report single-target, overlapping-target, zero-known-target,
ambiguous and other-audible-sound subsets. The first four-second classifier
window has no event timing prediction. If a future frozen model emits
`event_intervals_by_class_id` and adjudicated event intervals exist, compute
greedy event matching at interval IoU ≥ 0.5; otherwise report temporal metrics
as unavailable. This threshold is fixed before new final real-test results.

For each model, save one prediction JSON line per `review_id` using the shared
sound-context schema, with all class-ID scores and the saved validation
thresholds. Once frozen, export the unchanged 11-output checkpoint's test
predictions and evaluate them with:

```powershell
python -m scripts.export_ground_truth_predictions --ground-truth data/manifests/ground_truth_v1/ground_truth_frozen_v1.jsonl --output artifacts/verified_evaluation/cnn_test_predictions.jsonl
python -m scripts.evaluate_ground_truth --ground-truth data/manifests/ground_truth_v1/ground_truth_frozen_v1.jsonl --predictions artifacts/verified_evaluation/cnn_test_predictions.jsonl --checkpoint models/experimental/eleven_class_cnn.pt --output artifacts/verified_evaluation/cnn_test_report.json
```

The export is blocked until the ground-truth and protocol hashes are frozen.
A feature baseline must export the same JSONL shape and frozen validation
thresholds; run the evaluator on that file, then
`python -m scripts.compare_verified_reports FIRST.json SECOND.json --output COMPARISON.json`.
 The evaluator defaults to the existing uploader-grouped `test` split and
requires predictions for exactly those IDs. It rejects missing/extra IDs and
non-frozen or changed ground truth. The CNN and Random Forest must use the same
frozen recording IDs, crop windows, observed-label mask and class set. The
existing Random Forest summary has no saved estimator or per-crop scores; it
cannot yet be compared on newly verified labels. Train or reproduce a feature
baseline only after the label and split protocol is frozen, without tuning on
final test results. Record all exclusion decisions and failures.

The 110 new-session recordings are a separate untouched evaluation milestone.
Do not pool them into the retrospective 3,197-crop scores. Freeze their
recording IDs, adjudicated labels, event times, model versions, thresholds,
subset definitions and leakage report before scoring once. Group by source,
session, location and device where relevant. Exclude previously inspected
recordings and any group shared with model development.
