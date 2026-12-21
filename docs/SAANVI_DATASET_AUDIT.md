# Saanvi dataset audit

## Scope

This audit records the datasets and source manifests already present in this
branch. It does not acquire data, infer missing labels, or promote any class to
validated recognition. The 527 AudioSet IDs and names in the taxonomy define
the aspirational vocabulary; they are metadata, not 527-class training data.

## Local inventory and use

| Dataset or source | Local state | Current role | Main limitation |
| --- | --- | --- | --- |
| ESC-50 | Audio and source manifests are present locally. | Primary historical classifier experiment; 47 mapped classes, source-group split, and a separate synthetic-mixture diagnostic. | Labels are clip-level single-category labels, not exact four-second multi-label review. Split groups are source IDs; uploader identities cross splits. The split is not the published five-fold benchmark. |
| FSD50K focused subset | Selected source audio and manifests are present locally. | Candidate pool in the focused experiment and Phase 1 crop-review queue. | Weak clip-level labels and selected four-second crops. No reviewed crop positives or negatives; not ready for supervised expansion. |
| UrbanSound8K | No local audio or manifest found in this branch. | Not used. | A future audit needs acquisition approval, license/provenance review, source/group split design, and crop-level label treatment. |
| LibriSpeech | No local audio or manifest found in this branch. | Not used. | Speech-only material would need speaker-disjoint splits and does not provide exhaustive environmental scene labels. |
| FMA | No local audio or manifest found in this branch. | Not used. | Music-focused material would need source/artist leakage controls and does not support instrument labels by itself. |
| AudioSet | Class-label indices and ontology metadata are present. | Canonical class IDs, names, and parent relationships for the registry. | No AudioSet audio or embeddings are used by the core model. Metadata presence is not class training evidence. |
| Real microphone clips | A small diagnostic artifact exists; the untouched 80 overlapping, 20 single-sound, and 10 quiet/unknown evaluation set is not established in the repository. | Diagnostic only. | Insufficient and previously inspected clips cannot form the final untouched evaluation. |

## Existing evidence

The seed-42 checkpoint was initialized from random weights and trained on 1,122
ESC-50 source clips plus 150 synthetic training mixtures. Validation and test
contain 375 and 383 source clips. Its split groups original Freesound source
IDs before mixtures, but it does not separate uploader identities globally.
The installed checkpoint has positive training evidence for 47 mapped classes;
all 527 taxonomy entries remain unvalidated.

The recorded isolated test metrics are micro F1 0.4137, macro F1 0.4114, and
mean average precision 0.4962. The held-out synthetic-mixture diagnostic has
micro F1 0.1670. These are results for the existing custom source-group split,
not proof of dependable real-mixture recognition. Per-class results, confusion
counts, loss curves, latency, Random Forest comparison, bootstrap interval,
seed runs, and failure examples are in `reports/esc50/`.

## Gate for validated recognition

The Phase 1 v1 queue contains 2,743 source-level rows; all are still unknown.
Because a source can have multiple recording files and ESC-50 inputs are
truncated to the first four seconds, that queue is not sufficiently specific
for exact model-input review. `scripts/build_exact_crop_review_queue.py` writes
`data/manifests/proposals/phase1_v1/phase1_exact_crop_review_queue_v2.csv` with
3,197 rows (1,880 ESC-50 recordings and 1,317 FSD50K crops). It records the
exact four-second input span and provides one `unknown`/`present`/`absent`/
`uncertain` field for each of the eleven candidate classes. No labels have
been filled by this script.

The shared Streamlit app's **Crop Review (optional research)** page plays the exact
resampled four-second input, saves reviewer labels back to this queue, and
shows review progress. Reviewers can reopen rows and correct labels. The page
does not change the model or use the current split for final evaluation.

The later uploader-grouped 11-class run in `ELEVEN_CLASS_CANDIDATE_REPORT.md`
used local weak labels under an explicit research-only assumption after the
user requested training without manual review. It fixed known uploader split
overlap, but it did not turn clip tags into verified exact-crop labels. The
current split column in the review queue is retained for traceability only;
the new experiment manifest records its own global uploader split.

Before promoting any of its classes to validated recognition or replacing the
deployed checkpoint, independent real-mixture evaluation needs reviewed event
presence and timing, enough positive and negative source groups per class, and
a no-regression comparison. Weak labels and synthetic or diagnostic examples
alone do not establish those release claims.

No new dataset download or dependency installation was performed for this
audit. The source-specific licenses and attribution remain recorded in the
existing manifests and `reports/esc50/ESC50_LICENSE.txt`.
