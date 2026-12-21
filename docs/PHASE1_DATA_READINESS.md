# Phase 1 — Data readiness audit

## Decision

**Not ready for supervised mixed-sound training or the Siren–Music separation
pilot.** The local source inventory is usable as a candidate pool, but exact
four-second crop presence has not been human-reviewed, and uploader identities
cross current splits. Do not treat this phase's source labels as crop-level
truth or infer negatives from missing tags.

The deployed 527-output checkpoint and the previously captured Checkpoint 1
artifact were not changed. No source audio was modified; no dependency, dataset,
or mixture was downloaded or generated.

## Audited inventory

The audit covered `esc50_source_recordings.jsonl`, `fsd50k_focus.jsonl`, and
`three_sound_experiment.jsonl`. It ignored synthetic mixtures and user-provided
training clips, then deduplicated FSD50K rows on the underlying Freesound source
ID.

| Result | Count |
| --- | ---: |
| ESC-50 unique Freesound sources | 1,426 |
| FSD50K unique Freesound sources | 1,317 |
| Global unique source IDs | 2,743 |
| Duplicate rows collapsed across the overlapping FSD50K manifests | 1,235 |
| ESC-50/FSD50K source ID collisions | 0 |
| Source ID split conflicts | 0 |
| Source group split conflicts | 0 |
| Distinct uploaders represented in more than one split | 217 |
| ESC-50 uploaders represented in multiple splits | 174 |
| FSD50K uploaders represented in multiple splits | 12 |
| Uploader identities present in both datasets | 133 |
| Exact crop positives human verified | 0 |
| Exact crop negatives human verified | 0 |

The manifests have distinct source IDs, but uploader identity overlaps. This
can leak recording style and uploader-specific characteristics across splits.
The source-level manifest has per-dataset uploader overlap counts; split
assignment must be rebuilt by uploader/session before a new final evaluation.
This can change the available per-class support and may make a class too small
for a train/validation/test experiment.

## Eleven-class candidate counts

Counts below are unique source IDs with a dataset-level candidate label, by
current split. **Every listed crop remains unknown pending review.** Trusted
crop positives and verified crop negatives are zero for every class.

| Class | Train candidates | Validation candidates | Test candidates |
| --- | ---: | ---: | ---: |
| Speech | 102 | 23 | 62 |
| Music | 121 | 20 | 39 |
| Siren | 75 | 16 | 46 |
| Train | 211 | 38 | 102 |
| Computer keyboard | 108 | 21 | 33 |
| Cat | 95 | 20 | 32 |
| Screaming | 181 | 37 | 107 |
| Vehicle horn | 23 | 8 | 6 |
| Engine | 18 | 7 | 9 |
| Rain | 26 | 4 | 10 |
| Vacuum cleaner | 14 | 7 | 9 |

These are not validated labeled counts. FSD50K tags are clip-level and its
selected crop is chosen by maximum RMS; ESC-50 labels describe a five-second
clip while the classifier consumes four seconds. A crop can omit a transient
event. Validation and test counts must not influence training sampling,
augmentation or class weights. The class imbalance is substantial: examples
for rare outputs such as Engine, Rain, Vacuum cleaner and Vehicle horn are
limited, even before uploader-disjoint reassignment.

## Crop review and label states

`phase1_crop_review_queue_v1.csv` has one row per unique source, with audio
path, crop timing, candidate labels and empty reviewer fields. Reviewers should
listen to the exact model crop and set each target to `present`, `absent`, or
`uncertain`, with reviewer and notes. A source-level tag alone is not enough to
mark a crop positive. A class absent from a source manifest is not a verified
negative. Only adjudicated `present`/`absent` labels may become trusted crop
targets; leave ambiguous clips unknown.

Current counts per split therefore mean *candidate positives*, not usable
supervised targets. The prepared proposal records these as
`unknown_pending_human_crop_review`, with empty trusted-positive and
verified-negative arrays.

## Siren–Music separation feasibility

Current FSD50K single-focus-label candidate counts are:

| Source label candidates | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Siren | 56 | 9 | 33 |
| Music | 120 | 19 | 28 |

There are **zero** crop-presence-verified and **zero acoustically isolated
verified** candidates for either source. A one-focus clip can still contain
other sounds, and the crop may not contain the annotated sound. Those counts
are not sufficient evidence to train a separator with clean aligned targets.
The pilot is blocked until listening review establishes suitable isolated
source clips in uploader-disjoint groups. The eventual mixture targets can be
made from those reviewed stems, with complementary masks or a mixture
consistency projection enforcing that the estimated Siren and Music sum to
the input mixture.

## Data strategy for Phase 2

1. Human-review exact four-second crops using the provided queue. Keep
   `present`, `absent`, and `uncertain` separate; do not convert weak missing
   tags to negatives.
2. Reassign whole Freesound uploaders (and known sessions) to globally
   disjoint train, validation and test groups. Preserve original benchmark
   folds in a separate benchmark report; do not describe the current grouped
   ESC-50 split as official fold evaluation.
3. Use training groups only to balance the 11 output classes, cap repeats per
   source, and choose mixture recipes. Preserve single examples alongside
   two- and three-source mixtures.
4. Freeze validation/test source groups and mixture recipes before any model
   selection. The separate real-mixture collection remains its own milestone:
   80 overlapping, 20 single-sound and 10 quiet/unknown recordings. Previously
   inspected recordings are excluded from that untouched evaluation.
5. Begin the Siren–Music U-Net pilot only if crop review finds sufficient clean
   source-disjoint targets. Do not download UrbanSound8K or FUSS in this phase.

## Storage and compute

At audit time, raw source audio occupied about **1.67 GB** and the C: drive had
about **8.99 GB free**. The proposal and review queue contain metadata only;
source audio is referenced in place. No mixture storage was created. Keep the
next phase within the existing disk budget by benchmarking on CPU first and
generating only a capped number of temporary mixtures after label review.
Do not acquire UrbanSound8K (6 GB compressed) or FUSS (8.9 GB dry-mixture
archive) on this drive. Broad separation training needs external storage and
GPU access; this 8 GB RAM CPU-only machine is only suitable for small
resource-feasibility benchmarks.

Exact sizes, hashes, uploader overlap detail, per-class counts, and all
source-level proposal rows are in
`data/manifests/proposals/phase1_v1/phase1_data_readiness_v1.json` and
`phase1_sources_v1.jsonl`. Run the deterministic local audit with:

```powershell
python scripts/audit_phase1_data_readiness.py
```

The audit writes metadata proposals only. It does not listen to the audio,
download data, generate mixtures, or train a model.
