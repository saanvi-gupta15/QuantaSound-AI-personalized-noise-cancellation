# 50-recording human listening pilot

## Start and resume

The existing exact-crop review index contains **3,197 recordings** and **2,743 distinct underlying source IDs**. The fixed pilot selection is `data/manifests/ground_truth_v1/pilot_50_manifest_v1.jsonl`. It has 50 unique recordings and 50 unique source IDs, 25 from ESC-50 and 25 from FSD50K. All were selected from the existing experiment's **training** split; the validation and test entries remain outside this feasibility pilot. The manifest SHA-256 is `eb352798f2fd6b05e63162642e269b1be55122b7a6cc14e0daa09775128385a5`.

Selection uses seed `20261222`. Within each dataset, existing candidate tags define sampling strata, including a no-target-tag stratum. The code orders each stratum by SHA-256 of seed, dataset, stratum and review ID, visits rare strata first in round-robin passes, and admits only the first recording from each underlying source ID. It selects 25 per dataset, then alternates datasets in the listening order. The tags only help sample varied cases; they are **not shown in the pilot UI** and are not treated as verified crop labels. This deliberately balanced pilot does not estimate natural sound prevalence. Re-run `pilot-init` to verify the frozen manifest; it refuses to replace a changed selection.

From the repository root, in the existing Python environment:

```powershell
python -m scripts.ground_truth_workflow pilot-init
python -m streamlit run app.py
```

Choose **50-Recording Pilot** in the sidebar. Enter one stable reviewer ID and keep using it to resume. The page shows `0/50`, plays the exact four-second crop, and asks for your own main sound word or phrase, `Unknown` if unsure, and optional comma-separated other sounds. It has no predefined class picker, dataset tags, or model output. **Submit and next** appends the event and opens the next unfinished recording. Use **Continue or revisit a completed recording** to edit an earlier response; the correction gets a new revision and links to the prior event. The page offers provisional CSV and JSONL downloads.

The append-only local history is `data/manifests/ground_truth_v1/annotation_history_v1.jsonl` (ignored by Git). Each pilot event stores review and recording IDs, source ID, reviewer ID, UTC timestamp, main and secondary labels, revision, prior event ID, and whether the reviewer had already viewed a prediction. The pilot event schema is `data/schemas/pilot_annotation_event_v1.schema.json`. These events use the **same history** as the existing evidence-validation workflow, with a distinct `pilot_annotation` kind. The original independent review/adjudication events and rules remain unchanged. Only the latest pilot revision per reviewer enters an export; all earlier lines stay in history. Back up the ignored history file as you work.

## Export and diagnostic comparison

Replace `YOUR_ID` with the exact reviewer ID used in the page:

```powershell
python -m scripts.ground_truth_workflow pilot-status --reviewer YOUR_ID
python -m scripts.ground_truth_workflow pilot-export --reviewer YOUR_ID
python -m scripts.ground_truth_workflow pilot-compare --reviewer YOUR_ID --profile broad
python -m scripts.ground_truth_workflow pilot-compare --reviewer YOUR_ID --profile focused
```

By default, exports go to ignored `artifacts/pilot_50/annotations.jsonl` and `.csv`; comparisons go to `artifacts/pilot_50/comparison_broad.jsonl`/`.csv` and corresponding focused files. `--output PATH` can change the base filename. The export includes the existing `review_id`, `recording_id`, source/audio hashes, crop times and `final_labels: null`, so it can be joined to the evidence-validation index while remaining explicitly `pilot_single_review_unverified`. It **does not** feed the frozen ground-truth evaluator or promote a class status.

The comparison reports each submitted free-text label, conservative mapping to an AudioSet class ID when possible, the selected model's thresholded candidates and individual scores, missing mapped labels, unsupported-by-profile labels, other model candidates, mismatches and `Unknown` rows. Broad and focused reports stay separate. The comparison checks each source-audio hash before inference. A free-text label that cannot be mapped is listed as unmapped; it is never silently treated as a verified negative. A model candidate not mentioned by one listener is not automatically a false positive. The report is for workflow diagnosis, **not accuracy measurement**.

## Limits and tested behavior

One self-declared reviewer cannot establish independent ground truth. Exact-crop labels, event times, inter-reviewer agreement and adjudication are still pending. The 50-case pilot is intentionally small, class-stratified and train-only. It cannot justify population performance, threshold calibration or real-world recognition claims. The existing checkpoints, taxonomies and historical metrics are unchanged.

Tests submit `Unknown`, advance, revisit, correct and resume through the Streamlit form using a temporary history file. They also check export, a model comparison, frozen selection, source uniqueness, audio hashes and pilot schema, then confirm the real ignored history was untouched. The live Streamlit page was checked with a preview reviewer ID: it showed `0/50`, the first audio player and free-text form, with no model predictions. **No human annotation has been entered by the implementation or its tests.**
