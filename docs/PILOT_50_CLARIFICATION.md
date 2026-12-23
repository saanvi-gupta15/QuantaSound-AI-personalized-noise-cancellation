# Clarifying the 22 unmapped pilot main labels

This is an extension of the existing 50-recording Streamlit pilot. It uses the
same exact four-second crop player and reviewer ID. It does not revise the
original annotations, freeze ground truth, or show classifier results.

From the repository root:

```powershell
python -m scripts.ground_truth_workflow pilot-clarify-init --reviewer SG
python -m streamlit run app.py
```

Choose **50-Recording Pilot**, enter reviewer ID `SG`, then choose **Clarify 22
main labels**. Each item displays its recording ID, your original main and
secondary wording, the original crop audio, lexical taxonomy suggestions and
a search box covering all 527 registry classes. The suggestions are based on
annotation words alone; they are not model predictions, verified labels, or
preselected answers. Listen before deciding.

Use **Match an existing taxonomy class** when one class genuinely fits; search
for any class by name or ID. Use **Propose a different class name** if the right
sound is outside the taxonomy; it is recorded as unresolved with your proposed
wording. Use **Leave unresolved** when uncertain. Use **Exclude from class
mapping** only with a reason, such as unusable audio or a non-sound response.
Saving advances to the next undecided recording. The selector permits revisiting
and correcting any decision, preserving every earlier revision.

The frozen, Git-ignored queue is
`data/manifests/ground_truth_v1/pilot_50_clarification_queue_v1.jsonl`. It
contains 22 distinct recording/source IDs, original annotation event IDs,
exact-crop audio paths and hashes, and the original wording. Its SHA-256 is
`02ed4cf9ef66996ba38b64fc5f6e234d2c7fd5b81ab185b8f82a01e41c9607b7`.
The queue is tied to the original annotation history SHA-256
`0cec463e86d588caa01214f169d9ebcb4156231d6985d945ac6b828e57590778`.
The separate append-only decision history is
`data/manifests/ground_truth_v1/pilot_50_clarification_history_v1.jsonl`.
Both files are ignored by Git because they contain your judgments. Back up
the history after completing the batch. The event schema is
`data/schemas/pilot_clarification_event_v1.schema.json`.

Check progress and, **after all 22 decisions**, generate the mapping report:

```powershell
python -m scripts.ground_truth_workflow pilot-clarify-status --reviewer SG
python -m scripts.ground_truth_workflow pilot-clarify-report --reviewer SG
```

The report writes `artifacts/pilot_50/clarification_mapping.jsonl`, `.csv`,
and `.summary.json`. It counts matched, unresolved, excluded and pending
recordings, and records the queue and decision-history hashes. Only the latest
decision per item appears in the report; all revisions remain in the separate
history. It contains no model predictions and does not automatically change
the previous evaluation or checkpoints. Any later re-evaluation should treat
these as one reviewer's clarified labels, not adjudicated ground truth.
