# Blind listening handoff for the 34-file diagnostic cohort

The original files and 16 kHz mono analysis copies are local under Git-ignored `data/raw/real_collection_50_v1/`. The tracked 34-row roster provides hashes and relative paths but **not the audio bytes**. Before a collaborator uses the review UI on a different checkout, transfer the 34 files privately with their relative paths and verify hashes. Review consent/privacy before sharing files that contain conversation or other people. Do not commit the raw recordings.

From the repository root in the existing Python environment:

```powershell
python -m scripts.real34_review_workflow init
python -m streamlit run app.py
```

Choose **34-Recording Blind Review**. Enter a stable reviewer ID, play each recording and write the main sound in your own words (or `Unknown`), other sounds and approximate `label, start, end` lines. The page shows neutral `R34-*` IDs and does not show the source filename, supplied labels, planned category or model predictions. Submit moves to the next item; selecting a completed ID allows a correction. Both submissions remain in separate, append-only `data/raw/real_collection_50_v1/review_34_history_v1.jsonl`. The review order is deterministic and the playback audio hash is checked. The existing 50-pilot annotation history is untouched.

Check progress or export a review snapshot:

```powershell
python -m scripts.real34_review_workflow status --reviewer REVIEWER_ID
python -m scripts.real34_review_workflow export --reviewer REVIEWER_ID --output artifacts/real34_review/REVIEWER_ID_latest_v1.jsonl
```

The export is a **single-reviewer account**, never adjudicated truth. Use two reviewers who have not seen model predictions. If a reviewer has seen predictions for a clip, they must check the disclosure box; do not call that decision blind. Later adjudication must preserve both independent event histories and decide actual class mapping, verified absences and source timing before formal metrics. This cannot restore untouched final-test status to the 34 recordings.
