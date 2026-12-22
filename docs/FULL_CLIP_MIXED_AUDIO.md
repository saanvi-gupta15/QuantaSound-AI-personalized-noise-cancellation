# Whole-recording sound recognition

The app and `scripts.evaluate_full_clip` now use the same existing recognition
service. Choose the **broad** profile for the frozen 527-head checkpoint with
47 trained ESC-50 classes, or the **focused** profile for the existing 11-output
uploader-grouped research checkpoint. One profile is selected per scan. Each
four-second window produces independent class scores and all detections above
saved validation thresholds. Windows start every two seconds, with a final
window covering the end of the recording. Window counts are not event counts.
The JSON records the original audio ID, model version, checkpoint SHA-256,
per-window start/end, class-ID scores and detections.

Both profiles are unvalidated on independent real mixtures. Scores are
uncalibrated and cannot be compared across profiles. A class prediction does
not provide its isolated waveform or an ANC reference. The older three-sound
detector remains available as a separate legacy comparison when the CLI's
`--legacy-three-sound-comparison` flag is supplied.

```powershell
streamlit run app.py
python -m scripts.evaluate_full_clip sample.wav --profile broad --output artifacts/scan_broad.json
python -m scripts.evaluate_full_clip sample.wav --profile focused --output artifacts/scan_focused.json
```

A post hoc synthetic-mixture breakdown is in
`reports/esc50/heldout_mixture_metrics_by_source_count.json`. It reports
separate two-, three- and four-source results for the unchanged broad
checkpoint. The existing historical result file remains unchanged. Natural
mixed-audio accuracy requires the new adjudicated real-recording collection.
