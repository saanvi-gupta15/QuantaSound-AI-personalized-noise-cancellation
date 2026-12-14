# Trying a mixed recording in QuantaSound

Open the app, upload one WAV, MP3, MP4, or M4A recording, and choose **Analyze
whole audio**. The page scans the entire file in overlapping four-second
windows every two seconds. The first classifier provides scores for 47 trained
ESC-50-mapped classes. The separate experimental detector contributes Train,
Siren, and Screaming; Train and Siren overlap the first classifier, giving 48
distinct scored classes in the current installation. The 527-class taxonomy
is a registry, not 527 trained recognizers.

The results list every class that crossed its own validation threshold in at
least one window, with the number of windows and the source model shown
separately. Window counts are not numbers of distinct sound events. Scores
from the two models are uncalibrated and cannot be compared directly. The
timeline shows which candidates appeared at each point in the clip. No audio
is separated or cancelled.

Type the sounds you hear into **Compare with the sounds you actually hear**,
separated by commas. Each entered sound is shown as **Flagged**, **Missed**,
or **No trained output**. Short descriptions such as `keyboard`, `typing`,
`talking`, and `scream` map to their installed class names. Other predicted
labels are displayed as candidates, not automatically counted as false
positives; an omitted sound may still be audible.

The current models have no trained Music or Speech outputs. A mixed
keyboard/music/siren recording previously produced Siren plus unrelated Cat,
Baby cry, and other candidates; keyboard was missed and Music was unsupported.
A speech/music/train recording still missed Train and produced a Laughter
candidate. These are observed failures, so the page does not claim reliable
recognition of arbitrary mixtures. A source may also be too quiet to detect.

The downloadable JSON includes the whole-clip windows, separate model scores,
and any user-entered comparison. The original first-four-second classifier
result remains in the report for the existing team handoff and is not changed
by this app-only scan.

The same scan can be run without the app:

```powershell
python -m scripts.evaluate_full_clip "PATH_TO_MIXED_AUDIO.mp3" --expected keyboard --expected music --expected siren
```

The script writes its detailed report under ignored `artifacts/` by default.
