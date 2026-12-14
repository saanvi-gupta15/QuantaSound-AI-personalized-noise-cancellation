# Experimental three-sound detector

The CNN and Random Forest files here were trained in this repository from
random initialization on Train, Siren, and Screaming labels. They contain no
downloaded model weights. Three supplied MP3 files contributed training
windows; the audio files themselves are not distributed. Public training and
held-out examples came from ESC-50 and selected FSD50K recordings.

Use `python -m scripts.evaluate_three_sound_composite PATH_TO_AUDIO` to scan
WAV, MP3, MP4, or M4A audio in overlapping four-second windows. The script
uses Random Forest outputs for Train and Screaming, and the CNN output for
Siren. The JSON report is written under ignored `artifacts/` by default.
The app includes these outputs in separate columns of its whole-clip scan;
they are never substituted into the existing classifier or Rayna handoff.

These are **experimental weights**, not the app classifier. They improved
held-out isolated-clip F1, but still missed Train in a previously supplied
speech/music/train microphone mixture. The three MP3s used for training
cannot measure generalization; they require new source recordings for that.
See `docs/THREE_SOUND_RECOGNITION.md` and
`reports/three_sound/composite_assessment.json` for the exact results and
limitations. No ANC or source separation capability is included.
