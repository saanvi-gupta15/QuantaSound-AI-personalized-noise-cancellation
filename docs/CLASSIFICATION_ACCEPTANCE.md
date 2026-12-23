# Recognition acceptance and claim policy

## Current decision

The 527-class taxonomy is a versioned vocabulary, not a set of trained or validated capabilities. The deployed seed-42 CNN has training evidence for 47 mapped ESC-50 classes. All registry entries remain `recognition_validated=false`. The app and Rayna-facing JSON show scores as **research candidates** and keep automatic control disabled.

On 383 held-out isolated ESC-50 clips, the CNN exceeded the declared Random Forest baseline on micro F1 and mean average precision. On 150 held-out **synthetic mixtures**, micro F1 is much lower. A synthetic white-noise stress signal can receive an ESC-50 class candidate. On one user-supplied real microphone mixture, `Train` was missed in every diagnostic window and `Laughter` was falsely reported in three windows. These findings do not support dependable open-world, natural-mixture or live-device recognition claims.

## Code and experiment acceptance achieved in this branch

- Canonical AudioSet class order is checked against the checkpoint; untrained classes are masked from inference.
- Dataset provenance, license, mapped labels, original source groups and split membership are recorded. Synthetic mixture stems, gains, crop starts and SNRs are retained locally.
- Training starts from random initialization, saves optimizer state and thresholds, and evaluates the same grouped held-out split as the Random Forest baseline.
- The prediction adapter emits stable class IDs, scores for all trained classes, multiple thresholded candidates, sample rate and model/taxonomy versions. It conforms to `data/schemas/sound_context.schema.json`.
- Near silence yields `status=silence` and no label. No ESC-50 source recording in the current manifest falls under the guard.
- The shared app gives raw audio playback, waveform, spectrogram, scores, taxonomy search, inference timing and a classification-only export.

## Prospective gate for a validated class

The 110-recording provisional research study has a separate, weaker evidence
floor and scoped metrics in `REAL_STUDY_ACCEPTANCE_DESIGN_V1.md`. Its minimum
ten positive recordings per assessed class does **not** replace the following
registry-promotion gate or automatically set `recognition_validated=true`.

Before any class is marked `recognition_validated=true`, freeze the model, class mapping, thresholds and acceptance criteria, then evaluate on **new independent recordings** from the intended microphone/environment, including real overlapping sounds and quiet/unknown examples. A proposed starting gate is at least 20 positive recordings from distinct source groups and at least 100 relevant negatives for each class, with measured precision at least 0.80, recall at least 0.70, and no hidden failure mode in the reviewed errors. Report uncertainty intervals and the actual support. Ayantika and Saanvi should approve the class-level evidence and capability description before a registry promotion. These numbers are prospective research criteria, not results achieved by the present ESC-50 experiment.

Unlabeled sounds cannot be treated as confirmed negatives. The current ESC-50 labels describe one benchmark category per source clip; synthetic mixtures add known component labels but do not reproduce all natural soundscapes. A class score cannot certify a source waveform, a correlated ANC reference, or cancellation quality. Rayna must verify those separately.
