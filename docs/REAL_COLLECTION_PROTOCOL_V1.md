# New-session real recording protocol v1

For the collector's step-by-step workflow and incoming-WAV checks, use
`REAL_RECORDING_COLLECTION_GUIDE_V1.md`.

## Scope and embargo

Collect 110 new recordings: 80 with overlapping events, 20 primarily single
sound, and 10 quiet, unfamiliar or ambiguous. This is an initial independent
research evaluation set, not evidence of universal recognition. Give every
recording a new session, location code and device ID. Do not use these files
for model training, threshold selection, recipe design or architecture
selection. Keep them outside the existing ESC-50/FSD50K experiment manifests.
Use the prospective slot assignments and scoring rules in
`REAL_STUDY_ACCEPTANCE_DESIGN_V1.md` and
`data/manifests/proposals/real_collection_v1/recording_design_110_v1.csv`.
The final numerical acceptance definitions and freeze checklist are in
`FINAL_ML_EVALUATION_PROTOCOL_V1.md` and
`FINAL_ML_EVALUATION_FREEZE_CHECKLIST_V1.md`.
The planned slots are in
`data/manifests/proposals/real_collection_v1/recording_log_110_v1.csv`.
The tracked log is a collection plan; all 110 rows currently say `not_recorded`.
Copy it to `data/manifests/real_collection_v1/recording_log.csv` before
collection and fill that ignored, restricted working copy. Audit it with
`python scripts/audit_real_collection.py`.

## Capture settings

Record 10–30 seconds per scene as uncompressed PCM WAV, preferably mono or
stereo at 48 kHz, 24-bit or 16-bit. Preserve the original channels and sample
rate. Make a separate 16 kHz mono derivative for the classifier only after
capture; keep its source hash and conversion settings. Disable device noise
suppression, automatic gain control and built-in ANC where the device permits.
Do not clip; check a short test capture on headphones. Record the manufacturer,
model, microphone path, firmware or OS audio settings, physical placement and
distance. Use several devices and microphones where available. A phone or
laptop microphone is acceptable if its settings are logged. Name files
`QSREAL1-001_<session-id>_<device-id>.wav` through `QSREAL1-110_...`;
never encode a true label in the filename.

For each capture, log local time and time zone, session ID, coded location,
collector, device and microphone IDs, source IDs if controlled, duration,
sample rate, channels, WAV SHA-256, environment conditions and consent record
ID. A session groups recordings made in one place and period with the same
sources and device setup. A changed filename does not create an independent
session. Keep location names and participant identities in a restricted
consent ledger, separate from the research manifest.

## Coverage plan

The 110-slot log cycles through home, office/classroom, household/kitchen,
street, transport platform, inside transport, park/nature, public space,
mechanical workshop, music setting and rain/weather. Collect across different
rooms, days, devices, distances, source combinations, recording levels and
foreground/background roles. The 80 overlap slots should include two and
three simultaneous events where they occur naturally, without scripting every
clip to the same pair. Include human activity, transportation, household,
nature/weather, mechanical, music and public-space scenes. The 20 single slots
preselect Siren and Vehicle horn, ten intended independent recordings each.
The older suggested environments may be changed before capture to sites where
the target can naturally occur; log the actual site and any change. The 10
quiet/unfamiliar slots target five quiet and five unfamiliar recordings.
These are capture aims, not verified labels; listeners decide from the audio.

## Consent, privacy and storage

Obtain appropriate permission for controlled participants and sites before
recording. Do not capture identifiable conversations or private activities
without appropriate consent. In public settings, choose scenes that avoid
identifiable speech where practical; stop or discard a capture if privacy
cannot be protected. Store original WAVs in restricted local storage and
avoid including voice identity or exact private location in shared manifests.
Keep a consent/permission record ID and retention decision. Review dataset
licenses and institutional requirements before any redistribution. The log
has no participant names. Estimate storage before capture: 110 × 30 s of
48 kHz 24-bit mono PCM is about 0.48 GB, roughly double for stereo, plus
backups and derivatives. Confirm free space before collection.

## Annotation and evaluation

Use `annotation_template_v1.csv` for independent event-level logging, or
extend the append-only review workflow to these files. Two listeners mark each
target class as definitely present, definitely absent, uncertain,
inaudible/ambiguous or not assessable, with event start/end times when
possible. Also record other audible sounds. A third person adjudicates.
Preserve both independent decisions and every correction. Use the session,
source, location and device metadata to check for overlap with training and
validation material. Exclude any familiar or previously inspected recording
from the untouched set. Freeze the recording list, labels, model versions,
thresholds, metrics, and exclusion rules before opening model predictions.
Only then evaluate once, reporting class support, errors and uncertainty.
