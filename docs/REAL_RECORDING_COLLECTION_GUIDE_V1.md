# Practical guide: collect the 110 QuantaSound real recordings

Use this with the frozen `recording_design_110_v1.csv`, the existing `recording_log_110_v1.csv` template, `REAL_COLLECTION_PROTOCOL_V1.md`, and `FINAL_ML_EVALUATION_PROTOCOL_V1.md`. **Every one of the 110 slots is an untouched final test recording.** This guide neither creates nor assigns sound labels. A slot's target is a capture intention; the actual WAV and two independent reviewers determine its ground truth. Codex, filenames, planned environments, ESC-50/FSD50K tags and model predictions must never fill in a label.

## 1. Prepare the private working area

From the repository root in Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force data\raw\real_collection, data\manifests\real_collection_v1 | Out-Null
if (-not (Test-Path data\manifests\real_collection_v1\recording_log.csv)) {
    Copy-Item data\manifests\proposals\real_collection_v1\recording_log_110_v1.csv data\manifests\real_collection_v1\recording_log.csv
}
python scripts/audit_real_collection.py
```

The copied log is Git-ignored. Never overwrite it after entering data. Keep a separate restricted consent ledger and secure backup. The initial audit should say `recorded: 0`, `missing_recordings: 110`, `ground_truth_assigned: false`. The frozen design hash is checked automatically. Do not edit the tracked design CSV to improve apparent support after collection starts.

## 2. Choose a slot and record its **aim**, not its answer

Read the matching `planned_id` in `recording_design_110_v1.csv`:

| Slots | Intended capture | Important qualification |
| --- | --- | --- |
| `QSREAL1-001`–`080` | Odd IDs aim for two concurrent sources; even IDs aim for three or more | The count and categories must later be verified from the audio. |
| `QSREAL1-081`–`100` | Odd IDs aim for Siren (`/m/03kmc9`); even IDs aim for Vehicle horn (`/m/0912c9`) | Ten intended independent recordings per class. Incidental sounds are not ignored. |
| `QSREAL1-101`–`110` | Odd IDs aim for quiet; even IDs aim for unfamiliar sound | Quiet and unfamiliar status require listening review. |

The CSV's `planned_environment` is a suggestion. Change the **actual capture site before recording** if needed to find a natural siren or vehicle horn; put the actual coded site and reason in the private log. Do not play existing ESC-50/FSD50K files, synthetic fixtures or a repeated source through a speaker and call it a new real-world recording. Do not recapture the same event in another slot merely to reach a quota. If the audio does not contain the intended sound, retain it honestly and report the support shortfall; do not label it from the slot or replace it after viewing predictions.

## 3. Capture and retain the original audio

- Record **10–30 seconds** of uncompressed PCM WAV, preferably **48 kHz, 16-bit or 24-bit, mono or stereo**. The intake audit accepts native rates from 16–96 kHz and warns when the rate is not 48 kHz. Keep original channels, rate and bit depth; only make a separate 16 kHz mono analysis derivative later with a recorded conversion recipe and original hash.
- Use a new capture session for every planned ID. Vary day, position, device and source events where possible. Keep the microphone path and settings consistent within a take. Disable device ANC, noise suppression and automatic gain control when possible, and log any setting you cannot disable.
- Avoid clipped peaks, wind overload and handling noise. Listen to the file after capture. Do not trim or normalize the original to make a target easier to hear; preserve the recorded WAV and its hash. A changed file is a new version, not the same original.
- Record only where permission and privacy conditions are met. Avoid identifiable conversations and private activity without appropriate consent. Keep participant names, phone numbers and exact private locations out of the Git repository and shared logs. Store a `consent_record_id` that points to a restricted ledger held by the collector. Set `privacy_review=cleared` only after checking the WAV and consent record.

## 4. Give the recording stable IDs and a neutral filename

Use a unique `session_id` for each slot, such as `S081`, and a stable device code, such as `D01`. The filename is exactly:

```text
QSREAL1-081_S081_D01.wav
```

It contains `planned_id`, `session_id` and `device_id` separated by underscores. Each ID component uses only letters, digits or hyphens. **Never put `siren`, `horn`, `quiet`, a true label or a person's name in the filename.** Save the original directly under `data\raw\real_collection\`.

In the private log, enter `source_ids` as semicolon-separated stable codes **only when the physical source is known**, for example `QS-SRC-081-A;QS-SRC-081-B`. Use the same code if the same physical source/event appears again; the audit will flag reuse. Do not invent a source ID for an uncontrolled source you cannot identify—leave it blank and explain the uncertainty in `notes`. A unique session ID alone cannot prove that a siren, vehicle or other source was independent of every prior recording.

## 5. Complete the private log for each incoming WAV

In `data\manifests\real_collection_v1\recording_log.csv`, fill the one existing row for that `planned_id` (do not add another row). Enter `collection_status=recorded` only after the file is saved. The essential fields are:

| Field | Example or rule |
| --- | --- |
| `file_name` | `QSREAL1-081_S081_D01.wav`, matching the actual file and IDs |
| `session_id`, `device_id`, `microphone_id`, `location_code` | Stable coded IDs; the session is unique in this cohort |
| `source_ids` | Semicolon-separated known physical source/event IDs; blank if genuinely unknown |
| `environment_notes` | Actual setting, distance, microphone placement, foreground/background, device processing and any change from the planned site—**not a verified label** |
| `recorded_at_local` | ISO 8601 timestamp **with offset**, e.g. `2026-12-23T12:00:00+05:30` |
| `duration_s`, `sample_rate_hz`, `channels` | Measured from the original WAV, not guessed |
| `audio_sha256` | SHA-256 of the original WAV bytes |
| `consent_record_id`, `privacy_review`, `collector_id` | Restricted consent reference, `cleared` after review, coded collector |

PowerShell computes the original file hash:

```powershell
(Get-FileHash -Algorithm SHA256 data\raw\real_collection\QSREAL1-081_S081_D01.wav).Hash.ToLower()
```

The private log describes provenance and format. **It has no ground-truth class column.** Do not copy `preselected_class_id` from the design into an annotation file.

## 6. Run the automatic intake audit after each file

```powershell
python scripts/audit_real_collection.py
```

For each `collection_status=recorded` row, the existing audit checks the fixed 110 IDs and design hash, source IDs against existing experiment manifests, reused sessions/sources, duplicate WAV hashes, path and neutral filename, required metadata, time-zone-stamped capture time, file SHA-256, readable **16/24-bit PCM** content, mono/stereo channels, 10–30-second duration, a 16–96 kHz native sample rate, logged-versus-actual duration/rate/channels, and privacy clearance. It warns if 48 kHz was not used, if more than 0.1% of decoded samples reach full scale, or if source identity is unknown. `validated_recording_ids` lists rows with no blocking issues. `ready_for_annotation` becomes true only when all 110 recorded rows pass; individual validated rows can be assigned to independent listeners earlier. `ground_truth_assigned` is always false: this command reads audio and metadata but makes **no sound-category decision**.

Fix a metadata typo in the private log and rerun the audit. Do not overwrite an original WAV to hide a failed take; preserve its hash and explain any replacement **before** predictions are opened. The audit cannot verify consent authenticity, acoustic source identity, the actual number of concurrent sounds, whether an intended category is audible, or whether a quiet clip is truly free of supported sounds. Human review handles those questions.

## 7. Obtain independent labels and freeze evaluation

Give reviewer A and reviewer B the anonymized audio IDs and WAVs **without** the design target column, dataset tags, model predictions or each other's answers. Use the existing `annotation_template_v1.csv` as their event-level form, stored in separate private reviewer files. For each exact four-second evaluation window and each relevant trained class, record definite present, definite absent, uncertain or not assessable, plus audible start/end times and other sounds. A missing mark is unknown, never a negative. Keep every revision as a new timestamped row or append-only event; do not erase the first review. A third reviewer adjudicates differences and ambiguous cells, still without model predictions. Preserve both originals and the final decisions.

Before opening any final model output, freeze and hash the collected recording roster, source/session audit, original WAVs, reviewer and adjudication histories, exact-window class masks, profile checkpoint hashes, thresholds and analysis plan. The 110 recordings are never a threshold-validation set. Any threshold calibration needs the **separate** reviewed `real_validation_v1` cohort specified in `FINAL_ML_EVALUATION_PROTOCOL_V1.md`. Evaluate broad and focused profiles separately. If verified support is below a protocol floor, report **inconclusive**—not a forced pass, fail or automatically generated label.
