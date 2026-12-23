# QuantaSound 50-study: first ten Siren files, technical intake

**Intake date:** 23 December 2026. **Status:** 10 files received and assigned to `QS50-001`–`QS50-010`; **0 independently verified eligible Siren recordings** under `REDUCED_REAL_WORLD_STUDY_PROTOCOL_V1.md` so far. No model prediction or threshold tuning was run.

The contributor states that all ten were captured on 23 December 2026, are separate recordings, and have Siren as their ground-truth label. That assertion is retained in the private intake history as **user-supplied ground truth**. It is not recorded as a second, independent listener's verification. At the contributor's request, no further listening review has been requested. This means the protocol's independent-label requirement remains unmet, and whether each recording is truly *single-sound* remains unestablished. The descriptive filenames must not be shown to a blinded reviewer if the study later obtains one.

| Study ID | Supplied original filename | Decoded duration | Technical note |
| --- | --- | ---: | --- |
| `QS50-001` | `fire engine siren.mp3.mpeg` | 10.752 s | Decoder warning |
| `QS50-002` | `wailing emergency siren.mp3.mpeg` | 14.136 s | Decoder warning |
| `QS50-003` | `siren with faint traffic.mp3.mpeg` | 10.512 s | Decoder warning; decoded peak > 1.0 |
| `QS50-004` | `ambulance siren 2.mp3.mpeg` | 11.304 s | Decoder warning; decoded peak > 1.0 |
| `QS50-005` | `police siren.mp3.mpeg` | 13.296 s | Decoder warning |
| `QS50-006` | `ambulance siren 1.mp3.mpeg` | 10.656 s | Decoder warning |
| `QS50-007` | `two tone ambulance.mp3.mpeg` | 10.536 s | Decoder warning |
| `QS50-008` | `distant ambulance siren.mp3.mpeg` | 10.896 s | Decoder warning |
| `QS50-009` | `siren with outdoor ambience.mp3.mpeg` | 11.016 s | Decoder warning |
| `QS50-010` | `european style emergency siren.mp3.mpeg` | 11.496 s | Decoder warning |

## Checks completed

- All ten files exist, contain decodable **48 kHz stereo, 320 kb/s MP3**, and yielded 10.512–14.136 seconds of audio. The `.mp3.mpeg` extension is unusual but the actual content is MP3. All ten original SHA-256 hashes are distinct. An exact-hash search across 14 local JSONL manifest files (26,580 rows) found no match. Exact hashes and a low pairwise waveform correlation do **not** prove independent source events or absence from a prior dataset after transcoding.
- Every file produced one `Header missing / Invalid data found when processing input` decoder warning, despite a successful decode exit. Retain the originals; request the recorder's untouched native export or investigate the transfer before treating bitstream integrity as fully cleared. The two peak flags concern decoded floating-point samples and may create clipping in a PCM16 analysis copy; they require an audio quality decision, not an automatic content label.
- Bit-identical neutral copies were stored under ignored `data/raw/real_collection_50_v1/originals/`. Separate **16 kHz mono PCM16** analysis WAVs were generated under `data/raw/real_collection_50_v1/analysis_16k_mono/`. All copied-original and derivative hashes rechecked, and all ten WAV headers passed format validation. The original Downloads files were not edited or moved.
- A private working tracker and append-only intake history are in ignored `data/raw/real_collection_50_v1/`. The tracked 50-slot template is unchanged. The ten slots read `user_ground_truth_only_no_independent_review` and `pending_protocol_eligibility`; the other 40 remain `unrecorded`. No checkpoint, threshold, split, annotation history or historical metric changed.

## Missing evidence before the frozen study can count these as eligible

1. Device/recorder and native export format; capture time or session codes, general environment, and consent/privacy status. The contributor says the events were separate, but no source/session ledger yet documents them.
2. Resolution of the decoder warnings and the two peak flags to establish usable originals.
3. Under the **current** 50-study protocol, independent verification that Siren is present and that each is an eligible single-sound recording, including any other audible sounds. The contributor has declined additional review. Without changing the protocol transparently, these ten can be reported as contributor-labeled test material but **cannot be counted as independently verified Siren support**.

No prediction was inspected. The 50-study cohort remains prospective and incomplete.
