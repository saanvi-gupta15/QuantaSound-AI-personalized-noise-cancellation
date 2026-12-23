# QuantaSound 50-study: ten Vehicle horn files, technical intake

**Status:** Ten user-labeled Vehicle horn recordings were assigned to `QS50-011`–`QS50-020`. The file names retain the contributor's horn-type descriptions. They are now an **exposed preliminary diagnostic subgroup** because broad and focused predictions were run; they are not an untouched final-test cohort. The user's labels are the reference for this diagnostic. Independent review and verified absences of other classes are not documented.

| Study ID | User-supplied original filename / horn type | Decoded duration | Technical note |
| --- | --- | ---: | --- |
| `QS50-011` | `single honk.mp3.mpeg` | 11.064 s | Decoder warning; decoded peak > 1.0 |
| `QS50-012` | `short car horn.mp3.mpeg` | 11.064 s | Decoder warning |
| `QS50-013` | `multiple honk.mp3.mpeg` | 11.112 s | Decoder warning |
| `QS50-014` | `motorcycle horn.mp3.mpeg` | 10.824 s | Decoder warning |
| `QS50-015` | `auto rickshaw hornn.mp3.mpeg` | 10.416 s | Decoder warning |
| `QS50-016` | `multiple car horn.mp3.mpeg` | 11.712 s | Decoder warning |
| `QS50-017` | `long car horn.mp3.mpeg` | 10.056 s | Decoder warning |
| `QS50-018` | `distant car horn.mp3.mpeg` | 10.632 s | Decoder warning; relatively low level |
| `QS50-019` | `bus horn.mp3.mpeg` | 11.856 s | Decoder warning |
| `QS50-020` | `truck horn.mp3.mpeg` | 12.264 s | Decoder warning |

All ten originals are decodable **48 kHz stereo, 320 kb/s MP3**. Each has a distinct SHA-256 hash, with no exact match to the prior Siren batch or to hashes found in 14 local JSONL manifest files (26,580 rows). This does not prove that source events are independent after transcoding. All ten produced a `Header missing / Invalid data found when processing input` decoder warning, though each decode completed. The original exports should be retained for a later integrity check; the warning did not prevent the analysis WAVs or inference from working.

Bit-identical neutral copies were stored under Git-ignored `data/raw/real_collection_50_v1/originals/`; separate **16 kHz mono PCM16** WAVs were stored under `data/raw/real_collection_50_v1/analysis_16k_mono/`. All copied-original and derivative hashes and all WAV headers were verified. The Downloads originals were not edited or moved. The private working tracker and append-only intake history record the user-supplied Vehicle horn label and each subtype, file hashes, conversion recipe and prediction exposure. The tracked 50-slot template was not changed. Recorder, exact capture date/session, general environment and privacy metadata have not been supplied.

The trained class tested for both profiles is `/m/0912c9` (`Vehicle horn, car horn, honking`). Neither profile is claimed to distinguish the ten named horn subtypes. AudioSet has a distinct `Air horn, truck horn` class (`/m/05x_td`) that neither profile trained; formal mapping of `QS50-020` therefore remains a taxonomy question despite the user's correct *truck horn* description. For model results, see `QS50_HORN_PRELIMINARY_EVALUATION.md` and its CSV/JSON exports.
