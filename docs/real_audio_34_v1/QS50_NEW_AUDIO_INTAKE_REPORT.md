# QS50 new-audio intake

Fourteen user-supplied, user-labelled MP3s were copied without altering the originals. The user confirmed that the 11 mixtures were captured with sounds occurring together in one microphone recording and that “ambulance” means an audible siren. The exact capture date, device and session IDs were not supplied for this batch. Independent second-review status and exact source timing remain undocumented.

| ID | Original filename | Decoded seconds | Peak before PCM conversion | Original SHA-256 |
|---|---|---:|---:|---|
| QS50-021 | mixture motor engine + ambulance.mp3.mpeg | 9.912 | 0.828 | `969594a1d006908ac39310eb4a1c173adc06ea81111b042a97c0414d009f870e` |
| QS50-022 | mixture dog+conversation.mp3.mpeg | 11.496 | 0.946 | `065abd5d010e3b9cb10b942c52aefdf95ac3428d5105fd60a4003ba1d0d87223` |
| QS50-DIAG-001 | pressure cooker whistle.mp3.mpeg | 10.656 | 0.236 | `cfcbfe810a2ce86578d45428e469cce25725ba8902b97429c22e0e5e3d662819` |
| QS50-023 | mixture horn + rain.mp3.mpeg | 10.656 | 0.979 | `06ee3b368384619bf3ad35b7cf501c19f5644e93426f4180bbfdd30cd7606e09` |
| QS50-DIAG-002 | door creaking.mp3.mpeg | 10.872 | 0.491 | `e6896627c40c3c27c86c079ad9e41a4e458eeec3881af8dfb511e00a2f5b52bc` |
| QS50-024 | mixture horn + traffic noise.mp3.mpeg | 12.216 | 1.231 | `b3f08f55bec3280fb7ba49ae0cab94cb8cc502b5d46567a2b036a8b1ad35c367` |
| QS50-025 | mixture bird chirping+ambulance.mp3.mpeg | 10.704 | 1.140 | `e4099249592f712fe0fda8c5b38123adbaf8d4f5a874b4b8fe23c1fde0b6f437` |
| QS50-026 | mixture ambulance+ rain.mp3.mpeg | 12.312 | 0.889 | `1dad51ba7e82ffe107c15802fd08ffc4bf640584766a7c65e67bbaa04327d24e` |
| QS50-027 | mixture ambulance + traffic.mp3.mpeg | 10.944 | 0.942 | `9bf415a16f00aba1d231195d258bbbedff4ddcc9f73b37fedde7545fe881b4da` |
| QS50-DIAG-003 | keyboard typing.mp3.mpeg | 10.824 | 0.521 | `930b36686d728c2fc8a50f80cc4fae6ee81dd90317a2859aed27148704da6d8c` |
| QS50-028 | mixture horn + talking.mp3.mpeg | 17.832 | 1.276 | `161f4f879936f350b7338c3a78f8bf7ab1e7dcf1d155c60714ad33d1b034cb53` |
| QS50-029 | mixture ambulance+conversation.mp3.mpeg | 14.136 | 0.904 | `04a76e3bb41ce77c6380a46cac7dfbb4ed36c931f72cf623f6a7cc07dd76db22` |
| QS50-030 | mixture horn+bird chirping.mp3.mpeg | 10.896 | 1.095 | `60833fb8587d017ab1804f7697cb3a59f09f05a0acd68c00af3657f87a47d832` |
| QS50-031 | mixture motorcycle engine +horn.mp3.mpeg | 11.496 | 1.117 | `ddcccf7352d78d4a4ab06447e63b2b49a1205ad395fce6f0d0a4ec61a48249ff` |

All 14 decode as 48 kHz stereo 320 kb/s MP3. Each decode completed but emitted a missing-header/invalid-packet warning. 5 files exceeded 1.0 absolute sample amplitude in floating-point decode; the PCM16 analysis copies may clip. The 14 original hashes are distinct, and no exact hash match was found against the prior 20 QS50 originals or 26,580 rows across 14 local manifest JSONL files. Exact hashes alone do not prove recording independence.

Originals: `data/raw/real_collection_50_v1/originals/<ID>.mp3` within the QuantaSound repository (Git-ignored). Analysis copies: `data/raw/real_collection_50_v1/analysis_16k_mono/<ID>.wav` (16 kHz, mono, PCM16). The working assignment tracker and append-only intake history are in `data/raw/real_collection_50_v1/`. These private paths are local to this machine and were not added to Git.

QS50-021–031 occupy mixture candidate slots. QS50-DIAG-001–003 are separate audible single-sound diagnostics and do not fill the five quiet or five unfamiliar/unsupported slots. Processing these files exposes them for preliminary diagnosis, so they are not untouched final-test data.
