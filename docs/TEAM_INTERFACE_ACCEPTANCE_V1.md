# Team interface acceptance record

Schema: `sound_context.schema.json` version 1.0 and `audio_packet.schema.json`.
Fixture: `tests/fixtures/integration_audio_v1/manifest.json` with its
two-, three- and four-source WAVs, aligned references and stems, plus the
SoundContext examples and `Controlled Integration Demo` in `app.py`.

| Consumer | Reviewer ID | Date | Schema accepted? | Fixture validated? | Timestamp interpretation confirmed? | Changes requested |
| --- | --- | --- | --- | --- | --- | --- |
| Rayna | Rayna | 2026-12-29 (report received) | Not explicitly confirmed | Yes, for the two manual UI paths below | Not explicitly confirmed | None for the tested UI paths |
| Trisha | trisha#1 | 2026-12-29 | Yes, AudioPacket and SoundContext v1.0 | Yes, reported 22 hash checks and both demo profiles | Yes, clip-relative offsets; no AudioPacket wall clock | No blocking revisions; retain limitations below |

Rayna explicitly **accepted the tested manual integration paths** after
reporting that her automated ANC, processing, controlled integration and app
smoke checks passed. In Personalized ANC Studio she used `mix_3.wav`,
`mix_3_unwanted_reference.wav` and the optional stem; both audio players and
metrics worked. She reported input/output SNR 3.24/22.42 dB, improvement
+19.18 dB and processing latency 708.78 ms. In Controlled Integration Demo
she used `controlled_2_source_v1` with the broad profile; both audio players,
metrics and the joined report worked. She reported input/output SNR
5.00/26.37 dB and processing latency 714.41 ms. No runtime errors were
reported. She noted no classifier detections and that the recorded QAOA
selection did not report optimizer convergence.

The response did not state the exact tested commit or independently confirm
SoundContext schema parsing or timestamp interpretation. The repository's
fixture manifest SHA-256 at receipt was
`484491dcfe39f1e7b60089acfbdd554956584e2724653a5b393db98d1705d980`;
this is a repository hash, not a hash confirmation reported by Rayna. Her
earlier broad-suite failures on a checkout without Git-ignored pilot data
were addressed by explicit test skips in commit `42c70f3`.

Trisha (reviewer `trisha#1`) explicitly **accepted** AudioPacket and
SoundContext v1.0, their example JSON, the controlled fixture, Quantum Lab,
and the joined Controlled Integration Demo. She reported that both standalone
schema examples validated, all 22 manifest hash entries matched, both broad
and focused controlled demos completed, and QAOA/classical comparisons ran.
She confirmed the report preserves `audio_id`, recognition profile,
`threshold_version`, class-ID score map and detections; classifier scores
remain context and do not select the ANC filter or enter its optimization
objective. She interpreted SoundContext analysis times and manifest `onset_s`
as offsets from the start of the clip; AudioPacket v1 has no wall-clock time.
The exact tested commit was not stated.

Trisha's acceptance requires retaining these limits: the recorded QAOA run
produced a feasible candidate without reporting convergence (COBYLA reached
its objective-evaluation limit); no quantum advantage is claimed. The demo
replays that recorded choice and uses synthetic audio, so it does not prove
real-world recognition or cancellation. No blocking interface revisions were
requested. Independently, the repository check found all 22 manifest hash
entries correct, representing 19 unique WAV files.

Trisha supplied these SHA-256 values. The two schema hashes are for a Windows
CRLF checkout; the Git blobs use LF and have different byte hashes with the
same JSON content. The other five reported hashes match the Git checkout
byte-for-byte.

| Artifact | Trisha-reported SHA-256 | Git blob SHA-256 if line endings differ |
| --- | --- | --- |
| `data/schemas/audio_packet.schema.json` | `20c09b211d2c09375cd5cb5f85f79a54675ffa75cf548019d13450264c52c740` | `5d19e13288d0ff1065083eddd2ff4119f3fd35109217b2d7aed10b78a7f07900` |
| `data/schemas/sound_context.schema.json` | `f61b5b922faab0631de666e73de42b4d5716b7332e931c168739056bd07ce69b` | `f248061b46c86cb9dc43263c0c364e8872c261b4c53ae9792a08c0a374a19e83` |
| `tests/fixtures/audio_packet_metadata_v1.json` | `d830a078a39efdd70343451f3b017e0e36db9fbafb1bb475915712ede3257897` | same |
| `tests/fixtures/sound_context_eleven_v1.json` | `87c0fee561a27cac4166f7490a790123ab65b72610143191f4e5cce7e49f2e51` | same |
| `tests/fixtures/integration_audio_v1/manifest.json` | `484491dcfe39f1e7b60089acfbdd554956584e2724653a5b393db98d1705d980` | same |
| `tests/fixtures/integration_audio_v1/sound_context_broad_mix3.json` | `816f4458dc1553bd9c4d7291f0f3221f3d9bfb1f1651a8f3dbd920990b815515` | same |
| `tests/fixtures/integration_audio_v1/sound_context_focused_mix3.json` | `e040d825f7c218e370f0f8556561f8ce40a9ef568226e12622f957759869403b` | same |

Any field marked "not explicitly confirmed" still needs a direct response
before it is recorded as accepted. These interface decisions do not certify
real-world classifier accuracy, physical ANC or quantum advantage.
