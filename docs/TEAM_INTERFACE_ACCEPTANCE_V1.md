# Team interface acceptance record

Schema: `sound_context.schema.json` version 1.0 and `audio_packet.schema.json`.
Fixture: `tests/fixtures/integration_audio_v1/manifest.json` with its
two-, three- and four-source WAVs, aligned references and stems, plus the
SoundContext examples and `Controlled Integration Demo` in `app.py`.

| Consumer | Reviewer ID | Date | Schema accepted? | Fixture validated? | Timestamp interpretation confirmed? | Changes requested |
| --- | --- | --- | --- | --- | --- | --- |
| Rayna | Rayna | 2026-12-29 (report received) | Not explicitly confirmed | Yes, for the two manual UI paths below | Not explicitly confirmed | None for the tested UI paths |
| Trisha | pending | pending | pending | pending | pending | pending |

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
were addressed by explicit test skips in commit `42c70f3`. Trisha's
acceptance remains pending.

The coordinator should replace pending entries only after each person has
reviewed the actual schema and fixture. Record the exact artifact hashes and
any revision decision in the team repository. No acceptance is inferred from
silence or from this template.
