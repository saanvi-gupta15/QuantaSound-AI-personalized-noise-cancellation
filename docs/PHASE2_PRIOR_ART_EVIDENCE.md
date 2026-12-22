# Phase 2 research evidence and prior-art log

Checked 22 December 2026. This is a working bibliography and hypothesis register, not a literature-exhaustive patent search. Links point to original papers, project repositories, dataset maintainers, or challenge organizers. No paper metrics below are QuantaSound results.

## Existing approaches and what they already establish

| Research line | Primary evidence | Implication for QuantaSound |
| --- | --- | --- |
| Large-scale audio representation | [PANNs, Kong et al.](https://arxiv.org/abs/1912.10211) train audio neural networks on AudioSet; [BEATs, Chen et al.](https://proceedings.mlr.press/v202/chen23ag.html) learn acoustic-token representations. | Pretrained audio embeddings and transfer are established. A small from-scratch CNN must be compared fairly, with source contamination and license checks. Merely adopting these models is not a novel contribution. |
| Joint tagging and event timing | [HTS-AT](https://arxiv.org/abs/2202.00874) produces class feature maps for localization; [DCASE 2024 Task 4](https://arxiv.org/abs/2406.08056) studies heterogeneous weak, strong, and missing labels. | Shared encoder plus clip/frame heads and masked losses are established. Claiming novelty for that combination alone would be unsupported. |
| Text-audio retrieval and open vocabulary | [CLAP](https://arxiv.org/abs/2206.04769) aligns audio and text for zero-shot tasks. | Text similarity can extend candidate descriptions but does not certify a sound or turn scores into calibrated probabilities. Test prompt sensitivity, novel classes, co-occurrence, and abstention. |
| General sound separation | [FUSS](https://arxiv.org/abs/2011.00803) provides variable-source mixtures and a TDCN++ baseline; [MixIT](https://proceedings.neurips.cc/paper_files/paper/2020/hash/28538c394c36e4d5ea8ff5ad60562a93-Abstract.html) trains without isolated sources. | Source-independent separation and mixture-consistent objectives predate QuantaSound. Controlled gains require real-mixture follow-up. MixIT may over-separate and cannot be assumed cheaper to validate. |
| Language-queried separation | [AudioSep](https://arxiv.org/abs/2308.05037) and [DCASE 2024 Task 9](https://dcase.community/challenge2024/task-language-queried-audio-source-separation) establish text-conditioned sound extraction. | Text-conditioned separation is a comparative research track, not a new claim or an automatic consequence of a text label. Compare with unconditioned separation and report query relevance/artifacts. |
| Dataset ontology and timing | [AudioSet ontology/data](https://research.google.com/audioset/), [AudioSet strong labels](https://research.google.com/audioset/download_strong.html), and [FSD50K](https://zenodo.org/records/4060432) provide broad but differently complete annotation. | Taxonomy alignment and missing-label semantics are central. Published tags cannot be copied to arbitrary crops, and source-level duplicate control is required across datasets. |
| Patent novelty and disclosure | [WIPO patents FAQ](https://www.wipo.int/en/web/patents/faq_patents) describes novelty and public-disclosure risk. | Novelty, inventiveness, jurisdiction, ownership and disclosure timing require qualified professional review. Research documentation alone does not establish patentability. |

## Falsifiable hypotheses and required comparisons

1. **Uncertainty-gated routing:** an event-timing/unknown gate can reduce unnecessary separator calls and protected-sound errors at equal or lower latency than always-on separation. Compare always-on, never-on, confidence-only, and uncertainty-plus-timing routing on new-session real mixtures; measure recall for alarms/speech, attenuation, artifacts and full latency.
2. **Evidence-aware hierarchy:** class-dependent support and mapping confidence can reduce false specificity on rare child classes compared with a flat 527-logit head. Compare flat, hierarchy-consistent, and abstention-aware outputs on independent real audio; report per-child precision, parent fallback rate and OOD errors. Do not use test data to choose the hierarchy or thresholds.
3. **Weak-plus-strong temporal learning:** full-source MIL plus verified onset/offset labels can outperform weak-only sliding-window targets at matched compute. Compare weak-only, strong-only, mixed, and masked-negative variants on source-disjoint data. The current cropped FSD50K subset cannot support this experiment by itself.
4. **Separation-assisted preservation:** a mixture-consistent separator conditioned on validated event context may improve preservation of user-protected sounds without sacrificing attenuation of unwanted sources. Compare with a separator without context and with Rayna's adaptive filter alone; use aligned stems where available and blinded listening on real mixtures.

Each claim requires effect size, confidence interval over source/session groups, failure cases, matched-data baselines, and a preregistered independent test. A negative result is publishable evidence; no target score has been assumed. The local 11-class study can remain a pilot but cannot establish the broader hypotheses.

## Open questions and patent investigation

- Which exact technical mechanism, beyond chaining known tagger, separator and policy components, is new? A patent search must include event-aware routing, uncertainty gating, hearing protection, sound importance control, selective ANC, and audio-text-conditioned separation, across patent databases and non-patent literature.
- Can the mechanism be specified independently of a particular dataset or user preference UI, and can its technical effect be measured (latency, protected-event preservation, cancellation quality)?
- Who owns the code, collected recordings, inventions, and team contributions? Record contributor attribution and dated experiment notes before publication.
- Have any public repository commits or presentations already disclosed the proposed mechanism? Counsel should review this before a paper or public demo. The present documents describe hypotheses and known components; they do not assert an invention.

Do not describe an architecture diagram, a new combination of known methods, synthetic-only improvement, or a patent filing intention as proven novelty.
