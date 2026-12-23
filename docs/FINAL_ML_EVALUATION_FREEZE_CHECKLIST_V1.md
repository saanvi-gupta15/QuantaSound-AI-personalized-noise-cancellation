# Final ML evaluation protocol v1: freeze checklist

This checklist records **definitions**, not completed data collection or model acceptance. The authoritative definitions are in `FINAL_ML_EVALUATION_PROTOCOL_V1.md`; the original 110-slot design from commit `99def77` remains unchanged.

## Definitions frozen before collection

- [x] All 110 planned recordings stay in one untouched `independent_real_test_v1` cohort; none is used for training, calibration or model selection.
- [x] The intended 80 overlap, 20 single and 10 quiet/unfamiliar slots, including 40/40 overlap aims and 10 Siren/10 Vehicle horn single aims, are fixed by the existing design CSV and hash.
- [x] Broad and focused profiles have separate class IDs, thresholds, predictions, denominators and decisions; their scores are never pooled.
- [x] Two blind independent listeners, third-person adjudication, explicit definite present/absent/uncertain masks and append-only history are required.
- [x] Primary mixture unit is one human-selected four-second anchor window per independent recording, selected without model outputs; source-count strata use verified distinct supported class IDs.
- [x] All-confirmed-sources-detected and exact-set-match numerators, denominators and uncertain-extra handling are fixed.
- [x] Two-source provisional point targets are **60% all-sources** and **50% exact set**; three-or-more-source targets are **40% all-sources** and **30% exact set**.
- [x] Each mixture metric needs at least **20 eligible, independent, adjudicated recordings** in its profile/stratum; exact-set match needs 20 assessable anchors. Below that is inconclusive.
- [x] Single-sound class evidence requires 10 positive and 10 negative independent recordings; a whole-cohort per-class decision requires 10 positive and 20 negative. Insufficient support is inconclusive.
- [x] Verified absent class cells define false positives; uncertain and unassessable cells remain masked. Pooled class-decision FPR point target is <= 10%, and recording-level errors and quiet false alarms are also reported.
- [x] Wilson 95% intervals for primary mixture rates, 2,000 group-bootstrap replicates for F1/precision/recall, raw counts, per-class support and group/condition breakdowns are specified.
- [x] `real_validation_v1` is separate from the 110 test; a changed class threshold needs 20 positive and 20 negative reviewed validation recordings and a fixed grid/tie rule. Without that evidence, keep the checkpoint threshold.
- [x] The existing feature-based Random Forest pipeline, hyperparameters, source-safe fit restriction, validation threshold rule and same-110-test comparison are specified; historical comparator metrics cannot stand in for this test.
- [x] Checkpoint hashes, historical results and leakage caveats are preserved. No registry class is promoted by a provisional pass.
- [x] Timing measurement, failure reporting, embargo, test exclusions and post-test change rule are specified.

## Operational prerequisites still open

- [ ] Collect the 110 new sessions; current log says **0/110 recorded**.
- [ ] Complete independent blind reviews, adjudication, class-negative checks and source/session/privacy/audio audits.
- [ ] Collect and review a separate validation cohort **only if threshold recalibration is intended**; otherwise retain existing thresholds.
- [ ] Fit and freeze the same-test-cohort feature baseline on permissible development data; no baseline is fit for this real study yet.
- [ ] Hash the final roster, annotations, thresholds and anchor choices, then open each profile's final test predictions once.
- [ ] Assess support and point targets with confidence intervals; mark every unsupported class or mixture stratum inconclusive.

**Unresolved methodological limits:** the 110-slot plan does not guarantee 20 eligible two-source or three-or-more-source recordings for either profile; the 20 single slots may not yield ten independently verified positives **and** negatives for both target classes; ten quiet/unfamiliar slots cannot establish reliable open-set rejection; exhaustive blind absence checks across 47 broad outputs are labor-intensive; historical source/uploader overlap remains in historical reports; and the prospective Random Forest baseline needs a source-safe fit and the separate validation cohort before it can provide a fair real-test comparator. None is resolved by changing the final test after its predictions are viewed.
