# QuantaSound ESC-50 research checkpoint

`esc50_custom_cnn.pt` contains the team's PyTorch CNN trained from random initialization. It includes 527 output logits to match the AudioSet registry; only 47 mapped ESC-50 classes have training evidence. The checkpoint records those IDs in `trained_class_ids`.

The model was trained on 1,122 source clips and 150 synthetic training mixtures, with 375 source clips for validation and 383 for held-out testing. Related excerpts from each original Freesound source stayed in one split. Held-out micro F1 was 0.4137 and mean average precision was 0.4962. See [the experiment handoff](../docs/SAANVI_DATA_TRAINING_HANDOFF.md) and [full metrics](../reports/esc50/cnn_metrics.json).

Training data: [ESC-50](https://github.com/karolpiczak/ESC-50), licensed CC BY-NC 3.0 as a dataset. [The included attribution file](../reports/esc50/ESC50_LICENSE.txt) gives individual recording credits. Treat this checkpoint as a research artifact for noncommercial use. No recognition class is marked validated for general use. It does not perform denoising, source separation, live processing, or physical ANC.

Additional independent checks found micro F1 **0.1670** on 150 held-out synthetic mixtures, showing that isolated-clip scores do not transfer reliably to overlapping sources. The fixed-checkpoint source-group bootstrap interval for isolated-clip micro F1 is **0.371–0.457** (95% percentile interval conditional on this split). A near-silence guard in inference prevents digital silence from receiving a sound label; no ESC-50 source clip in this experiment falls below that guard. White-noise stress audio can still receive a research-candidate label. See [the final handoff](../docs/SAANVI_FINAL_HANDOFF.md) and [acceptance policy](../docs/CLASSIFICATION_ACCEPTANCE.md).

The checkpoint was not replaced by exploratory pooling, prior adjustment or fine-tuning candidates. One fine-tuned candidate raised aggregate scores but weakened 10 held-out classes, so the original weights remain installed under the project's no-degradation decision.

Two more independent random-initialization runs (seeds 43 and 44) produced held-out top-1 values of 0.415 and 0.457, versus 0.507 for this deployed seed-42 checkpoint. Their micro F1 values were 0.446 and 0.422, respectively. These variations are recorded in `reports/esc50/repeated_seed_metrics.json`; neither run replaced this checkpoint.
