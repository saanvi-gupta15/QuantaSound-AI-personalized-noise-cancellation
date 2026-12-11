# QuantaSound ESC-50 research checkpoint

`esc50_custom_cnn.pt` contains the team's PyTorch CNN trained from random initialization. It includes 527 output logits to match the AudioSet registry; only 47 mapped ESC-50 classes have training evidence. The checkpoint records those IDs in `trained_class_ids`.

The model was trained on 1,122 source clips and 150 synthetic training mixtures, with 375 source clips for validation and 383 for held-out testing. Related excerpts from each original Freesound source stayed in one split. Held-out micro F1 was 0.4137 and mean average precision was 0.4962. See [the experiment handoff](../docs/SAANVI_DATA_TRAINING_HANDOFF.md) and [full metrics](../reports/esc50/cnn_metrics.json).

Training data: [ESC-50](https://github.com/karolpiczak/ESC-50), licensed CC BY-NC 3.0 as a dataset. [The included attribution file](../reports/esc50/ESC50_LICENSE.txt) gives individual recording credits. Treat this checkpoint as a research artifact for noncommercial use. No recognition class is marked validated for general use. It does not perform denoising, source separation, live processing, or physical ANC.
