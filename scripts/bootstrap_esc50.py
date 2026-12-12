"""Source-group bootstrap intervals for the deployed ESC-50 checkpoint."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.quantasound.dataset import ManifestAudioDataset, load_manifest
from src.quantasound.inference import load_model


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/esc50_experiment.jsonl"
TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
CHECKPOINT = ROOT / "models/esc50_custom_cnn.pt"
REPORT = ROOT / "reports/esc50/group_bootstrap.json"


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, checkpoint, taxonomy, _ = load_model(CHECKPOINT, TAXONOMY, "cpu")
    records = load_manifest(MANIFEST)
    dataset = ManifestAudioDataset(records, taxonomy, "test", MANIFEST.parent)
    ids = [row["class_id"] for row in taxonomy]
    trained_indices = np.asarray([ids.index(class_id)
                                  for class_id in checkpoint["trained_class_ids"]])
    ys, ps = [], []
    with torch.inference_mode():
        for features, targets, _ in DataLoader(dataset, batch_size=16):
            ys.append(targets.numpy()[:, trained_indices])
            ps.append(torch.sigmoid(model(features)).numpy()[:, trained_indices])
    y, p = np.concatenate(ys), np.concatenate(ps)
    thresholds = np.asarray(checkpoint["thresholds"])[trained_indices]
    prediction = p >= thresholds
    true_class = y.argmax(axis=1)
    top_class = p.argmax(axis=1)
    group_rows: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(dataset.records):
        group_rows[row["group_id"]].append(index)
    groups = list(group_rows)
    rng = np.random.default_rng(2026)
    top1, micro_f1 = [], []
    for _ in range(2000):
        sampled_groups = rng.choice(groups, size=len(groups), replace=True)
        indices = np.asarray([index for group in sampled_groups for index in group_rows[group]])
        top1.append(float(np.mean(top_class[indices] == true_class[indices])))
        micro_f1.append(float(f1_score(y[indices].ravel(), prediction[indices].ravel(),
                                      zero_division=0)))
    report = {
        "protocol": "2,000 bootstrap resamples of held-out original source groups. Checkpoint and thresholds fixed; resample source groups with replacement, retaining all excerpts in each selected group.",
        "warning": "Conditional interval on this ESC-50 source-group test set, not a real-world generalization guarantee or independent model-seed interval.",
        "test_clips": len(dataset), "test_source_groups": len(groups),
        "top1_accuracy": float(np.mean(top_class == true_class)),
        "top1_95_percentile_interval": [float(x) for x in np.quantile(top1, [0.025, 0.975])],
        "micro_f1": float(f1_score(y.ravel(), prediction.ravel(), zero_division=0)),
        "micro_f1_95_percentile_interval": [float(x) for x in np.quantile(micro_f1, [0.025, 0.975])],
        "bootstrap_seed": 2026,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
