"""Compare the new candidate with the deployed checkpoint on disjoint sources."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Subset

from scripts.train_focused_candidate import (CachedFeatures, FOCUS_NAMES,
                                              MANIFEST, TAXONOMY, OUTPUT)
from src.quantasound.dataset import load_manifest, load_taxonomy
from src.quantasound.inference import load_model


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "models/esc50_custom_cnn.pt"
COMPARISON = ROOT / "reports/focused_training/candidate_comparison.json"


def scores(model: torch.nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, p, mask = [], [], []
    model.eval()
    with torch.inference_mode():
        for features, targets, observed in loader:
            y.append(targets.numpy()); mask.append(observed.numpy().astype(bool))
            p.append(torch.sigmoid(model(features)).numpy())
    return np.concatenate(y), np.concatenate(p), np.concatenate(mask)


def class_results(y: np.ndarray, p: np.ndarray, mask: np.ndarray,
                  taxonomy: list[dict], checkpoint: dict) -> dict:
    trained = set(checkpoint["trained_class_ids"])
    output = {}
    for index, row in enumerate(taxonomy):
        name = row["display_name"]
        if name not in FOCUS_NAMES:
            continue
        if row["class_id"] not in trained:
            output[name] = {"status": "untrained"}
            continue
        known = mask[:, index]
        truth = y[known, index]
        probability = p[known, index]
        threshold = float(checkpoint["thresholds"][index])
        prediction = probability >= threshold
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, prediction, average="binary", zero_division=0)
        output[name] = {"status": "trained_research", "support": int(truth.sum()),
                        "observed_examples": int(known.sum()), "threshold": threshold,
                        "precision": float(precision), "recall": float(recall),
                        "f1": float(f1),
                        "false_positives": int(np.sum((truth == 0) & prediction)),
                        "false_negatives": int(np.sum((truth == 1) & (~prediction))),
                        "average_precision": float(average_precision_score(truth, probability))}
    return output


def main() -> None:
    candidate_path = OUTPUT / "quantasound_cnn.pt"
    candidate_report = json.loads((OUTPUT / "training_report.json").read_text(encoding="utf-8"))
    taxonomy = load_taxonomy(TAXONOMY)
    records = load_manifest(MANIFEST)
    dataset = CachedFeatures(records, taxonomy, "test",
                             hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    fsd_indices = [index for index, row in enumerate(dataset.records)
                   if row["dataset"] == "FSD50K"]
    loader = DataLoader(Subset(dataset, fsd_indices), batch_size=32)
    old_model, old_ck, _, _ = load_model(ORIGINAL, TAXONOMY, "cpu")
    new_model, new_ck, _, _ = load_model(candidate_path, TAXONOMY, "cpu")
    y_old, p_old, mask_old = scores(old_model, loader)
    y_new, p_new, mask_new = scores(new_model, loader)
    if not np.array_equal(y_old, y_new) or not np.array_equal(mask_old, mask_new):
        raise AssertionError("Candidates were evaluated on different examples")
    original = class_results(y_old, p_old, mask_old, taxonomy, old_ck)
    candidate = class_results(y_new, p_new, mask_new, taxonomy, new_ck)
    old_metrics = json.loads((ROOT / "reports/esc50/cnn_metrics.json").read_text(encoding="utf-8"))["test_metrics"]
    new_esc = candidate_report["subsets"]["test"]["esc50_isolated"]
    per_class_regressions = []
    for index, (old_row, new_row) in enumerate(zip(old_metrics["per_class"], new_esc["per_class"])):
        if old_row["support"] and new_row["f1"] + 1e-9 < old_row["f1"]:
            per_class_regressions.append({"class": taxonomy[index]["display_name"],
                                          "old_f1": old_row["f1"], "candidate_f1": new_row["f1"]})
    old_summary = {"micro_f1": old_metrics["micro_f1"],
                   "mean_average_precision": old_metrics["mean_average_precision"],
                   "top1": 194 / 383}
    new_summary = {name: new_esc[name] for name in old_summary}
    no_regression = all(new_summary[name] + 1e-9 >= old_summary[name]
                        for name in old_summary) and not per_class_regressions
    new_coverage = all(candidate[name]["f1"] >= 0.5 for name in ("Music", "Speech"))
    report = {"original_checkpoint_sha256": hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
              "candidate_checkpoint_sha256": hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
              "candidate_deployed": False,
              "focus_fsd50k_test_examples": len(fsd_indices),
              "focus_fsd50k_eval": {"original": original, "candidate": candidate},
              "esc50_isolated_test": {"original": old_summary, "candidate": new_summary,
                                      "per_class_f1_regressions": per_class_regressions},
              "strict_no_regression_gate": no_regression,
              "new_music_and_speech_f1_at_least_0_5": new_coverage,
              "replacement_eligible": bool(no_regression and new_coverage),
              "limitations": "FSD50K selected subset is not the full benchmark. The existing ESC-50 test set had already been inspected before candidate training. User microphone files are external diagnostic cases with no event timestamps."}
    COMPARISON.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"strict_no_regression_gate": no_regression,
                      "new_music_and_speech_f1_at_least_0_5": new_coverage,
                      "per_class_regressions": len(per_class_regressions),
                      "original_esc50": old_summary, "candidate_esc50": new_summary,
                      "fsd50k_test_examples": len(fsd_indices)}, indent=2))


if __name__ == "__main__":
    main()
