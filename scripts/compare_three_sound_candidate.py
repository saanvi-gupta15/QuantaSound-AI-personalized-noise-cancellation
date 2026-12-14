"""Compare the three-sound candidate with the deployed model on identical tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Subset

import scripts.train_focused_candidate as cache
from scripts.prepare_three_sound_experiment import OUTPUT as MANIFEST, ROOT, TARGETS
from src.quantasound.dataset import load_manifest, load_taxonomy
from src.quantasound.inference import load_model
from src.quantasound.model import QuantaSoundCNN


TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
BASELINE = ROOT / "models/esc50_custom_cnn.pt"
CANDIDATE = ROOT / "artifacts/three_sound_detector/three_sound_cnn.pt"
REPORT = ROOT / "reports/three_sound/candidate_comparison.json"
NAMES = ("Train", "Siren", "Screaming")


def scores(model: torch.nn.Module, loader: DataLoader,
           output_indices: list[int], target_indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    truth, observed, probability = [], [], []
    with torch.inference_mode():
        for features, labels, mask in loader:
            truth.append(labels[:, target_indices].numpy())
            observed.append(mask[:, target_indices].numpy().astype(bool))
            probability.append(torch.sigmoid(model(features))[:, output_indices].numpy())
    return np.concatenate(truth), np.concatenate(observed), np.concatenate(probability)


def class_metrics(truth: np.ndarray, observed: np.ndarray,
                  probability: np.ndarray, threshold: float) -> dict:
    y = truth[observed]
    p = probability[observed]
    if not len(y):
        return {"support": 0, "observed": 0, "threshold": threshold,
                "precision": None, "recall": None, "f1": None,
                "average_precision": None, "false_positives": None,
                "false_negatives": None}
    predicted = p >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", zero_division=0)
    ap = float(average_precision_score(y, p)) if y.sum() and y.sum() < len(y) else None
    return {"support": int(y.sum()), "observed": int(len(y)),
            "threshold": threshold, "precision": float(precision),
            "recall": float(recall), "f1": float(f1),
            "average_precision": ap,
            "false_positives": int(((y == 0) & predicted).sum()),
            "false_negatives": int(((y == 1) & ~predicted).sum())}


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    taxonomy = load_taxonomy(TAXONOMY)
    taxonomy_indices = {row["display_name"]: index for index, row in enumerate(taxonomy)}
    target_indices = [taxonomy_indices[name] for name in NAMES]
    cache.MANIFEST = MANIFEST
    cache.OUTPUT = ROOT / "artifacts/three_sound_feature_cache"
    records = load_manifest(MANIFEST)
    dataset = cache.CachedFeatures(records, taxonomy, "test",
                                   hashlib.sha256(MANIFEST.read_bytes()).hexdigest())
    baseline_model, baseline_checkpoint, _, _ = load_model(BASELINE, TAXONOMY, "cpu")
    candidate_checkpoint = torch.load(CANDIDATE, map_location="cpu", weights_only=True)
    if candidate_checkpoint["display_names"] != list(NAMES):
        raise ValueError("Candidate class order differs from expected")
    candidate_model = QuantaSoundCNN(len(NAMES))
    candidate_model.load_state_dict(candidate_checkpoint["model_state_dict"])
    candidate_model.eval()
    trained_baseline = set(baseline_checkpoint["trained_class_ids"])
    result = {"baseline_checkpoint_sha256": hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
              "candidate_checkpoint_sha256": hashlib.sha256(CANDIDATE.read_bytes()).hexdigest(),
              "same_heldout_examples": True, "subsets": {}}
    for subset in ("FSD50K", "ESC-50"):
        selected = [index for index, row in enumerate(dataset.records)
                    if row["dataset"] == subset]
        loader = DataLoader(Subset(dataset, selected), batch_size=32)
        base_y, base_mask, base_p = scores(baseline_model, loader, target_indices,
                                            target_indices)
        new_y, new_mask, new_p = scores(candidate_model, loader, list(range(len(NAMES))),
                                         target_indices)
        if not np.array_equal(base_y, new_y) or not np.array_equal(base_mask, new_mask):
            raise AssertionError("Comparison labels or masks differ")
        by_class = {}
        for position, name in enumerate(NAMES):
            class_id = TARGETS[name]
            baseline = (class_metrics(base_y[:, position], base_mask[:, position],
                                      base_p[:, position],
                                      float(baseline_checkpoint["thresholds"][target_indices[position]]))
                        if class_id in trained_baseline else None)
            candidate = class_metrics(new_y[:, position], new_mask[:, position],
                                      new_p[:, position],
                                      float(candidate_checkpoint["thresholds"][position]))
            by_class[name] = {"baseline": baseline, "candidate": candidate}
        result["subsets"][subset] = {"examples": len(selected), "per_class": by_class}
    regressions = []
    for subset in ("FSD50K", "ESC-50"):
        for name in ("Train", "Siren"):
            pair = result["subsets"][subset]["per_class"][name]
            if pair["candidate"]["f1"] + 1e-9 < pair["baseline"]["f1"]:
                regressions.append(f"{subset}:{name}")
    scream = result["subsets"]["FSD50K"]["per_class"]["Screaming"]["candidate"]
    scream_gate = scream["precision"] >= 0.8 and scream["recall"] >= 0.5
    result.update({"old_class_regressions": regressions,
                   "screaming_test_precision_recall_gate": scream_gate,
                   "eligible_for_auxiliary_integration": not regressions and scream_gate,
                   "candidate_deployed": False,
                   "user_files_in_training_only": True,
                   "limitations": "Three user files are training sources and cannot estimate generalization. FSD50K development labels are weak; its evaluation subset and ESC-50 test remain source-disjoint. Screaming is not trained in the baseline."})
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"old_class_regressions": regressions,
                      "screaming_test_precision_recall_gate": scream_gate,
                      "eligible_for_auxiliary_integration": result["eligible_for_auxiliary_integration"]},
                     indent=2))


if __name__ == "__main__":
    main()
