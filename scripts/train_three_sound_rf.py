"""Train a from-scratch Random Forest check on the same three-sound split."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

import scripts.train_focused_candidate as cache
from scripts.prepare_three_sound_experiment import OUTPUT as MANIFEST, ROOT, TARGETS
from src.quantasound.baseline import summarize_log_mel
from src.quantasound.dataset import load_manifest, load_taxonomy


TAXONOMY = ROOT / "data/taxonomy/quantasound_taxonomy.csv"
MODEL_DIR = ROOT / "artifacts/three_sound_rf"
REPORT = ROOT / "reports/three_sound/rf_baseline.json"


def measures(y: np.ndarray, p: np.ndarray, observed: np.ndarray,
             threshold: float) -> dict:
    truth = y[observed]
    probability = p[observed]
    if not len(truth):
        return {"support": 0, "observed": 0, "precision": None,
                "recall": None, "f1": None, "average_precision": None,
                "threshold": float(threshold), "false_positives": None,
                "false_negatives": None}
    predicted = probability >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0)
    ap = (float(average_precision_score(truth, probability))
          if truth.sum() and truth.sum() < len(truth) else None)
    return {"support": int(truth.sum()), "observed": int(len(truth)),
            "precision": float(precision), "recall": float(recall),
            "f1": float(f1), "average_precision": ap,
            "threshold": float(threshold),
            "false_positives": int(((truth == 0) & predicted).sum()),
            "false_negatives": int(((truth == 1) & ~predicted).sum())}


def main() -> None:
    records = load_manifest(MANIFEST)
    taxonomy = load_taxonomy(TAXONOMY)
    index = {row["class_id"]: i for i, row in enumerate(taxonomy)}
    cache.MANIFEST = MANIFEST
    cache.OUTPUT = ROOT / "artifacts/three_sound_feature_cache"
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    datasets = {split: cache.CachedFeatures(records, taxonomy, split, digest)
                for split in ("train", "validation", "test")}
    arrays = {}
    for split, dataset in datasets.items():
        features = np.stack([summarize_log_mel(dataset.x[i])
                             for i in range(len(dataset))])
        arrays[split] = (features, np.asarray(dataset.y),
                         np.asarray(dataset.mask, dtype=bool))
        print(f"Summarized {split}: {len(dataset)}", flush=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    result = {"model": "RandomForestClassifier per class; 200 trees, balanced subsample",
              "from_scratch": True, "pretrained_weights": False,
              "manifest_sha256": digest, "classes": {}, "subsets": {}}
    fitted = {}
    thresholds = {}
    probabilities = {split: {} for split in arrays}
    for name, class_id in TARGETS.items():
        j = index[class_id]
        train_x, train_y, train_mask = arrays["train"]
        observed = train_mask[:, j]
        model = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                       class_weight="balanced_subsample",
                                       n_jobs=4, random_state=2034 + j)
        model.fit(train_x[observed], train_y[observed, j])
        fitted[name] = model
        for split, (x, _, _) in arrays.items():
            probabilities[split][name] = model.predict_proba(x)[:, list(model.classes_).index(1)]
        _, val_y, val_mask = arrays["validation"]
        known = val_mask[:, j]
        choices = []
        min_precision = 0.9 if name == "Screaming" else 0.6
        min_recall = 0.7 if name == "Screaming" else 0.0
        for threshold in np.arange(0.05, 0.951, 0.025):
            measure = measures(val_y[:, j], probabilities["validation"][name], known,
                               float(threshold))
            choices.append((measure["f1"] if measure["precision"] >= min_precision
                            and measure["recall"] >= min_recall else -1.0,
                            float(threshold)))
        best = max(choices)
        thresholds[name] = best[1] if best[0] >= 0 else 0.95
        result["classes"][name] = {
            "train_positive": int(train_y[observed, j].sum()),
            "validation_precision_floor": min_precision,
            "validation_recall_floor": min_recall,
            "validation": measures(val_y[:, j], probabilities["validation"][name],
                                   known, thresholds[name])}
        print(f"Trained {name}", flush=True)
    joblib.dump({"models": fitted, "thresholds": thresholds,
                 "class_ids": TARGETS, "manifest_sha256": digest},
                MODEL_DIR / "models.joblib")
    test_x, test_y, test_mask = arrays["test"]
    for dataset_name in ("FSD50K", "ESC-50"):
        chosen = np.array([row["dataset"] == dataset_name
                           for row in datasets["test"].records])
        by_class = {}
        for name, class_id in TARGETS.items():
            j = index[class_id]
            by_class[name] = measures(test_y[chosen, j],
                                      probabilities["test"][name][chosen],
                                      test_mask[chosen, j], thresholds[name])
        result["subsets"][dataset_name] = {"examples": int(chosen.sum()),
                                            "per_class": by_class}
    result["deployed"] = False
    result["limitations"] = "User MP3s were in training, not independent evaluation. Public data labels can be weak. Random Forest probabilities are not calibrated."
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: result["subsets"]["FSD50K"]["per_class"][name]
                      for name in TARGETS}, indent=2))


if __name__ == "__main__":
    main()
