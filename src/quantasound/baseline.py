"""Label-wise Random Forest baseline over the same partially observed splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

from .dataset import ManifestAudioDataset, load_manifest, load_taxonomy
from .train import FeatureCacheDataset


def summarize_log_mel(features: np.ndarray) -> np.ndarray:
    """Summarize (1, mel, time) log-Mel features using time statistics."""
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 3 or values.shape[0] != 1:
        raise ValueError("Expected one-channel (1, mel, time) log-Mel features")
    values = values[0]
    return np.concatenate([values.mean(axis=1), values.std(axis=1),
                           np.percentile(values, 10, axis=1), np.percentile(values, 90, axis=1)])


def collect(dataset: ManifestAudioDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, masks = [], [], []
    for index in range(len(dataset)):
        features, target, observed = dataset[index]
        xs.append(summarize_log_mel(features.numpy()))
        ys.append(target.numpy())
        masks.append(observed.numpy().astype(bool))
    if not xs:
        raise ValueError("Dataset split is empty")
    return np.stack(xs), np.stack(ys).astype(np.int8), np.stack(masks)


def positive_probability(model: RandomForestClassifier, features: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(features)
    classes = np.asarray(model.classes_)
    positive = np.flatnonzero(classes == 1)
    return probabilities[:, positive[0]] if positive.size else np.zeros(len(features))


def run_baseline(manifest: Path, taxonomy_path: Path, output_path: Path, seed: int = 42,
                 n_estimators: int = 200, cache_dir: Path | None = None) -> dict:
    records = load_manifest(manifest)
    taxonomy = load_taxonomy(taxonomy_path)
    datasets = {name: ManifestAudioDataset(records, taxonomy, name, manifest.parent)
                for name in ("train", "validation", "test")}
    if cache_dir is not None:
        manifest_digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
        taxonomy_digest=hashlib.sha256(taxonomy_path.read_bytes()).hexdigest()
        datasets={name:FeatureCacheDataset(dataset,cache_dir,name,manifest_digest,taxonomy_digest)
                  for name,dataset in datasets.items()}
    arrays = {name: collect(dataset) for name, dataset in datasets.items()}
    x_train, y_train, m_train = arrays["train"]
    x_val, y_val, m_val = arrays["validation"]
    x_test, y_test, m_test = arrays["test"]
    n_classes = len(taxonomy)
    val_prob = np.zeros((len(x_val), n_classes), dtype=np.float32)
    test_prob = np.zeros((len(x_test), n_classes), dtype=np.float32)
    thresholds = np.full(n_classes, 0.5, dtype=np.float32)
    trained = []
    grid = np.arange(0.1, 0.91, 0.05)

    for class_index, taxon in enumerate(taxonomy):
        train_known = m_train[:, class_index]
        val_known = m_val[:, class_index]
        test_known = m_test[:, class_index]
        if not train_known.any():
            trained.append(None)
            continue
        labels = y_train[train_known, class_index]
        if np.unique(labels).size < 2:
            constant = float(labels.mean())
            val_prob[val_known, class_index] = constant
            test_prob[test_known, class_index] = constant
            trained.append("constant")
        else:
            model = RandomForestClassifier(
                n_estimators=n_estimators, random_state=seed + class_index, n_jobs=-1,
                max_features="sqrt", class_weight="balanced_subsample",
            )
            model.fit(x_train[train_known], labels)
            if val_known.any():
                val_prob[val_known, class_index] = positive_probability(model, x_val[val_known])
            if test_known.any():
                test_prob[test_known, class_index] = positive_probability(model, x_test[test_known])
            trained.append("random_forest")
        if val_known.any() and y_val[val_known, class_index].sum() > 0:
            scores = [f1_score(y_val[val_known, class_index],
                               val_prob[val_known, class_index] >= threshold, zero_division=0)
                      for threshold in grid]
            thresholds[class_index] = grid[int(np.argmax(scores))]

    per_class = []
    flattened_truth, flattened_pred = [], []
    average_precisions, class_f1 = [], []
    for j, taxon in enumerate(taxonomy):
        known = m_test[:, j]
        positives = int(y_test[known, j].sum())
        if not known.any():
            per_class.append({"class_id": taxon["class_id"], "display_name": taxon["display_name"],
                              "support": 0, "observed_test": 0, "precision": None,
                              "recall": None, "f1": None, "average_precision": None})
            continue
        truth = y_test[known, j].astype(bool)
        predictions = test_prob[known, j] >= thresholds[j]
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predictions, average="binary", zero_division=0)
        ap = float(average_precision_score(truth, test_prob[known, j])) if positives else None
        per_class.append({"class_id": taxon["class_id"], "display_name": taxon["display_name"],
                          "support": positives, "observed_test": int(known.sum()),
                          "precision": float(precision), "recall": float(recall), "f1": float(f1),
                          "average_precision": ap, "threshold": float(thresholds[j]),
                          "train_rows_observed": int(m_train[:, j].sum()),
                          "validation_rows_observed": int(m_val[:, j].sum()),
                          "model": trained[j]})
        flattened_truth.extend(truth.tolist())
        flattened_pred.extend(predictions.tolist())
        class_f1.append(float(f1))
        if ap is not None:
            average_precisions.append(ap)

    active = m_test.any(axis=0)
    exact_rows = m_test[:, active].all(axis=1) if active.any() else np.zeros(len(x_test), dtype=bool)
    hamming_errors = sum(int(np.sum(y_test[m_test[:, j], j] !=
                                      (test_prob[m_test[:, j], j] >= thresholds[j])))
                         for j in range(n_classes))
    known_count = int(m_test.sum())
    report = {
        "baseline": "label-wise RandomForestClassifier on log-Mel mean/std/10th/90th percentile features",
        "fit_scope": "Each class is fitted only on rows where that class is observed; same source-safe split and weak-label mask as CNN.",
        "rows_by_split": {name: len(arrays[name][0]) for name in arrays},
        "observed_targets_by_split": {name: int(arrays[name][2].sum()) for name in arrays},
        "evaluated_class_count": int(active.sum()), "n_estimators_per_class": n_estimators,
        "seed": seed,
        "test_micro_f1": float(f1_score(flattened_truth, flattened_pred, zero_division=0)),
        "test_macro_f1": float(np.mean(class_f1)) if class_f1 else None,
        "test_hamming_loss": float(hamming_errors / known_count) if known_count else None,
        "test_exact_match_on_fully_observed_rows_and_classes":
            float(np.mean(np.all(y_test[exact_rows][:, active] ==
                                 (test_prob[exact_rows][:, active] >= thresholds[active]), axis=1)))
            if exact_rows.any() else None,
        "test_mean_average_precision": float(np.mean(average_precisions)) if average_precisions else None,
        "per_class": per_class,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, default=root / "data/taxonomy/quantasound_taxonomy.csv")
    parser.add_argument("--output", type=Path, default=root / "artifacts/random_forest_baseline.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_baseline(args.manifest, args.taxonomy, args.output,
                                  args.seed, args.trees, args.cache_dir), indent=2))


if __name__ == "__main__":
    main()
