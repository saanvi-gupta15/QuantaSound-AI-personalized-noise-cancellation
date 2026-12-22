"""Evaluate prediction JSONL against frozen, adjudicated ground truth only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

from src.quantasound.ground_truth import HISTORY, KNOWN, PROTOCOL, rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_thresholds(checkpoint: Path | None, threshold_json: Path | None):
    if checkpoint:
        model = torch.load(checkpoint, map_location="cpu", weights_only=True)
        return dict(zip(model["class_ids"], model["thresholds"])), sha(checkpoint)
    if threshold_json:
        return json.loads(threshold_json.read_text(encoding="utf-8")), sha(threshold_json)
    raise ValueError("Supply a frozen checkpoint or threshold JSON")


def temporal_score(truth, predictions, classes):
    tp = fp = fn = cells = 0
    for row in truth:
        predicted_intervals = predictions[row["review_id"]].get("event_intervals_by_class_id")
        if predicted_intervals is None:
            continue
        for class_id in classes:
            annotation = row["final_labels"].get(class_id)
            if annotation is None or annotation["state"] not in KNOWN:
                continue
            actual = annotation["intervals_s"]
            if annotation["state"] == "definitely_present" and not actual:
                continue
            proposed = predicted_intervals.get(class_id, [])
            cells += 1
            candidates = []
            for i, a in enumerate(actual):
                for j, b in enumerate(proposed):
                    intersection = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
                    union = max(a[1], b[1]) - min(a[0], b[0])
                    iou = intersection / union if union else 0.0
                    if iou >= 0.5:
                        candidates.append((iou, i, j))
            used_a, used_b = set(), set()
            for _, i, j in sorted(candidates, reverse=True):
                if i not in used_a and j not in used_b:
                    used_a.add(i); used_b.add(j); tp += 1
            fn += len(actual) - len(used_a)
            fp += len(proposed) - len(used_b)
    if not cells:
        return None
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"event_iou_threshold": 0.5, "evaluated_class_recording_cells": cells,
            "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def evaluate(ground_truth: Path, predictions: Path, thresholds: dict, threshold_digest: str, split: str = "test"):
    meta = json.loads(ground_truth.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if not meta["frozen"] or meta["ground_truth_sha256"] != sha(ground_truth) or meta.get("evaluation_protocol_sha256") != sha(PROTOCOL) or meta.get("annotation_history_sha256") != sha(HISTORY):
        raise ValueError("Ground truth must be frozen and hash-matched")
    truth = [r for r in rows(ground_truth) if r["experiment_split_for_traceability"] == split]
    if not truth or any(r["annotation_status"] != "adjudicated" for r in truth):
        raise ValueError("All evaluated ground-truth rows must be adjudicated")
    pred_rows = rows(predictions)
    pred = {}
    for row in pred_rows:
        key = row.get("audio_id", row.get("review_id"))
        if not key or key in pred:
            raise ValueError("Prediction IDs must be unique and nonempty")
        pred[key] = row
    ids = [r["review_id"] for r in truth]
    if set(ids) != set(pred):
        raise ValueError("Predictions must contain exactly the frozen ground-truth IDs")
    classes = sorted(set(thresholds))
    if not classes:
        raise ValueError("No evaluation classes")
    masks = np.zeros((len(truth), len(classes)), dtype=bool)
    y = np.zeros_like(masks, dtype=np.int8)
    p = np.zeros((len(truth), len(classes)), dtype=float)
    for i, row in enumerate(truth):
        scores = pred[row["review_id"]]["probabilities_by_class_id"]
        if not set(classes).issubset(scores):
            raise ValueError(f"Missing class scores for {row['review_id']}")
        for j, class_id in enumerate(classes):
            annotation = row["final_labels"].get(class_id)
            state = annotation["state"] if annotation else "not_assessable"
            masks[i, j] = state in KNOWN
            y[i, j] = state == "definitely_present"
            p[i, j] = float(scores[class_id])
            if not np.isfinite(p[i, j]) or not 0 <= p[i, j] <= 1:
                raise ValueError("Scores must be finite and in [0, 1]")
    cutoff = np.array([thresholds[c] for c in classes], dtype=float)
    predicted = p >= cutoff
    flat_y, flat_pred = y[masks], predicted[masks]
    per_class = {}
    aps = []
    for j, class_id in enumerate(classes):
        known = masks[:, j]
        positives = int(y[known, j].sum())
        negatives = int(known.sum() - positives)
        if not known.any():
            per_class[class_id] = {"observed": 0, "positive_support": 0, "negative_support": 0,
                                   "precision": None, "recall": None, "f1": None, "average_precision": None}
            continue
        precision, recall, f1, _ = precision_recall_fscore_support(
            y[known, j], predicted[known, j], average="binary", zero_division=0)
        ap = float(average_precision_score(y[known, j], p[known, j])) if positives and negatives else None
        if ap is not None:
            aps.append(ap)
        per_class[class_id] = {"observed": int(known.sum()), "positive_support": positives,
                               "negative_support": negatives, "precision": float(precision),
                               "recall": float(recall), "f1": float(f1), "average_precision": ap,
                               "tp": int(((y[:, j] == 1) & predicted[:, j] & known).sum()),
                               "fp": int(((y[:, j] == 0) & predicted[:, j] & known).sum()),
                               "fn": int(((y[:, j] == 1) & ~predicted[:, j] & known).sum()),
                               "tn": int(((y[:, j] == 0) & ~predicted[:, j] & known).sum())}
    positive_counts = (y * masks).sum(axis=1)
    ambiguous = np.array([any(v["state"] not in KNOWN for v in row["final_labels"].values()) for row in truth])
    rare_ids = [c for j, c in enumerate(classes) if 0 < int((y[:, j] * masks[:, j]).sum()) < 20]
    rare_indices = [classes.index(c) for c in rare_ids]
    rare_rows = ((y[:, rare_indices] * masks[:, rare_indices]).sum(axis=1) > 0) if rare_indices else np.zeros(len(truth), dtype=bool)
    subsets = {"known_target": positive_counts >= 1, "rare_target": rare_rows,
               "single_target": positive_counts == 1, "overlapping_targets": positive_counts >= 2,
               "zero_known_targets": positive_counts == 0, "ambiguous": ambiguous,
               "other_audible_sounds": np.array([bool(row["other_audible_sounds"]) for row in truth])}
    subset_metrics = {}
    for name, selected in subsets.items():
        observed = masks[selected]
        subset_metrics[name] = {"rows": int(selected.sum()), "known_cells": int(observed.sum()),
                                "micro_f1": float(f1_score(y[selected][observed], predicted[selected][observed], zero_division=0)) if observed.any() else None}
    fully_known = masks.all(axis=1)
    macro_values = [v["f1"] for v in per_class.values() if v["positive_support"] and v["negative_support"]]
    return {"schema_version": "1.0", "ground_truth_sha256": sha(ground_truth),
            "prediction_sha256": sha(predictions), "threshold_source_sha256": threshold_digest,
            "evaluated_review_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "class_ids": classes, "split": split, "rows": len(truth), "known_label_cells": int(masks.sum()),
            "micro_f1": float(f1_score(flat_y, flat_pred, zero_division=0)) if len(flat_y) else None,
            "macro_f1": float(np.mean(macro_values)) if macro_values else None,
            "mean_average_precision": float(np.mean(aps)) if aps else None,
            "hamming_loss_observed": float(np.mean(flat_y != flat_pred)) if len(flat_y) else None,
            "exact_match_fully_observed": float(np.mean(np.all(y[fully_known] == predicted[fully_known], axis=1))) if fully_known.any() else None,
            "fully_observed_rows": int(fully_known.sum()), "per_class": per_class,
            "subsets": subset_metrics, "rare_class_ids": rare_ids,
            "temporal_metrics": temporal_score(truth, pred, classes),
            "temporal_note": "Event IoU 0.5 is reported only for timestamped predictions and annotated intervals; clip-only models return null",
            "evaluation_scope": "retrospective existing crops; previously inspected model test cannot be described as untouched real-world test"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--thresholds-json", type=Path)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    thresholds, threshold_digest = load_thresholds(args.checkpoint, args.thresholds_json)
    report = evaluate(args.ground_truth, args.predictions, thresholds, threshold_digest, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("rows", "known_label_cells", "micro_f1", "macro_f1", "mean_average_precision")}, indent=2))


if __name__ == "__main__":
    main()
