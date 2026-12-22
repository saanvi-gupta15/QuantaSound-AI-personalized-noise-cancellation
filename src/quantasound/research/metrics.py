"""Independent, mask-aware recognition, timing, OOD and separation metrics."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def multilabel_metrics(truth: np.ndarray, score: np.ndarray, observed: np.ndarray,
                       class_ids: list[str], thresholds: np.ndarray | float = 0.5) -> dict[str, Any]:
    y = np.asarray(truth)
    p = np.asarray(score)
    mask = np.asarray(observed, dtype=bool)
    if y.ndim != 2 or y.shape != p.shape or y.shape != mask.shape or y.shape[1] != len(class_ids):
        raise ValueError("Expected matching [records, classes] truth, score and observed arrays")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not np.isin(y[mask], [0, 1]).all():
        raise ValueError("Scores must be finite [0,1] and observed truth binary")
    threshold = np.broadcast_to(np.asarray(thresholds, dtype=float), (len(class_ids),))
    if not np.isfinite(threshold).all() or np.any((threshold < 0) | (threshold > 1)):
        raise ValueError("Thresholds must be in [0,1]")
    predicted = p >= threshold[None, :]
    per_class = []
    totals = np.zeros(3, dtype=np.int64)  # TP, FP, FN
    ap_values = []
    for j, class_id in enumerate(class_ids):
        known = mask[:, j]
        positives = y[known, j] == 1
        calls = predicted[known, j]
        tp = int(np.sum(positives & calls))
        fp = int(np.sum(~positives & calls))
        fn = int(np.sum(positives & ~calls))
        tn = int(np.sum(~positives & ~calls))
        totals += [tp, fp, fn]
        support = int(positives.sum())
        # A class with no verified positive or negative cannot have informative AP/F1.
        scorable = bool(support and tn + fp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if scorable and 2 * tp + fp + fn else (0.0 if scorable else None)
        ap = float(average_precision_score(y[known, j], p[known, j])) if scorable else None
        if ap is not None:
            ap_values.append(ap)
        per_class.append({"class_id": class_id, "observed": int(known.sum()), "support": support,
                          "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                          "precision": precision if scorable else None,
                          "recall": recall if scorable else None, "f1": f1, "average_precision": ap})
    tp, fp, fn = map(int, totals)
    micro_precision = tp / (tp + fp) if tp + fp else 0.0
    micro_recall = tp / (tp + fn) if tp + fn else 0.0
    micro_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    f1_values = [row["f1"] for row in per_class if row["f1"] is not None]
    fully_observed = mask.all(axis=1)
    exact = float(np.mean(np.all(predicted[fully_observed] == y[fully_observed], axis=1))) if fully_observed.any() else None
    return {"micro_precision": micro_precision, "micro_recall": micro_recall,
            "micro_f1": micro_f1, "macro_f1": float(np.mean(f1_values)) if f1_values else None,
            "mean_average_precision": float(np.mean(ap_values)) if ap_values else None,
            "hamming_loss_observed": float(np.mean(predicted[mask] != y[mask])) if mask.any() else None,
            "exact_match_fully_observed": exact,
            "fully_observed_record_count": int(fully_observed.sum()),
            "per_class": per_class}


def interval_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    intersection = max(0.0, min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"]))
    union = max(a["end_s"], b["end_s"]) - min(a["start_s"], b["start_s"])
    return intersection / union if union > 0 else 0.0


def event_metrics(truth: list[dict[str, Any]], predicted: list[dict[str, Any]],
                  min_iou: float = 0.5) -> dict[str, Any]:
    """One-to-one event matching by clip/class; simultaneous events are allowed."""
    if not 0 < min_iou <= 1:
        raise ValueError("min_iou must be in (0,1]")
    def group(events: list[dict[str, Any]]):
        grouped = defaultdict(list)
        for event in events:
            if not event.get("recording_id") or not event.get("class_id") or not 0 <= event["start_s"] < event["end_s"]:
                raise ValueError("Invalid event record")
            grouped[(event["recording_id"], event["class_id"])].append(event)
        return grouped
    gt, calls = group(truth), group(predicted)
    tp = fp = fn = 0
    by_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for key in set(gt) | set(calls):
        g, c = gt[key], calls[key]
        pairs = sorted(((interval_iou(a, b), i, j) for i, a in enumerate(g)
                        for j, b in enumerate(c)), reverse=True)
        used_g, used_c = set(), set()
        for overlap, i, j in pairs:
            if overlap < min_iou:
                break
            if i not in used_g and j not in used_c:
                used_g.add(i); used_c.add(j)
        matched = len(used_g)
        tp += matched; fp += len(c) - matched; fn += len(g) - matched
        row = by_class[key[1]]
        row["tp"] += matched; row["fp"] += len(c) - matched; row["fn"] += len(g) - matched
    return {"min_iou": min_iou, "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "per_class": dict(sorted(by_class.items()))}


def calibration_metrics(truth: np.ndarray, score: np.ndarray, observed: np.ndarray,
                        bins: int = 10) -> dict[str, float | int | None]:
    y, p, mask = np.asarray(truth), np.asarray(score), np.asarray(observed, dtype=bool)
    if y.shape != p.shape or y.shape != mask.shape or bins < 2:
        raise ValueError("Invalid calibration inputs")
    if not mask.any():
        return {"observed": 0, "brier": None, "ece": None}
    values, labels = p[mask], y[mask]
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid observed labels or scores")
    brier = float(np.mean((values - labels) ** 2))
    ece = 0.0
    for lower in range(bins):
        inside = (values >= lower / bins) & (values < (lower + 1) / bins if lower < bins - 1 else values <= 1)
        if inside.any():
            ece += float(inside.mean() * abs(values[inside].mean() - labels[inside].mean()))
    return {"observed": int(mask.sum()), "brier": brier, "ece": ece}


def unknown_detection_metrics(is_unknown: np.ndarray, novelty_score: np.ndarray) -> dict[str, float]:
    labels, score = np.asarray(is_unknown, dtype=bool), np.asarray(novelty_score, dtype=float)
    if labels.ndim != 1 or labels.shape != score.shape or not np.isfinite(score).all() or len(np.unique(labels)) != 2:
        raise ValueError("OOD evaluation needs finite scores and both known/unknown cases")
    return {"auroc": float(roc_auc_score(labels, score)),
            "average_precision": float(average_precision_score(labels, score)),
            "known_count": int((~labels).sum()), "unknown_count": int(labels.sum())}


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    """Scale-invariant SDR in dB. Silent references have no defined score."""
    ref, est = np.asarray(reference, dtype=float), np.asarray(estimate, dtype=float)
    if ref.ndim != 1 or ref.shape != est.shape or not np.isfinite(ref).all() or not np.isfinite(est).all():
        raise ValueError("SI-SDR expects finite aligned one-dimensional waveforms")
    ref, est = ref - ref.mean(), est - est.mean()
    energy = float(np.dot(ref, ref))
    if energy < 1e-12:
        return None
    target = np.dot(est, ref) / energy * ref
    numerator = float(np.dot(target, target))
    residual = est - target
    denominator = float(np.dot(residual, residual))
    if numerator < 1e-12:
        return float("-inf")
    if denominator < 1e-12:
        return float("inf")
    return float(10 * np.log10(numerator / denominator))


def separation_metrics(mixture: np.ndarray, references: list[np.ndarray],
                       estimates: list[np.ndarray]) -> dict[str, Any]:
    if not references or len(references) != len(estimates):
        raise ValueError("Provide aligned reference and estimate stems")
    mix = np.asarray(mixture, dtype=float)
    if mix.ndim != 1 or not np.isfinite(mix).all():
        raise ValueError("Invalid mixture")
    estimated_sum = np.zeros_like(mix)
    results = []
    for reference, estimate in zip(references, estimates):
        ref, est = np.asarray(reference, dtype=float), np.asarray(estimate, dtype=float)
        if ref.shape != mix.shape or est.shape != mix.shape:
            raise ValueError("Reference/estimate lengths differ from mixture")
        estimated_sum += est
        output_score, input_score = si_sdr(ref, est), si_sdr(ref, mix)
        improvement = (output_score - input_score
                       if output_score is not None and input_score is not None
                       and not (np.isinf(output_score) and np.isinf(input_score)) else None)
        results.append({"si_sdr_db": output_score, "mixture_si_sdr_db": input_score,
                        "si_sdr_improvement_db": improvement})
    return {"per_source": results,
            "mixture_reconstruction_rmse": float(np.sqrt(np.mean((estimated_sum - mix) ** 2)))}
