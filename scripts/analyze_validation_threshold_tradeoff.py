"""Read-only validation threshold/score sensitivity on masked class decisions."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.retune_eleven_class_thresholds import GRID
from src.quantasound.dataset import load_manifest, load_taxonomy


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/generated/ml_mixture_v1/combined_manifest.jsonl"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"
COMPARISON = ROOT / "reports/ml_temporal_source_aware_v2/validation_comparison.json"
PREDICTIONS = ROOT / "reports/ml_temporal_source_aware_v2/validation_predictions.jsonl"
OUTPUT = ROOT / "reports/ml_overlap_root_cause_v1"


def summarize(y: np.ndarray, p: np.ndarray, mask: np.ndarray,
              thresholds: np.ndarray, selected: np.ndarray) -> dict:
    truth = y[selected]
    known = mask[selected]
    predicted = p[selected] >= thresholds
    tp = np.sum(truth & predicted & known, axis=0)
    fp = np.sum(~truth & predicted & known, axis=0)
    fn = np.sum(truth & ~predicted & known, axis=0)
    score = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(tp), dtype=float),
                      where=(2 * tp + fp + fn) > 0)
    t, f, n = int(tp.sum()), int(fp.sum()), int(fn.sum())
    return {"recordings": int(selected.sum()), "micro_f1": 2 * t / max(1, 2 * t + f + n),
            "macro_f1": float(np.mean(score)), "precision": t / max(1, t + f),
            "recall": t / max(1, t + n), "known_negative_fp": f,
            "fp_per_recording": f / max(1, selected.sum()),
            "all_tagged_detected": int(np.all(~truth | predicted, axis=1).sum())}


def run() -> dict:
    taxonomy = load_taxonomy(TAXONOMY)
    ids = [row["class_id"] for row in taxonomy]
    comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
    thresholds = np.array([comparison["profiles"]["active_cnn"]["modes"]["frozen_active"]["thresholds_by_class_id"][item]
                           for item in ids], dtype=float)
    rows = [row for row in load_manifest(MANIFEST) if row["split"] == "validation"]
    by_id = {row["recording_id"]: row for row in rows}
    detail = {item["recording_id"]: item for line in PREDICTIONS.open(encoding="utf-8")
              if (item := json.loads(line))["profile"] == "active_cnn" and
              item["mode"] == "frozen_active"}
    ordered = [detail[row["recording_id"]] for row in rows]
    p = np.array([[item["scores_by_class_id"][class_id] for class_id in ids]
                  for item in ordered], dtype=float)
    y = np.array([[class_id in row["labels"] for class_id in ids] for row in rows], dtype=bool)
    mask = np.array([[class_id in row.get("observed_labels", ids) for class_id in ids]
                     for row in rows], dtype=bool)
    source_counts = np.array([0 if not row.get("synthetic") else len(row["mixture_sources"])
                              for row in rows])
    groups = {"isolated": source_counts == 0, "two_source": source_counts == 2,
              "three_source": source_counts == 3}
    shifts = (-.20, -.10, -.05, 0.0, .05, .10)
    tradeoff = []
    for shift in shifts:
        shifted = np.clip(thresholds + shift, .05, .999)
        entry = {"threshold_shift": shift,
                 "metrics": {kind: summarize(y, p, mask, shifted, selected)
                             for kind, selected in groups.items()}}
        tradeoff.append(entry)

    classes = []
    for index, row in enumerate(taxonomy):
        item = {"class_id": row["class_id"], "class_name": row["display_name"],
                "active_threshold": float(thresholds[index])}
        for kind, selected in groups.items():
            positive = selected & mask[:, index] & y[:, index]
            negative = selected & mask[:, index] & ~y[:, index]
            item[f"{kind}_positive_support"] = int(positive.sum())
            item[f"{kind}_known_negative_support"] = int(negative.sum())
            item[f"{kind}_median_positive_score"] = (float(np.median(p[positive, index]))
                                                      if positive.any() else None)
            item[f"{kind}_median_known_negative_score"] = (float(np.median(p[negative, index]))
                                                            if negative.any() else None)
            item[f"{kind}_recall_at_active_threshold"] = (float(np.mean(p[positive, index] >= thresholds[index]))
                                                          if positive.any() else None)
        for subset_name, selected in (("isolated", groups["isolated"]),
                                      ("mixtures", source_counts > 0)):
            known = selected & mask[:, index]
            truth = y[known, index]
            if not truth.any():
                item[f"{subset_name}_best_f1_threshold_diagnostic"] = None
                continue
            values = []
            for value in GRID:
                predicted = p[known, index] >= value
                tp = np.sum(truth & predicted)
                fp = np.sum(~truth & predicted)
                fn = np.sum(truth & ~predicted)
                values.append(2 * tp / max(1, 2 * tp + fp + fn))
            item[f"{subset_name}_best_f1_threshold_diagnostic"] = float(
                GRID[np.flatnonzero(np.asarray(values) == max(values))[-1]])
        classes.append(item)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "validation_class_thresholds.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(classes[0]))
        writer.writeheader()
        writer.writerows(classes)
    report = {"split": "validation", "thresholds_changed": False,
              "interpretation": "Grid shifts and mixture-optimal thresholds are diagnostic only. Weak/unknown labels prevent calibration or release claims.",
              "tradeoff": tradeoff}
    (OUTPUT / "validation_threshold_tradeoff.json").write_text(json.dumps(report, indent=2) + "\n",
                                                              encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(shifts, [row["metrics"]["isolated"]["micro_f1"] for row in tradeoff],
                 marker="o", label="Isolated")
    axes[0].plot(shifts, [row["metrics"]["two_source"]["micro_f1"] for row in tradeoff],
                 marker="o", label="Two source")
    axes[0].plot(shifts, [row["metrics"]["three_source"]["micro_f1"] for row in tradeoff],
                 marker="o", label="Three source")
    axes[0].set(xlabel="Uniform shift from saved class thresholds", ylabel="Masked micro F1",
                title="Validation only")
    axes[0].legend(); axes[0].grid(alpha=.2)
    axes[1].plot(shifts, [row["metrics"]["isolated"]["fp_per_recording"] for row in tradeoff],
                 marker="o", color="#a63b36")
    axes[1].set(xlabel="Uniform threshold shift", ylabel="Known-negative FP / isolated clip",
                title="False-alarm cost")
    axes[1].grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_threshold_tradeoff.png", dpi=170)
    plt.close(fig)
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps([{ "shift": row["threshold_shift"],
                        "isolated_micro": row["metrics"]["isolated"]["micro_f1"],
                        "two_micro": row["metrics"]["two_source"]["micro_f1"],
                        "three_micro": row["metrics"]["three_source"]["micro_f1"],
                        "isolated_fp_per_clip": row["metrics"]["isolated"]["fp_per_recording"]}
                      for row in result["tradeoff"]], indent=2))
