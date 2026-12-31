"""Export class-level raw counts from the frozen temporal comparison JSON."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from src.quantasound.dataset import load_taxonomy


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/ml_temporal_source_aware_v2"
TAXONOMY = ROOT / "data/taxonomy/eleven_class_taxonomy_v1.csv"


def export(directory: Path = REPORTS) -> Path:
    taxonomy = load_taxonomy(TAXONOMY)
    rows = []
    for split in ("validation", "test"):
        report = json.loads((directory / f"{split}_comparison.json").read_text(encoding="utf-8"))
        for profile_name, profile in report["profiles"].items():
            for mode_name, mode in profile["modes"].items():
                for category, summary in mode["subsets"].items():
                    for index, result in enumerate(summary["per_class"]):
                        counts = result.get("confusion_matrix", {})
                        rows.append({"split": split, "profile": profile_name,
                                     "threshold_mode": mode_name, "category": category,
                                     "class_id": taxonomy[index]["class_id"],
                                     "class_name": taxonomy[index]["display_name"],
                                     "support": result["support"],
                                     "known_negatives": counts.get("tn", 0) + counts.get("fp", 0),
                                     "precision": result["precision"], "recall": result["recall"],
                                     "f1": result["f1"], "tp": counts.get("tp"),
                                     "fp": counts.get("fp"), "fn": counts.get("fn"),
                                     "tn": counts.get("tn"),
                                     "threshold": mode["thresholds_by_class_id"][taxonomy[index]["class_id"]]})
    target = directory / "per_class_results.csv"
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target


if __name__ == "__main__":
    print(export())
