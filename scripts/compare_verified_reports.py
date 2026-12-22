"""Compare two verified-label reports only when they used identical evaluation cells."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare(first: dict, second: dict):
    for field in ("ground_truth_sha256", "evaluated_review_ids_sha256", "class_ids", "known_label_cells", "rows", "split"):
        if first[field] != second[field]:
            raise ValueError(f"Cannot compare reports with different {field}")
    metrics = ("micro_f1", "macro_f1", "mean_average_precision", "hamming_loss_observed", "exact_match_fully_observed")
    return {"ground_truth_sha256": first["ground_truth_sha256"],
            "rows": first["rows"], "class_ids": first["class_ids"],
            "metrics": {name: {"first": first[name], "second": second[name],
                               "second_minus_first": second[name] - first[name]
                               if first[name] is not None and second[name] is not None else None}
                        for name in metrics},
            "per_class_f1": {class_id: {"first": first["per_class"][class_id]["f1"],
                                         "second": second["per_class"][class_id]["f1"]}
                             for class_id in first["class_ids"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.first.read_text(encoding="utf-8")),
                     json.loads(args.second.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
