"""Prepare, audit and export human ground truth; never infer missing labels."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.quantasound.ground_truth import (INDEX, HISTORY, KNOWN, ROOT, build_review_manifest,
                                          export_ground_truth, latest_events, rows, status_report)


def agreement():
    events = latest_events()
    comparisons = defaultdict(list)
    for item in rows(INDEX):
        reviewers = [v for k, v in events.get(item["review_id"], {}).items() if k != "__adjudication__"]
        if len(reviewers) < 2:
            continue
        for class_id in item["target_class_ids"].values():
            a, b = (v["labels"][class_id]["state"] for v in reviewers[:2])
            comparisons[class_id].append((a, b))
    results = {}
    for class_id, pairs in comparisons.items():
        binary = [(a, b) for a, b in pairs if a in KNOWN and b in KNOWN]
        if not binary:
            results[class_id] = {"paired_binary": 0, "kappa": None, "raw_agreement": None,
                                 "nonbinary_or_unassessable": len(pairs)}
            continue
        n = len(binary)
        observed = sum(a == b for a, b in binary) / n
        pa = sum(a == "definitely_present" for a, _ in binary) / n
        pb = sum(b == "definitely_present" for _, b in binary) / n
        expected = pa * pb + (1 - pa) * (1 - pb)
        results[class_id] = {"paired_binary": n, "raw_agreement": observed,
                             "kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
                             "nonbinary_or_unassessable": len(pairs) - n}
    return {"method": "Cohen kappa on pairs where both labels are definitely present/absent; other states reported separately",
            "per_class": results}


def leakage():
    items = rows(INDEX)
    conflicts = []
    for key in ("source_id", "uploader_ids", "session_id"):
        groups = defaultdict(set)
        for item in items:
            split = item["experiment_split_for_traceability"]
            if split is None:
                continue
            values = item[key] if isinstance(item[key], list) else [item[key]]
            for value in values:
                if value:
                    groups[str(value).casefold()].add(split)
        conflicts.extend({"identity_type": key, "identity": value, "splits": sorted(splits)}
                         for value, splits in groups.items() if len(splits) > 1)
    return {"checked_rows": len(items), "conflict_count": len(conflicts),
            "conflicts": conflicts,
            "missing_session_identity": sum(not item["session_id"] for item in items),
            "note": "Existing Freesound session IDs are unavailable; uploader groups remain the conservative split unit"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "status", "agreement", "leakage", "export-draft", "freeze"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "init":
        result = build_review_manifest()
    elif args.action == "status":
        result = status_report()
        result["disagreements"] = result["disagreements"][:30]
    elif args.action == "agreement":
        result = agreement()
    elif args.action == "leakage":
        result = leakage()
    else:
        result = leakage()
        if result["conflict_count"]:
            raise ValueError("Source, uploader or session split leakage blocks export")
        output = args.output or ROOT / "data/manifests/ground_truth_v1/ground_truth_draft_v1.jsonl"
        if args.action == "freeze" and "draft" in output.name:
            raise ValueError("Use an explicit frozen output filename")
        result = export_ground_truth(output, freeze=args.action == "freeze")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
