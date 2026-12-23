"""Prepare, audit and export human ground truth; never infer missing labels."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.quantasound.ground_truth import (CLARIFICATION_HISTORY, CLARIFICATION_QUEUE,
                                          INDEX, HISTORY, KNOWN, PILOT, ROOT,
                                          build_clarification_queue, build_pilot_manifest,
                                          build_review_manifest, clarification_progress,
                                          clarification_report_rows, digest,
                                          export_ground_truth, latest_events,
                                          pilot_export_rows, pilot_progress, rows,
                                          status_report, taxonomy_name_index)


def pilot_export(reviewer: str, output: Path, *, pilot_path: Path = PILOT,
                 history_path: Path = HISTORY):
    exported = pilot_export_rows(reviewer, pilot_path=pilot_path,
                                 history_path=history_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    jsonl = output.with_suffix(".jsonl")
    csv_path = output.with_suffix(".csv")
    jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                             for row in exported), encoding="utf-8")
    fields = ([key for key in exported[0] if key not in {"secondary_labels", "final_labels"}]
              if exported else ["pilot_id", "review_id", "recording_id", "source_id",
                                "reviewer_id", "created_at_utc", "main_label", "annotation_status"])
    fields.append("secondary_labels")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in exported:
            writer.writerow({**{key: row[key] for key in fields if key != "secondary_labels"},
                             "secondary_labels": ", ".join(row["secondary_labels"])})
    return {"reviewer_id": reviewer, "exported": len(exported),
            "jsonl": str(jsonl), "csv": str(csv_path),
            "annotation_status": "pilot_single_review_unverified"}


def _name_index(profile: str):
    from src.quantasound.service import get_profile_bundle
    _, checkpoint, _, _ = get_profile_bundle(profile)
    trained = set(checkpoint["trained_class_ids"])
    return taxonomy_name_index(), trained


def clarification_report(reviewer: str, output: Path, *,
                         queue_path: Path = CLARIFICATION_QUEUE,
                         history_path: Path = CLARIFICATION_HISTORY):
    selected = clarification_report_rows(reviewer, queue_path=queue_path,
                                         history_path=history_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    jsonl = output.with_suffix(".jsonl")
    csv_path = output.with_suffix(".csv")
    summary_path = output.with_suffix(".summary.json")
    jsonl.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
                             for item in selected), encoding="utf-8")
    if selected:
        fields = [key for key in selected[0] if key != "original_secondary_labels"]
        fields.append("original_secondary_labels")
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for item in selected:
                writer.writerow({**{key: item[key] for key in fields
                                    if key != "original_secondary_labels"},
                                 "original_secondary_labels": ", ".join(item["original_secondary_labels"])})
    counts = Counter(item["decision"] for item in selected)
    summary = {"schema_version": "1.0", "reviewer_id": reviewer,
               "queue_size": len(selected), "decision_counts": dict(counts),
               "complete": len(selected) == 22 and counts["pending"] == 0,
               "queue_sha256": digest(queue_path),
               "clarification_history_sha256": digest(history_path) if history_path.exists() else None,
               "original_annotation_history_sha256_at_queue_creation": (
                   selected[0]["annotation_history_sha256_at_creation"] if selected else None),
               "jsonl": str(jsonl), "csv": str(csv_path),
               "note": "Single-reviewer clarification only; original annotations and model predictions are unchanged."}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary["summary_json"] = str(summary_path)
    return summary


def pilot_compare(reviewer: str, profile: str, output: Path, *,
                  pilot_path: Path = PILOT, history_path: Path = HISTORY):
    """Diagnostic comparison only; free-text single reviews are not ground truth."""
    from src.quantasound.contracts import AudioPacket
    from src.quantasound.review_ui import _crop
    from src.quantasound.service import predict_sound_context
    selected = {item["review_id"]: item for item in rows(pilot_path)}
    names, trained = _name_index(profile)
    results = []
    for annotation in pilot_export_rows(reviewer, pilot_path=pilot_path,
                                        history_path=history_path):
        item = selected[annotation["review_id"]]
        if digest(ROOT / item["audio_path"]) != item["audio_sha256"]:
            raise ValueError(f"Source audio changed: {item['review_id']}")
        crop, _ = _crop(item)
        packet = AudioPacket.from_array(crop, 16000, "pilot_exact_crop", item["review_id"],
                                        item["audio_sha256"])
        prediction = predict_sound_context(packet, profile)
        human = ([annotation["main_label"]] + annotation["secondary_labels"])
        unknown = annotation["main_label"] == "Unknown"
        mapped = {name: names.get(name.casefold().strip()) for name in human if name != "Unknown"}
        supported_ids = {class_id for class_id in mapped.values() if class_id in trained}
        unsupported = [name for name, cid in mapped.items() if cid and cid not in trained]
        unmapped = [name for name, cid in mapped.items() if not cid]
        detected_ids = {entry["class_id"] for entry in prediction["detections"]}
        missing = sorted(supported_ids - detected_ids)
        status = ("unknown" if unknown else
                  "human_label_missed" if missing else
                  "unsupported_by_profile" if unsupported else
                  "unmapped_free_text" if unmapped else
                  "all_mapped_labels_flagged")
        results.append({"pilot_id": annotation["pilot_id"], "review_id": item["review_id"],
                        "recording_id": item["recording_id"], "source_id": item["source_id"],
                        "reviewer_id": reviewer, "human_main_label": annotation["main_label"],
                        "human_secondary_labels": annotation["secondary_labels"],
                        "human_event_id": annotation["label_provenance_event_id"],
                        "human_revision": annotation["revision"],
                        "human_to_profile_class_ids": mapped,
                        "unmapped_human_labels": unmapped,
                        "unsupported_human_labels": unsupported,
                        "model_profile": profile, "model_version": prediction["model_version"],
                        "detected_sounds": prediction["detected_sounds"],
                        "detections": prediction["detections"],
                        "scores_by_class_id": prediction["probabilities_by_class_id"],
                        "missing_mapped_class_ids": missing,
                        "other_model_candidate_ids": sorted(detected_ids - supported_ids),
                        "comparison_status": status,
                        "annotation_status": "pilot_single_review_unverified"})
    output.parent.mkdir(parents=True, exist_ok=True)
    jsonl = output.with_suffix(".jsonl")
    csv_path = output.with_suffix(".csv")
    jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                             for row in results), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        fields = ["review_id", "recording_id", "source_id", "human_main_label",
                  "human_secondary_labels", "human_revision", "model_profile", "model_version",
                  "detected_sounds", "missing_mapped_class_ids", "unmapped_human_labels",
                  "unsupported_human_labels",
                  "other_model_candidate_ids", "comparison_status"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: ", ".join(row[key]) if isinstance(row[key], list) else row[key]
                             for key in fields})
    counts = Counter(row["comparison_status"] for row in results)
    return {"reviewer_id": reviewer, "profile": profile, "compared": len(results),
            "status_counts": dict(counts), "jsonl": str(jsonl), "csv": str(csv_path),
            "warning": "Single free-text reviews are provisional; this is diagnostic agreement, not accuracy."}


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
    parser.add_argument("action", choices=["init", "status", "agreement", "leakage", "export-draft", "freeze",
                                           "pilot-init", "pilot-status", "pilot-export", "pilot-compare",
                                           "pilot-clarify-init", "pilot-clarify-status", "pilot-clarify-report"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reviewer", type=str, help="Stable reviewer ID for pilot actions")
    parser.add_argument("--profile", choices=["broad", "focused"], default="broad")
    args = parser.parse_args()
    if args.action.startswith("pilot-"):
        if args.action == "pilot-init":
            result = build_pilot_manifest()
        else:
            if not args.reviewer or not args.reviewer.strip():
                parser.error("--reviewer is required for pilot status, export and comparison")
            reviewer = args.reviewer.strip()
            if args.action == "pilot-status":
                progress = pilot_progress(reviewer)
                result = {key: progress[key] for key in ("total", "completed", "pending", "next_review_id")}
            elif args.action == "pilot-export":
                result = pilot_export(reviewer, args.output or ROOT / "artifacts/pilot_50/annotations")
            elif args.action == "pilot-clarify-init":
                result = build_clarification_queue(reviewer)
            elif args.action == "pilot-clarify-status":
                progress = clarification_progress(reviewer)
                result = {key: progress[key] for key in ("total", "completed", "pending", "next_clarification_id")}
            elif args.action == "pilot-clarify-report":
                result = clarification_report(reviewer, args.output or ROOT / "artifacts/pilot_50/clarification_mapping")
            else:
                result = pilot_compare(reviewer, args.profile,
                                       args.output or ROOT / f"artifacts/pilot_50/comparison_{args.profile}")
    elif args.action == "init":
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
