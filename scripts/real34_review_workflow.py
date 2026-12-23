"""Initialize, inspect or export the existing append-only listening workflow for 34 files."""
import argparse
import json
from pathlib import Path

from src.quantasound.ground_truth import (REAL34_HISTORY, REAL34_REVIEW,
                                         build_real34_review_manifest,
                                         pilot_export_rows, pilot_progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["init", "status", "export"])
    parser.add_argument("--reviewer", help="Stable reviewer ID for status or export")
    parser.add_argument("--output", type=Path, help="JSONL export path")
    args = parser.parse_args()
    info = build_real34_review_manifest()
    if args.action == "init":
        print(json.dumps(info, indent=2))
        return
    if not args.reviewer:
        parser.error("--reviewer is required for status and export")
    progress = pilot_progress(args.reviewer, pilot_path=REAL34_REVIEW, history_path=REAL34_HISTORY)
    if args.action == "status":
        print(json.dumps({"reviewer_id": args.reviewer, "total": progress["total"],
                          "completed": progress["completed"], "pending": progress["pending"]}, indent=2))
        return
    output = args.output or Path("artifacts/real34_review") / f"{args.reviewer}_latest.jsonl"
    if output.exists():
        parser.error("Export exists; choose a new output path to preserve the earlier snapshot")
    exported = pilot_export_rows(args.reviewer, pilot_path=REAL34_REVIEW, history_path=REAL34_HISTORY)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in exported), encoding="utf-8")
    print(json.dumps({"reviewer_id": args.reviewer, "exported": len(exported),
                      "output": str(output), "status": "single_reviewer_not_adjudicated"}, indent=2))


if __name__ == "__main__":
    main()
