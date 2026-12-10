"""Build QuantaSound's 527-class AudioSet label registry from source metadata."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def build_taxonomy(index_path: Path, ontology_path: Path, output_path: Path) -> int:
    nodes = json.loads(ontology_path.read_text(encoding="utf-8"))
    by_id = {node["id"]: node for node in nodes}
    parents: dict[str, list[str]] = {node_id: [] for node_id in by_id}
    for parent in nodes:
        for child_id in parent.get("child_ids", []):
            if child_id in parents:
                parents[child_id].append(parent["id"])

    with index_path.open(encoding="utf-8-sig", newline="") as source:
        labels = list(csv.DictReader(source))
    if len(labels) != 527:
        raise ValueError(f"Expected 527 AudioSet labels, found {len(labels)}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "index", "class_id", "display_name", "parent_ids",
        "recognition_status", "recognition_validated",
        "separation_available", "cancellation_available",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in labels:
            class_id = row["mid"]
            node = by_id.get(class_id)
            name = row["display_name"]
            if node and node["name"] != name:
                raise ValueError(f"Label mismatch for {class_id}: {name!r} != {node['name']!r}")
            writer.writerow({
                "index": row["index"],
                "class_id": class_id,
                "display_name": name,
                "parent_ids": json.dumps(parents.get(class_id, []), separators=(",", ":")),
                "recognition_status": "aspirational",
                "recognition_validated": "false",
                "separation_available": "false",
                "cancellation_available": "false",
            })
    return len(labels)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=root / "data/taxonomy/class_labels_indices.csv")
    parser.add_argument("--ontology", type=Path, default=root / "data/taxonomy/audioset_ontology.json")
    parser.add_argument("--output", type=Path, default=root / "data/taxonomy/quantasound_taxonomy.csv")
    args = parser.parse_args()
    count = build_taxonomy(args.index, args.ontology, args.output)
    print(f"Wrote {count} AudioSet label rows to {args.output}")


if __name__ == "__main__":
    main()
