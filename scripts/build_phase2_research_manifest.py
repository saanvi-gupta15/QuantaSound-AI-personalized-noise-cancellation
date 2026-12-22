"""Build a metadata-only, uploader-safe research manifest from local proposals."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantasound.research.ingest import build_local_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/research/phase2_local_research_manifest_v1.jsonl")
    args = parser.parse_args()
    print(json.dumps(build_local_manifest(args.repo, args.output), indent=2))


if __name__ == "__main__":
    main()
