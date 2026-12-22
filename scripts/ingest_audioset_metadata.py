"""Convert a user-provided AudioSet CSV to quarantined records, without audio access."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantasound.research.audioset_metadata import write_audioset_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path,
                        default=ROOT / "data/taxonomy/quantasound_taxonomy.csv")
    args = parser.parse_args()
    print(json.dumps(write_audioset_metadata(args.csv, args.taxonomy, args.output), indent=2))


if __name__ == "__main__":
    main()
