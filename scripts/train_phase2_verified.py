"""Explicit research trainer; requires reviewed exact-crop labels and separate approval for long runs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantasound.research.training import run_verified_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--class-ids", type=Path, required=True,
                        help="JSON array of ordered AudioSet class IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--resume", type=Path,
                        help="Resume an epoch checkpoint with the same manifest, classes and seed")
    args = parser.parse_args()
    class_ids = json.loads(args.class_ids.read_text(encoding="utf-8"))
    if not isinstance(class_ids, list) or not all(isinstance(x, str) for x in class_ids):
        raise ValueError("class-ids file must contain a JSON array of strings")
    result = run_verified_experiment(args.manifest, class_ids, args.repo, args.output,
                                     epochs=args.epochs, batch_size=args.batch_size,
                                     device=args.device, resume=args.resume)
    print(json.dumps({key: result[key] for key in ("checkpoint", "train_examples",
                                                  "validation_examples", "test_evaluated")}, indent=2))


if __name__ == "__main__":
    main()
