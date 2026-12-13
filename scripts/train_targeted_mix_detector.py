"""Train the six-sound detector with the two source-disjoint triplet recipes."""
from __future__ import annotations

import json
from pathlib import Path

import scripts.train_focused_candidate as feature_cache
import scripts.train_six_sound_detector as six


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = ROOT / "data/manifests/focus_triplet_experiment.jsonl"
    feature_cache.MANIFEST = manifest
    feature_cache.OUTPUT = ROOT / "artifacts/targeted_mix_feature_cache"
    six.MANIFEST = manifest
    six.OUTPUT = ROOT / "artifacts/targeted_mix_detector"
    print(json.dumps(six.run(epochs=14, seed=2032, batch_size=16), indent=2))


if __name__ == "__main__":
    main()
