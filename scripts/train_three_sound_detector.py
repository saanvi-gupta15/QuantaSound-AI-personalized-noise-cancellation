"""Train a random-initialized Train/Siren/Screaming classifier on new sources."""
from __future__ import annotations

import json
from pathlib import Path

import scripts.train_focused_candidate as feature_cache
import scripts.train_six_sound_detector as trainer


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    manifest = ROOT / "data/manifests/three_sound_experiment.jsonl"
    feature_cache.MANIFEST = manifest
    feature_cache.OUTPUT = ROOT / "artifacts/three_sound_feature_cache"
    trainer.MANIFEST = manifest
    trainer.OUTPUT = ROOT / "artifacts/three_sound_detector"
    trainer.CLASS_NAMES = ("Train", "Siren", "Screaming")
    result = trainer.run(epochs=14, seed=2033, batch_size=16,
                         dataset_weights={"FSD50K": 2.0,
                                          "UserProvidedSound": 8.0},
                         samples_per_epoch=1200,
                         checkpoint_filename="three_sound_cnn.pt")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
