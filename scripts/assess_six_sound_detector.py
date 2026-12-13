"""Check six-sound detector against old classes and private external examples."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/six_sound_detector/assessment.json"
REPORT = ROOT / "artifacts/six_sound_detector/training_report.json"
OLD_FSD = ROOT / "reports/focused_training/candidate_comparison.json"
OLD_ESC = ROOT / "reports/esc50/per_class_results.csv"
RECORDINGS = {
    "train_speech_music": ROOT / "artifacts/microphone_sample/first_recording_six_sound_review.json",
    "keyboard_music_siren": ROOT / "artifacts/microphone_sample/second_recording_six_sound_review.json",
}
SHARED = ("Computer keyboard", "Siren", "Train", "Cat")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--first-review", type=Path, default=RECORDINGS["train_speech_music"])
    parser.add_argument("--second-review", type=Path, default=RECORDINGS["keyboard_music_siren"])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    old_fsd = json.loads(OLD_FSD.read_text(encoding="utf-8"))["focus_fsd50k_eval"]["original"]
    with OLD_ESC.open(encoding="utf-8", newline="") as stream:
        old_esc = {row["display_name"]: row for row in csv.DictReader(stream)}
    old_class_regressions = []
    comparison = {}
    for name in SHARED:
        baseline_esc = float(old_esc[name]["cnn_f1"])
        current_esc = report["subsets"]["test"]["esc50"]["per_class"][name]["f1"]
        baseline_fsd = old_fsd[name]["f1"]
        current_fsd = report["subsets"]["test"]["fsd50k"]["per_class"][name]["f1"]
        comparison[name] = {"original_esc_f1": baseline_esc,
                            "candidate_esc_f1": current_esc,
                            "original_fsd_f1": baseline_fsd,
                            "candidate_fsd_f1": current_fsd}
        if current_esc + 1e-9 < baseline_esc or current_fsd + 1e-9 < baseline_fsd:
            old_class_regressions.append(name)
    new_class_metrics = {name: report["subsets"]["test"]["fsd50k"]["per_class"][name]
                         for name in ("Music", "Speech")}
    new_class_gate = all(row["precision"] >= 0.8 and row["recall"] >= 0.7
                         for row in new_class_metrics.values())
    external = {}
    for label, path in {"train_speech_music": args.first_review,
                        "keyboard_music_siren": args.second_review}.items():
        review = json.loads(path.read_text(encoding="utf-8"))
        names = review["windows"][0]["classes"].keys()
        external[label] = {name: sum(bool(window["classes"][name]["detected"])
                                     for window in review["windows"])
                           for name in names}
        external[label]["windows"] = len(review["windows"])
    first = external["train_speech_music"]
    second = external["keyboard_music_siren"]
    external_gate = (all(first[name] > 0 for name in ("Train", "Speech", "Music")) and
                     all(second[name] > 0 for name in ("Computer keyboard", "Music", "Siren")) and
                     first["Cat"] == 0 and second["Cat"] == 0)
    assessment = {"original_class_comparison": comparison,
                  "old_class_regressions": old_class_regressions,
                  "new_class_fsd50k_test": new_class_metrics,
                  "new_class_precision_recall_gate": new_class_gate,
                  "external_recording_detected_window_counts": external,
                  "external_presence_gate": external_gate,
                  "eligible_for_app_integration": (not old_class_regressions and
                                                   new_class_gate and external_gate),
                  "limitations": "External descriptions have no timestamps; window counts are diagnostic, not accuracy estimates. The FSD50K subset is selected and limited, not the full dataset."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(assessment, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"old_class_regressions": old_class_regressions,
                      "new_class_precision_recall_gate": new_class_gate,
                      "external_presence_gate": external_gate,
                      "eligible_for_app_integration": assessment["eligible_for_app_integration"]},
                     indent=2))


if __name__ == "__main__":
    main()
