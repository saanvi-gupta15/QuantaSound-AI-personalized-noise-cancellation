"""Scan a complete recording in overlapping windows for multiple sounds."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable

import numpy as np

from .features import resample_mono
from .inference import predict_for_processing


ALIASES = {"keyboard": "Computer keyboard", "typing": "Computer keyboard",
           "scream": "Screaming", "talking": "Speech", "voices": "Speech"}


def window_starts(duration_s: float, window_s: float = 4.0,
                  step_s: float = 2.0) -> list[float]:
    if duration_s <= 0 or step_s <= 0:
        raise ValueError("Duration and window step must be positive")
    last = max(0.0, duration_s - window_s)
    starts = np.arange(0.0, last + 1e-9, step_s).tolist()
    if not starts or last - starts[-1] > 0.1:
        starts.append(last)
    return starts


def scan_full_clip(audio: np.ndarray, sample_rate: int,
                   *, predictor: Callable = predict_for_processing,
                   experimental_scan: dict | None = None) -> dict:
    """Keep main and experimental scores distinct while reporting their union."""
    samples = np.asarray(audio)
    duration_s = len(resample_mono(samples, sample_rate, sample_rate)) / sample_rate
    starts = window_starts(duration_s)
    extra_windows = experimental_scan["windows"] if experimental_scan else None
    if extra_windows is not None and (len(extra_windows) != len(starts) or any(
            abs(extra_windows[index]["start_s"] - start) > 0.002
            for index, start in enumerate(starts))):
        raise ValueError("Experimental windows do not match the main scan")
    main_counts: Counter[str] = Counter()
    main_peak: dict[str, float] = {}
    windows = []
    first_prediction = None
    for index, start in enumerate(starts):
        first = round(start * sample_rate)
        segment = samples[first:first + 4 * sample_rate]
        prediction = predictor(segment, sample_rate)
        if first_prediction is None:
            first_prediction = prediction
        main_names = list(prediction["detected_sounds"])
        main_counts.update(main_names)
        for name, score in prediction["probabilities"].items():
            main_peak[name] = max(main_peak.get(name, 0.0), float(score))
        extra_names = (list(extra_windows[index]["detected_sounds"])
                       if extra_windows is not None else [])
        windows.append({"start_s": round(start, 3),
                        "end_s": round(min(start + 4.0, duration_s), 3),
                        "main_detected_sounds": main_names,
                        "experimental_detected_sounds": extra_names,
                        "main_probabilities": prediction["probabilities"],
                        "main_probabilities_by_class_id": prediction.get("probabilities_by_class_id"),
                        "main_detections": prediction.get("detections"),
                        "model_version": prediction.get("model_version"),
                        "main_status": prediction["status"]})
    extra_counts = (experimental_scan["detected_window_counts"]
                    if experimental_scan else {})
    extra_peak = experimental_scan["probabilities"] if experimental_scan else {}
    names = set(main_peak) | set(extra_peak)
    sounds = []
    for name in names:
        main_count = int(main_counts[name])
        extra_count = int(extra_counts.get(name, 0))
        sounds.append({"sound": name, "main_windows": main_count,
                       "experimental_windows": extra_count,
                       "main_peak_score": main_peak.get(name),
                       "experimental_peak_score": extra_peak.get(name),
                       "detected": bool(main_count or extra_count)})
    sounds.sort(key=lambda row: (-max(row["main_windows"], row["experimental_windows"]),
                                 row["sound"]))
    return {"schema_version": "1.0", "duration_s": duration_s,
            "window_duration_s": 4.0, "window_step_s": 2.0,
            "window_count": len(windows),
            "main_trained_class_count": len(main_peak),
            "experimental_class_count": len(extra_peak),
            "unique_scanned_class_count": len(names),
            "detected_sounds": [row["sound"] for row in sounds if row["detected"]],
            "sounds": sounds, "windows": windows,
            "first_window_main_prediction": first_prediction,
            "main_model_version": first_prediction.get("model_version") if first_prediction else None,
            "experimental": experimental_scan,
            "limitations": "This is a window-based research scan, not accuracy or source separation. Main and experimental scores are uncalibrated and must not be compared to each other. A missing label may be untrained, faint, or missed."}


def compare_user_labels(scan: dict, comma_separated: str) -> dict:
    """Classify user-listed sounds as flagged, missed, or without an output."""
    available = {row["sound"].casefold(): row for row in scan["sounds"]}
    checks = []
    canonical = set()
    for raw in comma_separated.split(","):
        typed = raw.strip()
        if not typed:
            continue
        name = ALIASES.get(typed.casefold(), typed)
        row = available.get(name.casefold())
        if row is None:
            checks.append({"user_sound": typed, "matched_class": None,
                           "result": "No trained output"})
        else:
            canonical.add(row["sound"])
            checks.append({"user_sound": typed, "matched_class": row["sound"],
                           "result": "Flagged" if row["detected"] else "Missed"})
    unlisted = [name for name in scan["detected_sounds"] if name not in canonical]
    return {"user_descriptions": checks, "other_model_candidates": unlisted,
            "limitations": "User descriptions are not independently verified; unlisted candidates are not proven false positives."}
