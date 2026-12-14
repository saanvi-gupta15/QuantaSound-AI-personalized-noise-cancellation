"""The mixed-audio view must use late windows and keep multiple sound labels."""
import unittest

import numpy as np

from quantasound.full_clip_scan import compare_user_labels, scan_full_clip


class FullClipScanTests(unittest.TestCase):
    def test_late_overlapping_sounds_are_in_whole_clip_result(self):
        rate = 16000
        audio = np.zeros(10 * rate, dtype=np.float32)
        audio[6 * rate:] = 0.2

        def predictor(segment, sample_rate):
            active = float(np.mean(segment)) > 0.05
            return {"probabilities": {"Train": 0.9 if active else 0.01,
                                      "Siren": 0.8 if active else 0.02},
                    "detected_sounds": ["Train", "Siren"] if active else [],
                    "status": "research_candidate" if active else "no_detection"}

        result = scan_full_clip(audio, rate, predictor=predictor)
        self.assertEqual(result["window_count"], 4)
        self.assertEqual(result["windows"][0]["main_detected_sounds"], [])
        self.assertEqual(result["detected_sounds"], ["Siren", "Train"])
        self.assertGreater(result["sounds"][0]["main_windows"], 0)

    def test_experimental_label_joins_without_replacing_main_result(self):
        audio = np.ones(16000, dtype=np.float32) * 0.1
        extra = {"windows": [{"start_s": 0.0,
                              "detected_sounds": ["Screaming"]}],
                 "detected_window_counts": {"Screaming": 1},
                 "probabilities": {"Screaming": 0.7}}
        result = scan_full_clip(audio, 16000,
                                predictor=lambda segment, rate: {
                                    "probabilities": {"Train": 0.2},
                                    "detected_sounds": [], "status": "no_detection"},
                                experimental_scan=extra)
        self.assertEqual(result["detected_sounds"], ["Screaming"])
        self.assertEqual(result["main_trained_class_count"], 1)
        self.assertEqual(result["experimental_class_count"], 1)

    def test_user_can_see_flagged_missed_and_unsupported_sounds(self):
        scan = {"sounds": [{"sound": "Computer keyboard", "detected": False},
                           {"sound": "Siren", "detected": True}],
                "detected_sounds": ["Siren"]}
        comparison = compare_user_labels(scan, "keyboard, music, siren")
        self.assertEqual([row["result"] for row in comparison["user_descriptions"]],
                         ["Missed", "No trained output", "Flagged"])


if __name__ == "__main__":
    unittest.main()
