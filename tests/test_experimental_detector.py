"""Check the optional detector cannot label silent input as a sound."""
import unittest

import numpy as np

from quantasound.experimental_detector import scan_experimental_sounds


class ExperimentalDetectorTests(unittest.TestCase):
    def test_silence_has_no_sound_detection(self):
        checkpoint = {"thresholds": [0.4, 0.3, 0.4]}
        forests = {"thresholds": {"Train": 0.4, "Screaming": 0.4}}
        result = scan_experimental_sounds(np.zeros(16000, dtype=np.float32), 16000,
                                          (None, checkpoint, forests, {}))
        self.assertEqual(result["detected_sounds"], [])
        self.assertIsNone(result["noise_type"])
        self.assertEqual(result["probabilities"],
                         {"Train": 0.0, "Siren": 0.0, "Screaming": 0.0})


if __name__ == "__main__":
    unittest.main()
