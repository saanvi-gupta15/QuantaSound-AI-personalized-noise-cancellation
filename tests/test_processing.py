
import unittest

import numpy as np

from quantasound.processing import process_audio


class ProcessingTests(unittest.TestCase):

    def setUp(self):
        sample_rate = 16000
        duration = 1.0
        t = np.arange(int(sample_rate * duration)) / sample_rate

        self.clean = (
            0.3 * np.sin(2 * np.pi * 440 * t)
        )

        rng = np.random.default_rng(42)
        self.reference = rng.normal(0, 0.1, len(t))

        noise = np.convolve(
            self.reference,
            [0.7, 0.3],
            mode="full"
        )[:len(t)]

        self.mixed = self.clean + noise
        self.sample_rate = sample_rate

    def test_lms_processing_returns_expected_structure(self):
        result = process_audio(
            self.mixed,
            self.reference,
            self.sample_rate,
            filter_config={
                "algorithm": "LMS",
                "filter_length": 8,
                "step_size": 0.01,
            },
            clean_reference=self.clean,
        )

        self.assertIn("processed_audio", result)
        self.assertIn("estimated_noise", result)
        self.assertIn("metrics", result)
        self.assertEqual(result["algorithm"], "LMS")

    def test_all_algorithms_process_audio(self):
        for algorithm in ["LMS", "NLMS", "RLS"]:
            with self.subTest(algorithm=algorithm):
                result = process_audio(
                    self.mixed,
                    self.reference,
                    self.sample_rate,
                    filter_config={
                        "algorithm": algorithm,
                        "filter_length": 8,
                    },
                )

                self.assertEqual(
                    len(result["processed_audio"]),
                    len(self.mixed),
                )

                self.assertTrue(
                    np.isfinite(result["processed_audio"]).all()
                )

    def test_suppression_strength_zero_bypasses_cancellation(self):
        result = process_audio(
            self.mixed,
            self.reference,
            self.sample_rate,
            preferences={"suppression_strength": 0},
        )

        np.testing.assert_allclose(
            result["processed_audio"],
            self.mixed,
        )

    def test_invalid_algorithm_is_rejected(self):
        with self.assertRaises(ValueError):
            process_audio(
                self.mixed,
                self.reference,
                self.sample_rate,
                filter_config={"algorithm": "INVALID"},
            )

    def test_snr_is_not_fabricated_without_clean_reference(self):
        result = process_audio(
            self.mixed,
            self.reference,
            self.sample_rate,
        )

        self.assertIsNone(result["metrics"]["input_snr_db"])
        self.assertIsNone(result["metrics"]["output_snr_db"])


if __name__ == "__main__":
    unittest.main()
