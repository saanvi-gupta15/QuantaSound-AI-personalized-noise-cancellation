
"""Tests for QuantaSound adaptive noise cancellation."""

import unittest

import numpy as np

from quantasound.anc import lms, nlms, rls


class ANCTests(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(42)

        sample_count = 4000
        sample_rate = 16000

        self.clean = np.sin(
            2 * np.pi * 440 * np.arange(sample_count) / sample_rate
        )

        self.reference = rng.normal(0, 0.2, sample_count)

        self.noise = np.convolve(
            self.reference,
            [0.7, 0.3],
            mode="full"
        )[:sample_count]

        self.mixed = self.clean + self.noise

    # ---------------- LMS TESTS ----------------

    def test_lms_output_shape(self):
        result = lms(self.mixed, self.reference)

        self.assertEqual(result["output"].shape, self.mixed.shape)
        self.assertEqual(result["algorithm"], "LMS")

    def test_lms_output_is_finite(self):
        result = lms(self.mixed, self.reference)

        self.assertTrue(np.isfinite(result["output"]).all())

    def test_lms_reduces_noise(self):
        result = lms(
            self.mixed,
            self.reference,
            filter_length=8,
            step_size=0.01
        )

        before = np.mean((self.mixed - self.clean) ** 2)
        after = np.mean((result["output"] - self.clean) ** 2)

        self.assertLess(after, before)

    # ---------------- NLMS TESTS ----------------

    def test_nlms_output_shape(self):
        result = nlms(self.mixed, self.reference)

        self.assertEqual(result["output"].shape, self.mixed.shape)
        self.assertEqual(result["algorithm"], "NLMS")

    def test_nlms_output_is_finite(self):
        result = nlms(self.mixed, self.reference)

        self.assertTrue(np.isfinite(result["output"]).all())

    def test_nlms_reduces_noise(self):
        result = nlms(
            self.mixed,
            self.reference,
            filter_length=8,
            step_size=0.05
        )

        before = np.mean((self.mixed - self.clean) ** 2)
        after = np.mean((result["output"] - self.clean) ** 2)

        self.assertLess(after, before)

    # ---------------- RLS TESTS ----------------

    def test_rls_output_shape(self):
        result = rls(self.mixed, self.reference)

        self.assertEqual(result["output"].shape, self.mixed.shape)
        self.assertEqual(result["algorithm"], "RLS")

    def test_rls_output_is_finite(self):
        result = rls(self.mixed, self.reference)

        self.assertTrue(np.isfinite(result["output"]).all())

    def test_rls_reduces_noise(self):
        result = rls(
            self.mixed,
            self.reference,
            filter_length=8,
            forgetting_factor=0.99,
            delta=1.0
        )

        before = np.mean((self.mixed - self.clean) ** 2)
        after = np.mean((result["output"] - self.clean) ** 2)

        self.assertLess(after, before)

    # ---------------- VALIDATION TESTS ----------------

    def test_invalid_signals_are_rejected(self):

        with self.assertRaises(ValueError):
            lms(np.array([1, 2]), np.array([1]))

        with self.assertRaises(ValueError):
            nlms(np.array([np.nan]), np.array([1]))

        with self.assertRaises(ValueError):
            rls(np.array([]), np.array([]))

    def test_invalid_parameters_are_rejected(self):

        with self.assertRaises(ValueError):
            lms(self.mixed, self.reference, filter_length=0)

        with self.assertRaises(ValueError):
            nlms(self.mixed, self.reference, step_size=2.5)

        with self.assertRaises(ValueError):
            rls(self.mixed, self.reference, forgetting_factor=0)


if __name__ == "__main__":
    unittest.main()
