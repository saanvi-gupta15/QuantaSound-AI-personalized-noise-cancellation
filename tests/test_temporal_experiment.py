"""The experimental temporal path must begin at the active CNN's logits."""
import unittest
from pathlib import Path

import torch

from src.quantasound.model import QuantaSoundCNN
from src.quantasound.temporal_experiment import (
    ClipResidualHead, FrozenFocusedEncoder, TemporalResidualHead,
)
from scripts.temporal_source_aware_experiment import masked_bce


class TemporalExperimentTests(unittest.TestCase):
    def test_zero_residual_heads_reproduce_active_logits(self):
        torch.set_num_threads(2)
        root = Path(__file__).resolve().parents[1]
        checkpoint = torch.load(root / "models/experimental/eleven_class_cnn_validation_retuned.pt",
                                map_location="cpu", weights_only=True)
        original = QuantaSoundCNN(11).eval()
        original.load_state_dict(checkpoint["model_state_dict"])
        encoder = FrozenFocusedEncoder(checkpoint).eval()
        clip = ClipResidualHead(checkpoint).eval()
        temporal = TemporalResidualHead(checkpoint).eval()
        wave_features = torch.randn(2, 1, 128, 251)
        with torch.inference_mode():
            expected = original(wave_features)
            sequence = encoder(wave_features)
            self.assertEqual(tuple(sequence.shape), (2, 15, 256))
            torch.testing.assert_close(clip(sequence), expected, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(temporal(sequence), expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(tuple(temporal.frame_logits(sequence).shape), (2, 15, 11))
            scores = temporal.frame_scores(sequence)
            self.assertEqual(tuple(scores.shape), (2, 15, 11))
            self.assertTrue(bool(((scores >= 0) & (scores <= 1)).all()))
        self.assertFalse(any(parameter.requires_grad for parameter in encoder.parameters()))

    def test_unknown_class_never_changes_masked_source_loss(self):
        truth = torch.tensor([[1.0, 0.0]])
        observed = torch.tensor([[1.0, 0.0]])
        weights = torch.ones(2)
        first = masked_bce(torch.tensor([[0.5, -30.0]]), truth, observed, weights)
        second = masked_bce(torch.tensor([[0.5, 30.0]]), truth, observed, weights)
        torch.testing.assert_close(first, second)


if __name__ == "__main__":
    unittest.main()
