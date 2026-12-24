import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from quantasound.features import log_mel_spectrogram, resample_mono
from quantasound.model import QuantaSoundCNN
from quantasound.train import sweep_validation_thresholds
from quantasound.baseline import summarize_log_mel


class FromScratchModelTests(unittest.TestCase):
    def test_custom_cnn_has_independent_class_logits_and_gradients(self):
        model=QuantaSoundCNN(num_classes=7)
        x=torch.randn(2,1,128,251)
        output=model(x)
        self.assertEqual(tuple(output.shape),(2,7))
        output.sum().backward()
        self.assertIsNotNone(model.classifier[-1].weight.grad)

    def test_initialization_is_random_and_repeatable_with_seed(self):
        torch.manual_seed(20); first=QuantaSoundCNN(3).classifier[-1].weight.detach().clone()
        torch.manual_seed(20); second=QuantaSoundCNN(3).classifier[-1].weight.detach().clone()
        torch.manual_seed(21); third=QuantaSoundCNN(3).classifier[-1].weight.detach().clone()
        self.assertTrue(torch.equal(first,second))
        self.assertFalse(torch.equal(first,third))

    def test_avg_max_pooling_keeps_legacy_head_and_doubles_experimental_head(self):
        legacy=QuantaSoundCNN(11)
        experimental=QuantaSoundCNN(11,pooling="avg_max")
        self.assertEqual(legacy.classifier[-1].in_features,256)
        self.assertEqual(experimental.classifier[-1].in_features,512)
        self.assertEqual(tuple(experimental(torch.randn(1,1,128,251)).shape),(1,11))

    def test_threshold_sweep_ignores_unknown_and_saves_class_ids(self):
        logits=np.array([[2.0],[-2.0],[10.0],[10.0]],dtype=np.float32)
        targets=np.array([[1.0],[0.0],[-1.0],[np.nan]],dtype=np.float32)
        observed=np.ones_like(targets,dtype=bool)
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/"thresholds.json"
            selected=sweep_validation_thresholds(logits,targets,observed,["horn"],output)
            self.assertTrue(output.is_file())
            self.assertGreaterEqual(selected["horn"],0.15)
            self.assertLessEqual(selected["horn"],0.85)

    def test_log_mel_shape_and_audio_resampling(self):
        audio=np.sin(2*np.pi*440*np.arange(8000)/8000).astype(np.float32)
        resampled=resample_mono(audio,8000)
        features=log_mel_spectrogram(audio,8000)
        self.assertEqual(resampled.size,16000)
        self.assertEqual(tuple(features.shape),(1,128,251))
        self.assertTrue(torch.isfinite(features).all())

    def test_random_forest_feature_summary_is_finite_and_fixed_width(self):
        summary=summarize_log_mel(np.ones((1,128,251),dtype=np.float32))
        self.assertEqual(summary.shape,(512,))
        self.assertTrue(np.isfinite(summary).all())


if __name__=="__main__": unittest.main()
