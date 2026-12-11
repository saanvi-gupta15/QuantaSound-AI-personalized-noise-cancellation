import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from quantasound.inference import predict_audio, predict_for_processing
from quantasound.model import QuantaSoundCNN


class InferenceContractTests(unittest.TestCase):
    def test_only_manually_validated_classes_are_reported_as_recognized(self):
        model=QuantaSoundCNN(2).eval()
        checkpoint={"thresholds":[0.0,0.0]}
        taxonomy=[
            {"class_id":"/m/a","display_name":"validated example","recognition_validated":"true",
             "recognition_status":"validated","separation_available":"false","cancellation_available":"false"},
            {"class_id":"/m/b","display_name":"aspirational example","recognition_validated":"false",
             "recognition_status":"aspirational","separation_available":"false","cancellation_available":"false"},
        ]
        audio=np.sin(2*np.pi*440*np.arange(16000)/16000).astype(np.float32)
        result=predict_audio(audio,16000,model,checkpoint,taxonomy,torch.device("cpu"))
        self.assertEqual([p["class_id"] for p in result["predictions"]],["/m/a"])
        self.assertEqual(set(result["probabilities"]),{"/m/a","/m/b"})
        self.assertIn("inference_ms",result)
        checkpoint["trained_class_ids"]=["/m/a"]
        filtered=predict_audio(audio,16000,model,checkpoint,taxonomy,torch.device("cpu"))
        self.assertEqual(filtered["uncertain_candidates"],[])
        self.assertEqual(set(filtered["probabilities"]),{"/m/a"})

    def test_processing_adapter_returns_actual_trained_labels_and_status(self):
        class FixedLogits(torch.nn.Module):
            def forward(self, features):
                return torch.tensor([[2.0, 0.0]]).repeat(len(features), 1)

        taxonomy=[
            {"class_id":"/m/rain","display_name":"Rain","recognition_validated":"false",
             "recognition_status":"aspirational","separation_available":"false","cancellation_available":"false"},
            {"class_id":"/m/dog","display_name":"Dog","recognition_validated":"false",
             "recognition_status":"aspirational","separation_available":"false","cancellation_available":"false"},
        ]
        checkpoint={"thresholds":[0.5,0.9],"trained_class_ids":["/m/rain","/m/dog"]}
        bundle=(FixedLogits(),checkpoint,taxonomy,torch.device("cpu"))
        audio=np.zeros(16000,dtype=np.float32)
        result=predict_for_processing(audio,16000,"test_audio",model_bundle=bundle)
        self.assertEqual(result["noise_type"],"Rain")
        self.assertEqual(result["detected_sounds"],["Rain"])
        self.assertEqual(set(result["probabilities"]),{"Rain","Dog"})
        self.assertEqual(result["detections"][0]["class_id"],"/m/rain")
        self.assertEqual(result["status"],"research_candidate")
        self.assertFalse(result["automatic_control_allowed"])
        self.assertEqual(result["audio_id"],"test_audio")
        self.assertGreater(result["confidence"],0.8)
        self.assertEqual(result["sample_rate"],16000)

        checkpoint["thresholds"]=[0.99,0.9]
        no_detection=predict_for_processing(audio,16000,model_bundle=bundle)
        self.assertIsNone(no_detection["noise_type"])
        self.assertEqual(no_detection["detected_sounds"],[])
        self.assertEqual(no_detection["status"],"no_detection")


if __name__=="__main__": unittest.main()
