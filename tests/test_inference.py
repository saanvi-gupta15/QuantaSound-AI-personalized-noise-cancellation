import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from quantasound.inference import predict_audio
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


if __name__=="__main__": unittest.main()
