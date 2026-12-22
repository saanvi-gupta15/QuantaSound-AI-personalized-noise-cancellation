import tempfile
import unittest
import json
from pathlib import Path

import jsonschema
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
        audio=np.sin(2*np.pi*440*np.arange(16000)/16000).astype(np.float32)*0.1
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
        schema_path=Path(__file__).resolve().parents[1]/"data/schemas/sound_context.schema.json"
        jsonschema.validate(result,json.loads(schema_path.read_text(encoding="utf-8")))

        checkpoint["thresholds"]=[0.99,0.9]
        no_detection=predict_for_processing(audio,16000,model_bundle=bundle)
        self.assertIsNone(no_detection["noise_type"])
        self.assertEqual(no_detection["detected_sounds"],[])
        self.assertEqual(no_detection["status"],"no_detection")

    def test_digital_silence_is_not_labeled_as_a_sound(self):
        class AlwaysPositive(torch.nn.Module):
            def forward(self, features):
                return torch.full((len(features),1),10.0)

        taxonomy=[{"class_id":"/m/a","display_name":"Sneeze",
                   "recognition_validated":"false","recognition_status":"aspirational",
                   "separation_available":"false","cancellation_available":"false"}]
        bundle=(AlwaysPositive(),{"thresholds":[0.5],"trained_class_ids":["/m/a"]},
                taxonomy,torch.device("cpu"))
        result=predict_for_processing(np.zeros(16000,dtype=np.float32),16000,model_bundle=bundle)
        self.assertEqual(result["status"],"silence")
        self.assertEqual(result["detected_sounds"],[])
        self.assertIsNone(result["noise_type"])
        self.assertEqual(result["probabilities"],{"Sneeze":0.0})

    def test_silence_guard_uses_the_four_second_model_window(self):
        class AlwaysPositive(torch.nn.Module):
            def forward(self, features):
                return torch.full((len(features), 1), 10.0)

        taxonomy = [{"class_id": "/m/a", "display_name": "Tone",
                     "recognition_validated": "false", "recognition_status": "aspirational",
                     "separation_available": "false", "cancellation_available": "false"}]
        bundle = (AlwaysPositive(), {"thresholds": [0.5], "trained_class_ids": ["/m/a"]},
                  taxonomy, torch.device("cpu"))
        audio = np.concatenate([np.zeros(4 * 16000, dtype=np.float32),
                                np.ones(16000, dtype=np.float32) * 0.3])
        result = predict_for_processing(audio, 16000, model_bundle=bundle)
        self.assertEqual(result["status"], "silence")
        self.assertEqual(result["detected_sounds"], [])
        self.assertEqual(result["analysis_window_end_s"], 4.0)

    def test_integer_pcm_and_float_audio_use_same_scale(self):
        class MeanOutput(torch.nn.Module):
            def forward(self, features):
                return features.mean(dim=(1,2,3),keepdim=False).unsqueeze(1)

        taxonomy=[{"class_id":"/m/a","display_name":"Tone",
                   "recognition_validated":"false","recognition_status":"aspirational",
                   "separation_available":"false","cancellation_available":"false"}]
        checkpoint={"thresholds":[0.5],"trained_class_ids":["/m/a"]}
        bundle=(MeanOutput(),checkpoint,taxonomy,torch.device("cpu"))
        pcm=(np.sin(2*np.pi*440*np.arange(16000)/16000)*10000).astype(np.int16)
        integer=predict_for_processing(pcm,16000,model_bundle=bundle)
        floating=predict_for_processing(pcm.astype(np.float32)/32768,16000,model_bundle=bundle)
        self.assertAlmostEqual(integer["probabilities"]["Tone"],floating["probabilities"]["Tone"],places=6)


if __name__=="__main__": unittest.main()
