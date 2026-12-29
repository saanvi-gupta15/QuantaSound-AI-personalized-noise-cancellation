
"""Verify the existing components join on one controlled fixture."""
import unittest
from pathlib import Path
from unittest.mock import patch

from jsonschema import ValidationError
from streamlit.testing.v1 import AppTest

from quantasound.integration_demo import run_controlled_fixture_demo
from quantasound.service import (
    predict_sound_context as real_predict_sound_context,
)


class IntegratedFixtureDemoTests(unittest.TestCase):
    def test_both_profiles_join_recorded_qaoa_choice_and_anc(self):
        for profile, output_count in (("broad", 47), ("focused", 11)):
            with self.subTest(profile=profile):
                result = run_controlled_fixture_demo(
                    profile, "controlled_3_source_v1"
                )
                report = result["report"]
                context = report["sound_context"]

                self.assertEqual(report["audio_id"], context["audio_id"])
                self.assertEqual(
                    report["audio"]["mode"], "controlled_integration"
                )
                self.assertEqual(context["recognition_profile"], profile)
                self.assertEqual(
                    len(context["probabilities_by_class_id"]), output_count
                )
                self.assertFalse(context["automatic_control_allowed"])
                self.assertFalse(report["classifier_selected_filter"])
                self.assertEqual(
                    report["optimization"]["filter_config"]["algorithm"],
                    report["processing"]["algorithm"],
                )
                self.assertFalse(
                    report["optimization"]["quantum_advantage_claimed"]
                )
                self.assertEqual(
                    result["original_audio"].shape,
                    result["processed_audio"].shape,
                )
                self.assertGreater(
                    report["processing"]["metrics"]["output_snr_db"],
                    report["processing"]["metrics"]["input_snr_db"],
                )

    def test_rejects_mismatched_audio_id(self):
        def mismatched_context(packet, profile):
            context = real_predict_sound_context(packet, profile)
            context["audio_id"] = "deliberately_wrong_audio_id"
            return context

        with patch(
            "quantasound.integration_demo.predict_sound_context",
            side_effect=mismatched_context,
        ):
            with self.assertRaisesRegex(
                ValueError, "Classifier context cannot be joined safely"
            ):
                run_controlled_fixture_demo(
                    "broad", "controlled_3_source_v1"
                )

    def test_rejects_automatic_control_enabled(self):
        def unsafe_context(packet, profile):
            context = real_predict_sound_context(packet, profile)
            context["automatic_control_allowed"] = True
            return context

        with patch(
            "quantasound.integration_demo.predict_sound_context",
            side_effect=unsafe_context,
        ):
            with self.assertRaises(ValidationError):
                run_controlled_fixture_demo(
                    "broad", "controlled_3_source_v1"
                )

    def test_shared_app_runs_controlled_demo(self):
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"),
            default_timeout=60,
        ).run()

        app.sidebar.radio[0].set_value(
            "Controlled Integration Demo"
        ).run()
        self.assertFalse(app.exception)

        next(
            button for button in app.button
            if button.label == "Run controlled integration"
        ).click().run()

        self.assertFalse(app.exception)
        self.assertTrue(
            any("controlled_2_source_v1" in item.value for item in app.success)
        )


if __name__ == "__main__":
    unittest.main()
