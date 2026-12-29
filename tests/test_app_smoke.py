"""Check that the shared shell renders without pretending teammate results exist."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class AppSmokeTests(unittest.TestCase):
    def test_environment_and_future_sections_render(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Environmental Intelligence")
        app.sidebar.radio[0].set_value("50-Recording Pilot").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "50-recording listening pilot")
        app.sidebar.radio[0].set_value("Personalized ANC Studio").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Personalized ANC Studio")
        app.sidebar.radio[0].set_value("Quantum Lab").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Quantum Lab")
        app.sidebar.radio[0].set_value("Controlled Integration Demo").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Controlled Integration Demo")


if __name__ == "__main__":
    unittest.main()
