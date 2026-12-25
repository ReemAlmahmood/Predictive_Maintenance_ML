"""Six valid input checks and four invalid input checks."""
import unittest
from copy import deepcopy
from pathlib import Path
import json
from predict import prepare_input, predict
import joblib

BASE = Path(__file__).resolve().parent


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = json.loads((BASE / "example_input.json").read_text())
        cls.scaler = joblib.load(BASE / "scaler.joblib")
        cls.columns = joblib.load(BASE / "feature_columns.joblib")

    def test_six_valid_inputs(self):
        for typ in ("L", "M", "H"):
            for torque in (20.0, 55.0):
                with self.subTest(type=typ, torque=torque):
                    sample = dict(self.example, type=typ, torque_nm=torque)
                    result = predict(sample)
                    self.assertIn(result["prediction"], (0, 1))
                    self.assertEqual(result["model_version"], "random-forest-capstone-v1")

    def test_missing_field(self):
        sample = deepcopy(self.example)
        del sample["torque_nm"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            prepare_input(sample, self.scaler, self.columns)

    def test_unsupported_type(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            prepare_input(dict(self.example, type="X"), self.scaler, self.columns)

    def test_non_numeric(self):
        with self.assertRaisesRegex(ValueError, "finite number"):
            prepare_input(dict(self.example, torque_nm="high"), self.scaler, self.columns)

    def test_non_finite(self):
        with self.assertRaisesRegex(ValueError, "finite number"):
            prepare_input(dict(self.example, torque_nm=float("inf")), self.scaler, self.columns)


if __name__ == "__main__":
    unittest.main()
