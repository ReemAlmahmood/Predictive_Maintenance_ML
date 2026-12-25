"""Local raw-input prediction client for the IT7207 Random Forest model."""
import argparse
import json
import math
from pathlib import Path
import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent
NUMERIC = {
    "air_temperature_k": "Air temperature [K]",
    "process_temperature_k": "Process temperature [K]",
    "rotational_speed_rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
MODEL_VERSION = "random-forest-capstone-v1"


def prepare_input(payload, scaler, columns):
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object")
    expected = {"type", *NUMERIC.keys()}
    missing = expected - set(payload)
    if missing:
        raise ValueError("Missing required field(s): " + ", ".join(sorted(missing)))
    if payload["type"] not in ("L", "M", "H"):
        raise ValueError("Unsupported type: expected L, M, or H")
    row = {}
    for key, column in NUMERIC.items():
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        row[column] = float(value)
    for typ in ("H", "L", "M"):
        row[f"Type_{typ}"] = int(payload["type"] == typ)
    df = pd.DataFrame([row]).reindex(columns=columns)
    numerical = list(NUMERIC.values())
    df[numerical] = scaler.transform(df[numerical])
    return df


def predict(payload, base=BASE):
    base = Path(base)
    scaler = joblib.load(base / "scaler.joblib")
    columns = joblib.load(base / "feature_columns.joblib")
    model = joblib.load(base / "random_forest_model.joblib")
    features = prepare_input(payload, scaler, columns)
    label = int(model.predict(features)[0])
    return {"prediction": label, "label": "failure" if label else "no failure", "model_version": MODEL_VERSION}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict machine failure from raw machine readings")
    parser.add_argument("--input", required=True, help="Path to a JSON input file")
    args = parser.parse_args()
    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)
    print(json.dumps(predict(data), indent=2))
