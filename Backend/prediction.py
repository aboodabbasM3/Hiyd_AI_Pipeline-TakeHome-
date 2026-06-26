import pandas as pd
import numpy as np
import joblib
import json
import sys
import os

FEATURES = [
    'heart_rate', 'steps', 'motion_context', 'sleep_stage', 'active_energy_Cal',
    'caffeine_mg', 'meal_calories', 'alcohol_units',
    'heart_rate_roll6_mean', 'steps_roll6_mean', 'active_energy_Cal_roll6_mean',
    'caffeine_mg_roll6_mean', 'meal_calories_roll6_mean'
]

MODELS_DIR = "models"

def load_models():
    fatigue     = joblib.load(os.path.join(MODELS_DIR, "model_fatigue.joblib"))
    overtraining = joblib.load(os.path.join(MODELS_DIR, "model_overtraining.joblib"))
    sleep       = joblib.load(os.path.join(MODELS_DIR, "model_sleep_latency.joblib"))
    return fatigue, overtraining, sleep

def run(vectorized_path: str = "vectorized_data.csv",
        output_path: str = "models/predictions.json") -> dict:

    # Load vectorized data and take the last row as current state
    df = pd.read_csv(vectorized_path, index_col="timestamp", parse_dates=True)
    current = df.iloc[-1][FEATURES]
    X = pd.DataFrame([current.values], columns=FEATURES)

    # Load models and predict
    model_fatigue, model_overtraining, model_sleep = load_models()

    fatigue_pred      = model_fatigue.predict(X)[0]
    overtraining_prob = model_overtraining.predict_proba(X)[0][1]
    sleep_pred        = model_sleep.predict(X)[0]

    output = {
        "fatigue":                  ["Low", "Medium", "High"][int(fatigue_pred)],
        "overtraining_probability": round(float(overtraining_prob), 2),
        "sleep_latency_mins":       round(float(sleep_pred), 1),
        "current_state": {
            col: round(float(current[col]), 2) for col in FEATURES
        }
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Predictions saved → {output_path}")
    print(f"  Fatigue:           {output['fatigue']}")
    print(f"  Overtraining prob: {output['overtraining_probability']}")
    print(f"  Sleep latency:     {output['sleep_latency_mins']} mins")

    return output

if __name__ == "__main__":
    vectorized_path = sys.argv[1] if len(sys.argv) > 1 else "vectorized_data.csv"
    run(vectorized_path)