import pandas as pd
import numpy as np
import json
import sys

def run(vectorized_path: str = "vectorized_data.csv",
        effects_path: str = "models/causal_effects.json",
        output_path: str = "models/causal_output.json") -> dict:

    # Load data and causal effects
    df = pd.read_csv(vectorized_path, index_col="timestamp", parse_dates=True)

    # Compute had_afternoon_caffeine daily flag
    df['had_afternoon_caffeine'] = 0
    for date in df.index.date:
        day_mask = df.index.date == date
        day_data = df[day_mask]
        afternoon_hours = day_data.between_time('15:00', '23:59')
        had_late = (afternoon_hours['caffeine_mg'] > 0).any()
        if had_late:
            df.loc[day_mask, 'had_afternoon_caffeine'] = 1

    with open(effects_path) as f:
        causal_effects = json.load(f)

    # Compute what's normal for this user
    means = df.mean()
    stds = df.std()

    # Current state is the last row
    current = df.iloc[-1]

    def z_score(col):
        return (current[col] - means[col]) / stds[col]

    # Score each cause per outcome
    output = {}
    for outcome, causes in causal_effects.items():
        scores = {}
        for cause, effect in causes.items():
            z = z_score(cause)
            scores[cause] = abs(effect) * abs(z)

        primary = max(scores, key=scores.get)
        output[outcome] = {
            "primary_cause": primary,
            "effect": round(causal_effects[outcome][primary], 4),
            "z_score": round(float(z_score(primary)), 4),
            "score": round(scores[primary], 4),
        }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Causal output saved → {output_path}")
    for outcome, result in output.items():
        print(f"  {outcome:<22} primary cause: {result['primary_cause']} (score: {result['score']})")

    return output

if __name__ == "__main__":
    run()