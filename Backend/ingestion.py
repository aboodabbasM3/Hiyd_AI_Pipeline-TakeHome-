import pandas as pd
import numpy as np
import json
import sys

SLEEP_MAP = {
    'inBed': 0,
    'asleepCore': 1,
    'asleepDeep': 2,
    'asleepREM': 3,
    'awake': 4
}

def load_from_ios(json_path: str) -> pd.DataFrame:
    with open(json_path, "r") as f:
        data = json.load(f)
    df = pd.DataFrame(data["readings"])
    df = df.rename(columns={"active_energy": "active_energy_Cal"})

    #Handling missing healhkit data
    for col in ['caffeine_mg', 'meal_calories', 'alcohol_units']:
        if col not in df.columns:
            df[col] = 0

    return df

def vectorize(df: pd.DataFrame) -> pd.DataFrame:
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp')
    df['sleep_stage'] = df['sleep_stage'].map(SLEEP_MAP)
    df_hourly = df.resample('h').agg({
        'heart_rate':        'mean',
        'steps':             'sum',
        'motion_context':    'max',
        'sleep_stage':       lambda x: x.mode()[0] if len(x.mode()) > 0 else np.nan,
        'active_energy_Cal': 'sum',
        'caffeine_mg': 'sum',
        'meal_calories': 'sum',
        'alcohol_units': 'sum',
    }).round(2)
    df_hourly['sleep_stage'] = df_hourly['sleep_stage'].fillna(3)
    df_hourly['caffeine_mg'] = df_hourly['caffeine_mg'].fillna(0)
    df_hourly['meal_calories'] = df_hourly['meal_calories'].fillna(0)
    df_hourly['alcohol_units'] = df_hourly['alcohol_units'].fillna(0)

    for col in ['heart_rate', 'steps', 'active_energy_Cal', 'caffeine_mg', 'meal_calories']:
        df_hourly[f'{col}_roll6_mean'] = df_hourly[col].rolling(6, min_periods=1).mean()

    df_hourly = df_hourly.dropna()
    
    return df_hourly

def run(json_path: str, output_path: str = "vectorized_data.csv") -> pd.DataFrame:
    df = load_from_ios(json_path)
    df_hourly = vectorize(df)
    df_hourly.to_csv(output_path)
    print(f"Vectorized → {output_path} — shape: {df_hourly.shape}")
    return df_hourly

if __name__ == "__main__":
    json_path = sys.argv[1]
    run(json_path)