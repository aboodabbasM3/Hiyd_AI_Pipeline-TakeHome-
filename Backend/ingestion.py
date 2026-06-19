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
    }).round(2)
    df_hourly['sleep_stage'] = df_hourly['sleep_stage'].fillna(3)

    for col in ['heart_rate', 'steps', 'active_energy_Cal']:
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