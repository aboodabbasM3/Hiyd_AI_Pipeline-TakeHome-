import pandas as pd
import numpy as np
import joblib
import json
import pygad
import sys

FEATURES = [
    'heart_rate', 'steps', 'motion_context', 'sleep_stage', 'active_energy_Cal',
    'caffeine_mg', 'meal_calories', 'alcohol_units',
    'heart_rate_roll6_mean', 'steps_roll6_mean', 'active_energy_Cal_roll6_mean',
    'caffeine_mg_roll6_mean', 'meal_calories_roll6_mean'
]

LIMITS = {
    "heart_rate":                    (30, 200),
    "steps":                         (0, 60000),
    "motion_context":                (0, 2),
    "sleep_stage":                   (0, 5),
    "active_energy_Cal":             (0, 500),
    "heart_rate_roll6_mean":         (30, 200),
    "steps_roll6_mean":              (0, 60000),
    "active_energy_Cal_roll6_mean":  (0, 500),
    "caffeine_mg":              (0, 400),
    "meal_calories":            (0, 1200),
    "alcohol_units":            (0, 10),
    "caffeine_mg_roll6_mean":   (0, 400),
    "meal_calories_roll6_mean": (0, 1200),
}

def load_actions(normal_steps=25220, normal_energy=363, normal_hr=71.8):
    return [
        {
            "name": "avoid caffeine after 2pm",
            "targets": "sleep_latency_mins",
            "description": "Caffeine has a 5-6 hour half life — cutting it off early clears your system before bed",
            "expected": {
                "caffeine_mg": 0,
                "caffeine_mg_roll6_mean": 0
            }
        },
        {
            "name": "eat dinner before 7pm",
            "targets": "sleep_latency_mins",
            "description": "Finishing digestion 3 hours before bed lowers HR and speeds sleep onset",
            "expected": {
                "meal_calories": 0,
                "meal_calories_roll6_mean": 0,
                "heart_rate": 67,
                "heart_rate_roll6_mean": 67
            }
        },
        {
            "name": "diaphragmatic breathing",
            "targets": "heart_rate",
            "description": "10 mins slow breathing activates parasympathetic nervous system",
            "expected": {"heart_rate": 62, "heart_rate_roll6_mean": 62}
        },
        {
            "name": "sit and rest 20 mins",
            "targets": "heart_rate",
            "description": "Removes postural and movement HR elevation",
            "expected": {"heart_rate": 64, "motion_context": 0, "heart_rate_roll6_mean": 64}
        },
        {
            "name": "full rest day",
            "targets": "overtraining",
            "description": "No training stops accumulating load and allows recovery",
            "expected": {"steps": 3000, "active_energy_Cal": 80, "motion_context": 0,
                        "steps_roll6_mean": 3000, "active_energy_Cal_roll6_mean": 80,
                        "heart_rate_roll6_mean": 62}
        },
        {
            "name": "replace workout with stretching",
            "targets": "overtraining",
            "description": "Maintains movement without adding training load",
            "expected": {"steps": 8000, "active_energy_Cal": 150, "heart_rate": 67,
                        "motion_context": 1, "steps_roll6_mean": 8000,
                        "active_energy_Cal_roll6_mean": 150, "heart_rate_roll6_mean": 67}
        },
        {
            "name": "sleep an extra hour",
            "targets": "fatigue_score",
            "description": "More sleep directly reduces fatigue through deeper recovery",
            "expected": {"sleep_stage": 2, "heart_rate_roll6_mean": 60}
        },
        {
            "name": "20 minute nap",
            "targets": "fatigue_score",
            "description": "Midday nap restores alertness without disrupting night sleep",
            "expected": {"sleep_stage": 2, "heart_rate": 65, "heart_rate_roll6_mean": 65}
        },
        {
            "name": "increase protein intake",
            "targets": "fatigue_score",
            "description": "Amino acids support muscle repair and reduce fatigue signals",
            "expected": {"active_energy_Cal": normal_energy + 40,
                        "active_energy_Cal_roll6_mean": normal_energy + 40}
        },
        {
            "name": "reduce steps by half",
            "targets": "overtraining",
            "description": "Cuts activity volume without stopping movement entirely",
            "expected": {"steps": normal_steps * 0.5, "active_energy_Cal": normal_energy * 0.5,
                        "steps_roll6_mean": normal_steps * 0.5,
                        "active_energy_Cal_roll6_mean": normal_energy * 0.5}
        },
        {
            "name": "replace HIIT with light walk",
            "targets": "heart_rate",
            "description": "Same movement lower intensity keeps HR in recovery zone",
            "expected": {"heart_rate": 68, "steps": 10000, "active_energy_Cal": 180,
                        "motion_context": 1, "heart_rate_roll6_mean": 68,
                        "steps_roll6_mean": 10000, "active_energy_Cal_roll6_mean": 180}
        },
        {
            "name": "light meal only",
            "targets": "sleep_latency_mins",
            "description": "Heavy digestion raises HR and delays sleep onset",
            "expected": {"active_energy_Cal": normal_energy * 0.6, "heart_rate": 67,
                        "active_energy_Cal_roll6_mean": normal_energy * 0.6,
                        "heart_rate_roll6_mean": 67}
        },
    ]

def apply_action(state, action, features):
    new_state = state.copy()
    for feature, value in action["expected"].items():
        if feature in new_state.index:
            new_state[feature] = value
    for feature, (lo, hi) in LIMITS.items():
        if feature in new_state.index:
            new_state[feature] = np.clip(new_state[feature], lo, hi)
    return new_state

def score_state(state, model_fatigue, model_overtraining, model_sleep, features):
    X = pd.DataFrame([state[features].values], columns=features)
    fatigue_pred = model_fatigue.predict(X)[0]
    overtraining_pred = model_overtraining.predict_proba(X)[0][1]
    sleep_pred = model_sleep.predict(X)[0]
    return (-fatigue_pred * 0.4) + (-overtraining_pred * 0.35) + (-sleep_pred * 0.25)

def run(vectorized_path: str = "vectorized_data.csv",
        causal_path: str = "models/causal_output.json",
        output_path: str = "models/optimization_output.json") -> dict:

    # Load data and models
    df = pd.read_csv(vectorized_path, index_col="timestamp", parse_dates=True)

    # Compute had_afternoon_caffeine daily flag
    df['had_afternoon_caffeine'] = 0
    for date in pd.Series(df.index.date).unique():
        day_mask = df.index.date == date
        day_data = df[day_mask]
        afternoon_hours = day_data.between_time('15:00', '23:59')
        had_late = (afternoon_hours['caffeine_mg'] > 0).any()
        if had_late:
            df.loc[day_mask, 'had_afternoon_caffeine'] = 1

    current_state = df.iloc[-1].copy()

    model_fatigue    = joblib.load("models/model_fatigue.joblib")
    model_overtraining = joblib.load("models/model_overtraining.joblib")
    model_sleep      = joblib.load("models/model_sleep_latency.joblib")

    with open(causal_path) as f:
        causal_output = json.load(f)

    primary_causes = {outcome: result["primary_cause"]
                      for outcome, result in causal_output.items()}

    # Compute user baselines for action definitions
    daily = df.groupby(df.index.date).agg({
        'steps': 'sum', 'active_energy_Cal': 'sum', 'heart_rate': 'mean'
    })
    normal_steps  = float(daily['steps'].median())
    normal_energy = float(daily['active_energy_Cal'].mean())
    normal_hr     = float(daily['heart_rate'].mean())

    actions = load_actions(normal_steps, normal_energy, normal_hr)

    # Baseline predictions
    X_now = pd.DataFrame([current_state[FEATURES].values], columns=FEATURES)
    baseline_fatigue      = model_fatigue.predict(X_now)[0]
    baseline_overtraining = model_overtraining.predict_proba(X_now)[0][1]
    baseline_sleep        = model_sleep.predict(X_now)[0]
    baseline_score        = score_state(current_state, model_fatigue,
                                        model_overtraining, model_sleep, FEATURES)

    # GA fitness function
    def fitness_func(ga_instance, solution, solution_idx):
        simulated_state = current_state.copy()
        seen = set()
        for gene in solution:
            idx = int(round(gene)) % len(actions)
            if idx in seen:
                return -999999
            seen.add(idx)
            simulated_state = apply_action(simulated_state, actions[idx], FEATURES)
        return score_state(simulated_state, model_fatigue,
                           model_overtraining, model_sleep, FEATURES) - baseline_score

    # Run GA
    ga = pygad.GA(
        num_generations=500,
        sol_per_pop=50,
        num_parents_mating=20,
        fitness_func=fitness_func,
        num_genes=3,
        gene_type=int,
        init_range_low=0,
        init_range_high=len(actions),
        mutation_percent_genes=20,
        keep_elitism=2,
    )
    ga.run()

    solution, solution_fitness, _ = ga.best_solution()

    # Apply best solution
    best_state = current_state.copy()
    plan = []
    for gene in solution:
        idx = int(round(gene)) % len(actions)
        best_state = apply_action(best_state, actions[idx], FEATURES)
        plan.append({
            "action":      actions[idx]["name"],
            "targets":     actions[idx]["targets"],
            "description": actions[idx]["description"],
        })

    X_best = pd.DataFrame([best_state[FEATURES].values], columns=FEATURES)
    best_fatigue      = model_fatigue.predict(X_best)[0]
    best_overtraining = model_overtraining.predict_proba(X_best)[0][1]
    best_sleep        = model_sleep.predict(X_best)[0]

    output = {
        "primary_causes": primary_causes,
        "baseline": {
            "fatigue":                  ["Low", "Medium", "High"][int(baseline_fatigue)],
            "overtraining_probability": round(float(baseline_overtraining), 2),
            "sleep_latency_mins":       round(float(baseline_sleep), 1),
        },
        "after_plan": {
            "fatigue":                  ["Low", "Medium", "High"][int(best_fatigue)],
            "overtraining_probability": round(float(best_overtraining), 2),
            "sleep_latency_mins":       round(float(best_sleep), 1),
        },
        "improvement_score": round(float(solution_fitness), 4),
        "plan": plan,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Optimization output saved → {output_path}")
    print(f"Improvement score: {solution_fitness:.4f}")
    print(f"Plan:")
    for p in plan:
        print(f"  → {p['action']}")

    return output

if __name__ == "__main__":
    run()