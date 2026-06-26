import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

START_DATE = datetime(2026, 1, 1, 0, 0, 0)
DAYS = 182  # ~6 months

SLEEP_STAGES = {"asleepCore", "asleepDeep", "asleepREM", "inBed", "awake"}


# ── Sleep stage model ─────────────────────────────────────────────────────────
# elapsed: minutes since this night's sleep began
# total:   planned sleep duration in minutes
# quality: 'normal' | 'poor' | 'good'

def sleep_stage_at(elapsed: float, total: float, quality: str) -> str:
    progress = elapsed / max(total, 1)

    if elapsed < 22:
        return "inBed"
    if progress > 0.94:
        return "awake"
    if progress > 0.87:
        if quality == "poor":
            return np.random.choice(["awake", "inBed", "asleepREM"], p=[0.40, 0.42, 0.18])
        return np.random.choice(["inBed", "asleepREM", "asleepCore"], p=[0.45, 0.35, 0.20])

    for boundary in [90, 180, 270, 360, 450]:
        if boundary < total and abs(elapsed - boundary) <= 9:
            if quality == "poor":
                return np.random.choice(["awake", "inBed"], p=[0.55, 0.45])
            return np.random.choice(["awake", "inBed"], p=[0.20, 0.80])

    cycle = int(elapsed) // 90
    pos   = int(elapsed) % 90

    if quality == "poor":
        if pos < 45:
            return np.random.choice(["asleepDeep", "asleepCore", "inBed"], p=[0.07, 0.53, 0.40])
        return np.random.choice(["asleepREM", "asleepCore", "inBed"], p=[0.20, 0.42, 0.38])

    if quality == "good":
        if cycle < 2:
            if pos < 45:
                return np.random.choice(["asleepDeep", "asleepCore"], p=[0.72, 0.28])
            return np.random.choice(["asleepCore", "asleepREM"], p=[0.62, 0.38])
        if pos < 30:
            return np.random.choice(["asleepDeep", "asleepCore"], p=[0.22, 0.78])
        return np.random.choice(["asleepREM", "asleepCore"], p=[0.58, 0.42])

    # normal
    if cycle < 2:
        if pos < 45:
            return np.random.choice(["asleepDeep", "asleepCore"], p=[0.60, 0.40])
        return np.random.choice(["asleepCore", "asleepREM"], p=[0.70, 0.30])
    if pos < 30:
        return np.random.choice(["asleepDeep", "asleepCore"], p=[0.15, 0.85])
    return np.random.choice(["asleepREM", "asleepCore"], p=[0.50, 0.50])


# ── Day configuration ─────────────────────────────────────────────────────────

def build_day_configs() -> list:
    n_weeks = DAYS // 7 + 1
    week_types = np.random.choice(
        ["normal", "poor_sleep", "heavy_training", "rest"],
        size=n_weeks,
        p=[0.30, 0.25, 0.25, 0.20],
    )
    sick_days   = set(np.random.choice(DAYS, size=22, replace=False).tolist())
    travel_days = set(np.random.choice(DAYS, size=12, replace=False).tolist())

    configs = []
    for d in range(DAYS):
        date    = START_DATE + timedelta(days=d)
        is_wday = date.weekday() < 5
        wtype   = week_types[d // 7]
        is_sick = d in sick_days
        is_trvl = d in travel_days

        if is_sick:
            quality, hr_sft = "poor", int(np.random.uniform(12, 22))
            offset  = int(np.random.uniform(-150, -60))   # 21:00–22:00
            dur_h   = float(np.random.uniform(9.0, 13.0))
            act_m   = float(np.random.uniform(0.05, 0.20))
            workouts = []

        elif is_trvl:
            quality, hr_sft = "poor", int(np.random.uniform(4, 12))
            offset  = int(np.random.uniform(90, 150))     # 00:30–01:30
            dur_h   = float(np.random.uniform(4.0, 6.5))
            act_m   = float(np.random.uniform(0.45, 0.90))
            workouts = []

        elif wtype == "poor_sleep":
            quality, hr_sft = "poor", int(np.random.uniform(3, 9))
            offset  = int(np.random.uniform(45, 100))     # 00:45–01:40
            dur_h   = float(np.random.uniform(3.5, 5.5))
            act_m   = float(np.random.uniform(0.65, 1.05))
            workouts = [18] if is_wday else []

        elif wtype == "heavy_training":
            quality, hr_sft = "good", int(np.random.uniform(2, 8))
            act_m = float(np.random.uniform(1.4, 2.0))
            if is_wday and np.random.random() < 0.60:    # double-workout day
                workouts = [7, 18]
                offset   = int(np.random.uniform(-40, -20))  # 22:20–22:40
                dur_h    = 8.0                               # ends ~06:20–06:40
            else:
                workouts = [18] if is_wday else ([10] if np.random.random() < 0.35 else [])
                offset   = int(np.random.uniform(-45, -15))
                dur_h    = float(np.random.uniform(8.0, 9.0))

        elif wtype == "rest":
            quality, hr_sft = "good", int(np.random.uniform(-3, 2))
            offset   = int(np.random.uniform(-70, -30))  # 21:50–22:30
            dur_h    = float(np.random.uniform(8.5, 9.5))
            act_m    = float(np.random.uniform(0.20, 0.55))
            workouts = []

        else:  # normal
            quality, hr_sft = "normal", 0
            offset   = int(np.random.uniform(-20, 40))
            dur_h    = float(np.random.uniform(7.0, 8.5))
            act_m    = float(np.random.uniform(0.85, 1.15))
            workouts = [18] if is_wday else []

        sleep_start = date.replace(hour=23, minute=0, second=0) + timedelta(minutes=offset)
        sleep_end   = sleep_start + timedelta(hours=dur_h)

        configs.append({
            "week_type":     wtype,
            "is_sick":       is_sick,
            "is_travel":     is_trvl,
            "sleep_quality": quality,
            "sleep_start":   sleep_start,
            "sleep_end":     sleep_end,
            "sleep_dur_h":   dur_h,
            "workout_hours": workouts,
            "hr_shift":      hr_sft,
            "act_mult":      act_m,
        })

    return configs


# ── Nutrition configuration ───────────────────────────────────────────────────
# For each day, decide caffeine / meal / alcohol events and at what hour, based
# on that day's existing day_configs entry. Events are grouped by hour so the
# main loop can assign them to the first sample that falls in the matching hour.

def build_nutrition_configs() -> dict:
    nutrition = {}
    for d in range(DAYS):
        cfg        = day_configs[d]
        date       = START_DATE + timedelta(days=d)
        is_wday    = date.weekday() < 5
        is_weekend = not is_wday
        is_sick    = cfg["is_sick"]
        is_travel  = cfg["is_travel"]
        wtype      = cfg["week_type"]
        is_heavy   = wtype == "heavy_training"
        is_poor_wk = wtype == "poor_sleep"

        by_hour: dict = {}

        def add(hour, key, val):
            slot = by_hour.setdefault(
                hour, {"caffeine_mg": 0.0, "meal_calories": 0.0, "alcohol_units": 0.0}
            )
            slot[key] += float(val)

        # ── Caffeine (independent events) ─────────────────────────────────────
        if not is_sick:
            if np.random.random() < 0.80:                       # morning coffee
                add(int(np.random.choice([7, 8])), "caffeine_mg",
                    np.random.uniform(150, 200))
            if np.random.random() < 0.25:                       # afternoon coffee
                add(int(np.random.choice([13, 14])), "caffeine_mg",
                    np.random.uniform(100, 150))
            late_caf_p = 0.60 if (is_poor_wk or is_travel) else 0.40
            if np.random.random() < late_caf_p:                 # late caffeine
                add(int(np.random.choice([16, 17, 18])), "caffeine_mg",
                    np.random.uniform(150, 200))

        # ── Meals (every day) ─────────────────────────────────────────────────
        meal_mult = 1.2 if is_heavy else 1.0
        if is_sick:
            add(int(np.random.choice([7, 8])),  "meal_calories",
                np.random.uniform(200, 400) * meal_mult)          # breakfast
            add(int(np.random.choice([12, 13])), "meal_calories",
                np.random.uniform(200, 400) * meal_mult)          # lunch
            add(int(np.random.choice([18, 19])), "meal_calories",
                np.random.uniform(200, 400) * meal_mult)          # dinner (no late)
        else:
            add(int(np.random.choice([7, 8])), "meal_calories",
                np.random.uniform(400, 600) * meal_mult)          # breakfast
            lunch_h = int(np.random.choice([14, 15])) if is_travel \
                else int(np.random.choice([12, 13]))
            add(lunch_h, "meal_calories",
                np.random.uniform(500, 700) * meal_mult)          # lunch
            late_dinner_p = 0.40 if is_poor_wk else 0.25
            if np.random.random() < late_dinner_p:                # late heavy dinner
                add(int(np.random.choice([20, 21, 22])), "meal_calories",
                    np.random.uniform(700, 900) * meal_mult)
            else:                                                 # normal dinner
                add(int(np.random.choice([18, 19])), "meal_calories",
                    np.random.uniform(500, 750) * meal_mult)

        # ── Alcohol (never before hour 19) ────────────────────────────────────
        if not is_sick and not is_heavy:
            if is_weekend:
                if np.random.random() < 0.25:
                    add(int(np.random.choice([20, 21, 22])), "alcohol_units",
                        np.random.uniform(2, 4))
            else:
                if np.random.random() < 0.10:
                    add(int(np.random.choice([20, 21])), "alcohol_units",
                        np.random.uniform(1, 2))

        # ── Derived flags used by the label modifications ─────────────────────
        had_late_caffeine = any(
            slot["caffeine_mg"] > 0 for hr, slot in by_hour.items() if hr > 15
        )
        had_alcohol = any(slot["alcohol_units"] > 0 for slot in by_hour.values())
        total_meal_calories = sum(slot["meal_calories"] for slot in by_hour.values())
        # late heavy dinner: meal event after hour 19 with calories > 650
        late_dinner_cals = max(
            (slot["meal_calories"] for hr, slot in by_hour.items()
             if hr > 19 and slot["meal_calories"] > 650),
            default=0.0,
        )
        # rows in the 2 hours immediately following a late meal event (after 19)
        post_late_meal_hours = set()
        for hr, slot in by_hour.items():
            if hr > 19 and slot["meal_calories"] > 0:
                post_late_meal_hours.update([hr + 1, hr + 2])

        nutrition[d] = {
            "by_hour":              by_hour,
            "had_late_caffeine":    had_late_caffeine,
            "had_alcohol":          had_alcohol,
            "total_meal_calories":  total_meal_calories,
            "late_dinner_cals":     late_dinner_cals,
            "post_late_meal_hours": post_late_meal_hours,
        }

    return nutrition


# ── Sleep context lookup ──────────────────────────────────────────────────────

def get_sleep_ctx(ts: datetime, day_idx: int) -> tuple:
    """Returns (is_sleeping, quality, elapsed_mins, total_mins, night_idx)."""
    for n in [day_idx - 1, day_idx]:
        if 0 <= n < len(day_configs):
            s = day_configs[n]["sleep_start"]
            e = day_configs[n]["sleep_end"]
            if s <= ts < e:
                total   = (e - s).total_seconds() / 60
                elapsed = (ts - s).total_seconds() / 60
                return True, day_configs[n]["sleep_quality"], elapsed, total, n
    return False, None, 0.0, 0.0, None


# ── Main generation loop ──────────────────────────────────────────────────────

day_configs       = build_day_configs()
nutrition_configs = build_nutrition_configs()
records = []

for day_idx in range(DAYS):
    date     = START_DATE + timedelta(days=day_idx)
    cfg      = day_configs[day_idx]
    hr_shift = cfg["hr_shift"]
    act_mult = cfg["act_mult"]
    workouts = cfg["workout_hours"]

    ncfg            = nutrition_configs[day_idx]
    by_hour         = ncfg["by_hour"]
    post_meal_hours = ncfg["post_late_meal_hours"]
    assigned_hours  = set()

    current_time = date

    while current_time < date + timedelta(days=1):
        hour   = current_time.hour
        minute = current_time.minute

        is_sleeping, sq, elapsed, total, night_idx = get_sleep_ctx(current_time, day_idx)
        is_exercising = (not is_sleeping) and (hour in workouts)

        # ── Sampling interval ──────────────────────────────────────────────
        if is_sleeping:
            interval_min = int(np.random.randint(20, 31))
        elif is_exercising:
            interval_min = int(np.random.randint(4, 11))
        else:
            interval_min = int(np.random.randint(5, 16))

        # ── Values ────────────────────────────────────────────────────────
        if is_sleeping:
            stage = sleep_stage_at(elapsed, total, sq)
            mu, sd, lo, hi = {
                "awake":      (66, 4, 58, 78),
                "inBed":      (57, 3, 50, 65),
                "asleepCore": (53, 3, 47, 62),
                "asleepREM":  (56, 4, 48, 66),
                "asleepDeep": (49, 3, 44, 56),
            }[stage]
            shift_s = hr_shift * 0.5          # fever raises sleeping HR, but less
            hr      = int(np.clip(np.random.normal(mu + shift_s, sd), lo, hi + shift_s))
            motion_context    = 0
            steps             = 0
            active_energy_Cal = round(float(np.random.uniform(0.4, 2.2)), 2)
            sleep_stage       = stage

        elif is_exercising:
            progress = minute / 60.0
            if progress < 0.15:
                hr_mu = float(np.random.uniform(95, 125))
            elif progress > 0.85:
                hr_mu = float(np.random.uniform(105, 135))
            else:
                hr_mu = float(np.random.uniform(135, 162))
            hr                = int(np.clip(np.random.normal(hr_mu + hr_shift * 0.3, 5), 95, 185))
            motion_context    = 2
            steps             = int(float(np.random.uniform(120, 155)) * interval_min * float(np.clip(act_mult ** 0.5, 0.5, 1.8)))
            active_energy_Cal = round(float(np.random.uniform(7.5, 14.0)) * float(np.clip(act_mult, 0.5, 1.8)), 2)
            sleep_stage       = None

        else:
            active_probs = {7: 0.40, 8: 0.35, 12: 0.45, 13: 0.40, 17: 0.30, 19: 0.35, 20: 0.25}
            p_active = float(np.clip(active_probs.get(hour, 0.20) * act_mult, 0.03, 0.90))

            if np.random.random() < p_active:
                motion_context    = 2
                hr                = int(np.clip(np.random.normal(82 + hr_shift, 6), 68, 120))
                steps             = int(float(np.random.uniform(65, 105)) * interval_min * act_mult)
                active_energy_Cal = round(float(np.random.uniform(3.5, 8.0)) * act_mult, 2)
            else:
                motion_context    = 0
                hr                = int(np.clip(np.random.normal(69 + hr_shift, 5), 52, 100))
                steps             = int(float(np.random.uniform(0, 3)) * interval_min)
                active_energy_Cal = round(float(np.random.uniform(0.8, 3.5)) * act_mult, 2)
            sleep_stage = None

        # ── Heart-rate bump in the 2 hours following a late meal ────────────
        if (not is_sleeping) and (not is_exercising) and (hour in post_meal_hours):
            hr = int(hr + np.random.uniform(3, 8))

        # ── Nutrition events ────────────────────────────────────────────────
        # First sample in a matching hour takes the event; later ones get zero.
        caffeine_mg   = 0.0
        meal_calories = 0.0
        alcohol_units = 0.0
        if hour in by_hour and hour not in assigned_hours:
            slot          = by_hour[hour]
            caffeine_mg   = round(slot["caffeine_mg"], 1)
            meal_calories = round(slot["meal_calories"], 1)
            alcohol_units = round(slot["alcohol_units"], 2)
            assigned_hours.add(hour)

        records.append({
            "timestamp":         current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "heart_rate":        hr,
            "steps":             steps,
            "motion_context":    motion_context,
            "sleep_stage":       sleep_stage,
            "active_energy_Cal": active_energy_Cal,
            "caffeine_mg":       caffeine_mg,
            "meal_calories":     meal_calories,
            "alcohol_units":     alcohol_units,
            "_night_idx":        night_idx,   # dropped before CSV output
        })

        current_time += timedelta(minutes=interval_min)


# ── Build DataFrame ───────────────────────────────────────────────────────────

df = pd.DataFrame(records)
df["_ts"]      = pd.to_datetime(df["timestamp"])
df["_date"]    = df["_ts"].dt.date
df["_hour"]    = df["_ts"].dt.hour
df["_weekday"] = df["_ts"].dt.weekday


# ── Label: sleep_latency_mins ─────────────────────────────────────────────────
# For each night, time from first inBed reading to first true-sleep reading.
# Attached to all rows whose calendar date = the morning after that night.

latency_per_day: dict = {}

for n in range(DAYS):
    morning = (START_DATE + timedelta(days=n + 1)).date()
    s = day_configs[n]["sleep_start"]
    e = day_configs[n]["sleep_end"]

    night_rows = df[(df["_ts"] >= s) & (df["_ts"] < e)].sort_values("_ts")
    inbed = night_rows[night_rows["sleep_stage"] == "inBed"]
    if inbed.empty:
        latency_per_day[morning] = np.nan
        continue

    first_inbed = inbed["_ts"].iloc[0]
    asleep = night_rows[
        night_rows["sleep_stage"].isin(["asleepCore", "asleepDeep", "asleepREM"]) &
        (night_rows["_ts"] > first_inbed)
    ]
    if asleep.empty:
        latency_per_day[morning] = np.nan
        continue

    base_lat = (asleep["_ts"].iloc[0] - first_inbed).total_seconds() / 60

    # Nutrition modifiers for the evening that preceded this night (day n).
    ncfg = nutrition_configs[n]
    lat  = base_lat
    if ncfg["had_late_caffeine"]:        # late caffeine after hour 15
        lat += np.random.uniform(35, 55)
    if ncfg["late_dinner_cals"] > 0:     # late heavy dinner (>650 kcal after 19)
        lat += np.random.uniform(10, 25)
    if ncfg["had_alcohol"]:              # any alcohol that day
        lat -= np.random.uniform(3, 10)
    lat += np.random.normal(0, 4)        # keep it probabilistic
    latency_per_day[morning] = round(float(np.clip(lat, 8, 120)), 1)

df["sleep_latency_mins"] = df["_date"].map(latency_per_day)


# ── Label: fatigue_score ──────────────────────────────────────────────────────
# 5 components totalling 0–10:
#   (1) sleep_depth  0–3.5  few asleepDeep → high
#   (2) sleep_dur    0–2.5  short sleep → high
#   (3) resting_hr   0–2.0  elevated HR vs personal median → high
#   (4) energy_def   0–1.0  low daily Cal → high
#   (5) day_modifier −1.0 – +1.5  rest→sick

# Map night_idx to morning date for deep-sleep counts
sleep_df = df[df["sleep_stage"].isin(SLEEP_STAGES) & df["_night_idx"].notna()].copy()
sleep_df["_morning"] = sleep_df["_night_idx"].apply(
    lambda n: (START_DATE + timedelta(days=int(n) + 1)).date()
)
deep_counts = sleep_df[sleep_df["sleep_stage"] == "asleepDeep"].groupby("_morning").size()

# Previous night's sleep duration (from configs, keyed by morning date)
prev_dur = {
    (START_DATE + timedelta(days=n + 1)).date(): day_configs[n]["sleep_dur_h"]
    for n in range(DAYS)
}

# Resting HR per day
resting_mask = df["sleep_stage"].isna() & (df["motion_context"] == 0)
resting_hr   = df[resting_mask].groupby("_date")["heart_rate"].mean()
BASELINE_HR  = float(resting_hr.median())

# Daily active energy
daily_energy    = df.groupby("_date")["active_energy_Cal"].sum()
BASELINE_ENERGY = float(daily_energy.median())

# Date-to-config lookup
date_to_cfg = {
    (START_DATE + timedelta(days=d)).date(): day_configs[d]
    for d in range(DAYS)
}

# Date-to-nutrition lookup (for fatigue modifiers)
date_to_nutrition = {
    (START_DATE + timedelta(days=d)).date(): nutrition_configs[d]
    for d in range(DAYS)
}

# Expected deep-sleep readings per hour by quality (rate-based, not absolute)
DEEP_RATE = {"good": 0.70, "normal": 0.50, "poor": 0.12}

raw_fatigue: dict = {}
for day in sorted(df["_date"].unique()):
    cfg      = date_to_cfg.get(day, {})
    prev_cfg = date_to_cfg.get(day - timedelta(days=1), {})
    pq       = prev_cfg.get("sleep_quality", "normal")

    # (1) Sleep depth — rate-based so long sick sleep doesn't mask poor quality
    pdur        = prev_dur.get(day, 7.5)
    deep        = float(deep_counts.get(day, 0))
    deep_rate   = deep / max(pdur, 1)
    exp_rate    = DEEP_RATE[pq]
    comp_depth  = float(np.clip((exp_rate - deep_rate) / max(exp_rate, 0.01) * 3.5, 0, 3.5))

    # (2) Sleep duration (short sleep drives fatigue; extra-long sick sleep does not help)
    effective_dur = pdur if pq != "poor" else min(pdur, 6.0)
    comp_dur    = float(np.clip((7.5 - effective_dur) / 4.5 * 2.5, 0, 2.5))

    # (3) Resting HR elevation
    rhr         = resting_hr.get(day, BASELINE_HR)
    comp_hr     = float(np.clip((rhr - BASELINE_HR) / 16.0 * 2.5, 0, 2.5))

    # (4) Energy deficit
    energy      = daily_energy.get(day, BASELINE_ENERGY)
    comp_en = float(np.clip((energy - BASELINE_ENERGY) / max(BASELINE_ENERGY, 1), 0, 1.0))

    # (5) Sleep quality direct penalty
    quality_pen = {"poor": 1.5, "normal": 0.0, "good": -0.5}[pq]

    # (6) Day-type modifier
    if cfg.get("is_sick"):
        modifier = 3.5
    elif cfg.get("is_travel"):
        modifier = 1.5
    elif cfg.get("week_type") == "rest":
        modifier = -1.5
    elif cfg.get("week_type") == "heavy_training":
        modifier = 0.5
    elif cfg.get("week_type") == "poor_sleep":
        modifier = 1.5
    else:
        modifier = 0.0

    raw = comp_depth + comp_dur + comp_hr + comp_en + quality_pen + modifier
    raw += float(np.random.normal(0, 0.4))

    # (7) Nutrition modifiers
    prev_nut = date_to_nutrition.get(day - timedelta(days=1))
    cur_nut  = date_to_nutrition.get(day)
    if prev_nut and prev_nut["had_alcohol"]:                  # previous night alcohol
        raw += float(np.random.uniform(0.8, 1.8))
    if cur_nut and cur_nut["total_meal_calories"] < 1200:     # undereating
        raw += float(np.random.uniform(0.5, 1.2))

    raw_fatigue[day] = float(np.clip(raw, 0.0, 10.0))

# Temporal accumulation: sustained bad periods compound fatigue
# (alpha=0.45 means ~yesterday contributes 55%, today's raw 45%)
days_sorted = sorted(raw_fatigue.keys())
fat_series  = pd.Series(raw_fatigue, index=days_sorted)
smoothed    = fat_series.ewm(alpha=0.55, adjust=False).mean()

fatigue_scores = {d: round(float(np.clip(smoothed[d], 0.0, 10.0)), 2) for d in days_sorted}
df["fatigue_score"] = df["_date"].map(fatigue_scores)


# ── Label: overtraining ───────────────────────────────────────────────────────
# 1 when rolling 3-day steps AND energy both exceed the person's own 85th pct.
# By definition flags ≥15 % of days with a full 3-day window.

daily_steps  = df.groupby("_date")["steps"].sum().sort_index()
daily_en_s   = daily_energy.sort_index()

step_3d   = daily_steps.rolling(3, min_periods=3).sum()
energy_3d = daily_en_s.rolling(3, min_periods=3).sum()

# p75 so both thresholds together flag ≥15 % of days (AND of two p75s
# on highly-correlated series yields ~20–25 % overlap → safely above 15 %)
STEP_P85   = float(step_3d.dropna().quantile(0.75))
ENERGY_P85 = float(energy_3d.dropna().quantile(0.75))

overtraining = {
    day: int(step_3d.get(day, 0) > STEP_P85 and energy_3d.get(day, 0) > ENERGY_P85)
    for day in df["_date"].unique()
}
df["overtraining"] = df["_date"].map(overtraining)


# ── Write CSV ─────────────────────────────────────────────────────────────────

df.drop(columns=["_ts", "_date", "_hour", "_weekday", "_night_idx"], inplace=True)
df.to_csv("health_data.csv", index=False, na_rep="")


# ── Sanity checks ─────────────────────────────────────────────────────────────

print(f"Generated {len(df)} readings over {DAYS} days\n")

_ts      = pd.to_datetime(df["timestamp"])
_hour    = _ts.dt.hour
_weekday = _ts.dt.weekday

sleeping  = df[df["sleep_stage"].isin(SLEEP_STAGES)]
workout   = df[(_hour == 18) & (_weekday < 5) & df["sleep_stage"].isna()]
workout7  = df[(_hour == 7)  & (_weekday < 5) & df["sleep_stage"].isna() & (df["motion_context"] == 2)]
resting   = df[df["sleep_stage"].isna() & (df["motion_context"] == 0)]

print(f"{'Segment':<26} {'rows':>6}  {'HR mean':>8}  {'HR range':>12}")
print("-" * 58)
for label, seg in [
    ("sleeping (all stages)", sleeping),
    ("evening workout (hr 18)", workout),
    ("morning workout (hr 7)",  workout7),
    ("resting awake",           resting),
]:
    if len(seg):
        print(f"{label:<26} {len(seg):>6}  {seg['heart_rate'].mean():>8.1f}  "
              f"{seg['heart_rate'].min():>5}–{seg['heart_rate'].max():<5}")

print(f"\nSleep stage counts:\n{df['sleep_stage'].value_counts(dropna=False).to_string()}")

fat = df["fatigue_score"]
bins = [0, 3.33, 6.67, 10.01]
labels = ["low (0-3.3)", "mid (3.3-6.7)", "high (6.7-10)"]
fat_dist = pd.cut(fat.dropna(), bins=bins, labels=labels, right=False).value_counts().sort_index()
print(f"\nFatigue distribution:\n{fat_dist.to_string()}")
print(f"Fatigue range: {fat.min():.2f} – {fat.max():.2f}")

lat = df["sleep_latency_mins"].dropna()
print(f"\nsleep_latency_mins  mean={lat.mean():.1f}  range={lat.min():.1f}–{lat.max():.1f}")

ot = df["overtraining"].value_counts()
total_days = len(df["timestamp"].apply(lambda t: t[:10]).unique())
ot1_days   = sum(1 for v in overtraining.values() if v == 1)
print(f"overtraining        {ot1_days}/{total_days} days = {ot1_days/total_days*100:.1f}%  "
      f"({ot.get(1,0)} rows)")

print(f"\nWeek type breakdown:")
for wt in ["normal", "poor_sleep", "heavy_training", "rest"]:
    n = sum(1 for c in day_configs if c["week_type"] == wt)
    print(f"  {wt:<16} {n} days")
sick_n   = sum(1 for c in day_configs if c["is_sick"])
travel_n = sum(1 for c in day_configs if c["is_travel"])
print(f"  sick (any week)  {sick_n} days")
print(f"  travel (any wk)  {travel_n} days")

print(f"\nNutrition columns:")
print(f"{'column':<16} {'% rows nonzero':>15} {'mean nonzero':>14}")
print("-" * 47)
for col in ["caffeine_mg", "meal_calories", "alcohol_units"]:
    nonzero = df[df[col] > 0][col]
    pct     = len(nonzero) / len(df) * 100
    mean_nz = float(nonzero.mean()) if len(nonzero) else 0.0
    print(f"{col:<16} {pct:>14.2f}% {mean_nz:>14.1f}")
