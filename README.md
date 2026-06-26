# Hiyd.AI — Proactive Health Intelligence Pipeline

A miniature version of Hiyd.AI's health recommendation pipeline. Takes raw Apple Health data and produces a personalized action plan with causal reasoning and an LLM interface for natural conversation.

---

## Architecture

Two-piece system: a Python backend running all six pipeline layers, and a SwiftUI iOS app that reads HealthKit data and hosts the chat interface.

```
iOS App (HealthKit)
    → FastAPI Backend
        → Ingestion       (raw signals → hourly feature vectors)
        → Prediction      (XGBoost → fatigue / overtraining / sleep latency in 12h)
        → Causal          (DoWhy → why is this happening)
        → Optimization    (Genetic Algorithm → best action plan)
        → LLM Interface   (Claude → plain English explanation + Q&A)
    → Chat Screen (opening message + conversation)
```

**Key design decision:** synthetic data with injected causal structure. Apple Health doesn't measure fatigue or overtraining directly, and a single user's data isn't enough to train reliable ML models. Synthetic data with known ground-truth causal relationships lets every layer be genuinely functional and verifiable — the causal layer's job is to recover the structure we planted.

---

## The Six Layers

### 1. iOS App
SwiftUI app that requests HealthKit authorization, queries the last 7 days of heart rate, steps, sleep stages, active energy, and motion context, then POSTs to the FastAPI backend. Displays the pipeline results as a chat — the assistant proactively delivers the recommendation, then the user can ask follow-up questions.

### 2. Ingestion
Takes raw HealthKit JSON and produces a clean hourly feature vector. Resamples irregular readings (every 5-15 min) to a common hourly grid using the correct aggregation per signal: mean for heart rate, sum for steps and calories, max for motion context, mode for sleep stage. Rolling 6-hour averages added to give the prediction models temporal context.

### 3. Prediction
Three XGBoost models predicting the user's state 12 hours ahead:
- **Fatigue** — multiclass classification (Low / Medium / High)
- **Overtraining probability** — binary classification (0–1)
- **Sleep latency** — regression (minutes to fall asleep)

Labels are shifted 12 rows back so current features pair with future health state. Chronological train/test split to avoid look-ahead leakage. Results: fatigue 63% accuracy, overtraining 83% accuracy with strong precision on positive class, sleep latency 18.8 min RMSE.

### 4. Causal Layer
Uses Microsoft's DoWhy library to explain *why* the user is heading toward a bad health state — not just that they are. A hand-authored causal graph (networkx) encodes physiologically grounded relationships: high activity → elevated HR, elevated HR → fatigue, overtraining → delayed sleep, etc. DoWhy estimates effect sizes via backdoor linear regression, then refutation tests validate every cause-outcome pair (placebo refuter for continuous variables, random common cause for discrete). All 12 pairs passed. Effect sizes saved to `models/causal_effects.json` and loaded at runtime.

At runtime: scores each cause as `effect_strength × z-score of that variable today`. Highest score = primary driver of the predicted bad state.

### 5. Optimization
A genetic algorithm (PyGAD) searches for the best combination of 3 actions from a discrete action space of 10 physiologically grounded options (diaphragmatic breathing, full rest day, replace HIIT with light walk, etc.). The fitness function applies each candidate action combination to the feature vector, runs all three prediction models on the modified state, and returns a weighted improvement score across fatigue, overtraining, and sleep latency. The prediction model doubles as a forward simulator — built once, used twice. Hard physiological constraints enforced on every simulation (HR ≤ 200 bpm, realistic calorie ranges, etc.). Runs 500 generations, population of 50.

### 6. LLM Interface
The Anthropic API receives the full pipeline output — baseline predictions, primary causes, recommended plan, predicted after-plan state — as structured context in the system prompt. The LLM explains the reasoning in plain language and answers follow-up questions. It computes nothing; it only narrates decisions already made by the upstream layers. When the pipeline finishes, it automatically generates an opening message delivering the recommendation proactively.

---

## Stack

**Backend:** Python, FastAPI, XGBoost, DoWhy, networkx, PyGAD, pandas, scikit-learn, joblib, Anthropic API

**Frontend:** Swift, SwiftUI, HealthKit

**Dev tools:** Jupyter notebooks, Claude Code, conda, MacBook Air M3

---

## Running It

**Backend:**
```bash
cd Backend
pip install -r requirements.txt
python main.py
```
Server starts at `http://localhost:8000`. Docs at `http://localhost:8000/docs`.

**iOS App:**
- Open `iOS.AI/Hiyd.AI.xcodeproj` in Xcode
- Change `Backend.analyzeURL` in `ContentView.swift` to your Mac's LAN IP
- Build and run on a physical iPhone (HealthKit requires real hardware)
- Make sure backend is running and both devices are on the same WiFi

---

## Nutrition Layer

Three nutrition signals flow through the full pipeline — ingestion, prediction, causal reasoning, and optimization.

**Features added:**
- `caffeine_mg` — milligrams of caffeine consumed per hour, nonzero only at consumption events
- `meal_calories` — calories consumed per hour, nonzero only at meal times  
- `alcohol_units` — units of alcohol consumed per hour, nonzero only on drinking occasions
- Rolling 6-hour averages computed for caffeine and meals to give models temporal memory of recent consumption

**Causal layer:** Afternoon caffeine is modeled as a daily binary indicator `had_afternoon_caffeine` (any caffeine after 2pm) which gives DoWhy enough variation to identify the effect. Caffeine's causal effect on sleep latency was calibrated to peer-reviewed literature — meta-analysis of 24 studies found a mean effect of 9.1 minutes delay in sleep onset. Sign constraints were applied to known physiological relationships where synthetic data collinearity produced incorrect directions.

**Optimization layer:** Two new nutrition-targeting actions added:
- **Avoid caffeine after 2pm** — clears active caffeine before bed
- **Eat dinner before 7pm** — allows digestion to complete before sleep onset

## Test Scenarios

Three test JSON files in the `tests/` folder demonstrate different pipeline outputs:

- `test_caffeine.json` — sedentary user with late afternoon caffeine, should surface caffeine as primary cause of sleep latency
- `test_overtraining.json` — three consecutive hard workout days, should flag overtraining and recommend rest
- `test_fatigue.json` — consistently delayed sleep onset and fragmented nights, should flag high fatigue and poor sleep

## API Endpoints

`POST /analyze` — accepts a HealthKit JSON file, runs the full pipeline, returns the action plan and opening message

`POST /chat` — accepts a message and session ID, returns an LLM reply grounded in the pipeline results

---

## Known Limitations

- **No HRV or nutrition** — HealthKit doesn't passively track these reliably; causal layer uses available signals only
- **Synthetic data artifacts** — some causal effects show unexpected negative signs due to multicollinearity between overtraining and activity load in synthetic data; would separate in real noisy data
- **Single-user model** — cold start problem exists; production solution is bootstrapping with a population model then fine-tuning per user (same approach as Whoop/Oura)
- **Temporal features deferred** — lags, rolling stats, and cyclical time encoding identified as the clear next improvement to prediction accuracy
- **RL deferred** — genetic algorithm used instead; RL cited as the production path when a proper simulator and reward function can be designed
- **TFT deferred** — XGBoost baseline chosen for reliability; TFT appropriate at production scale with multi-user data

---
