# Smart Apartment Electricity Consumption Forecasting and Cost Optimization

AI2002 Artificial Intelligence, Semester Project, Fall 2026 (Path A: Software-Based)

Forecasts the next 24 hours of household electricity consumption using
Random Forest and XGBoost, then recommends cost-effective times to run flexible
appliances under a time-of-use tariff. Delivered as a Streamlit application.

## Team
| Member | Role |
|---|---|
| Asifa Minahil | Data, features, ML evaluation, report compilation |
| Mina Hassan | Modeling and optimization |
| Manahil Aftab | Streamlit app and integration |

## Dataset
UCI Individual Household Electric Power Consumption
(https://archive.ics.uci.edu/dataset/235/individual%2Bhousehold%2Belectric%2Bpower%2Bconsumption).
2,075,259 minute-level readings (Dec 2006 to Nov 2010) from one household, resampled to
34,589 hourly values. 1.25% of minute readings were missing; gaps of up to 3 hours were
interpolated and longer outages were left as gaps.

The raw file (about 130 MB) is NOT in this repo. Download it and place
`household_power_consumption.txt` in the `data/` folder.
The cleaned hourly file `data/hourly.csv` is included, so the app runs without the raw file.

## Setup
```bash
git clone https://github.com/Asifa-Minahil011/smart_electricity.git
cd smart_electricity
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac/Linux
pip install -r requirements.txt
```

## How to run
```bash
python -m src.data_prep        # clean data, print statistics, build features
python notebooks/eda.py        # generate EDA figures in reports/figures/
python -m src.ml_improve       # train, tune, evaluate (validation-based selection)
python -m src.evaluate_savings # cost savings of the scheduler on 2010 test days
python -m pytest tests/test_model.py   # model and forecasting tests
streamlit run app.py           # launch the app
```

`python -m src.model` is a library module (features, targets, `predict_next_24h`).
Do not use it for training: it selects the best model on the test set.
Use `python -m src.ml_improve`, which selects on a validation year.

## Project structure
```
data/             raw data (not tracked) and hourly.csv
models/           best_model.joblib, residual_quantiles.json
notebooks/        EDA script
reports/          metrics CSVs and reports/figures/ (EDA, pipeline, model plots)
src/data_prep.py  load_data(), make_features(), train/validation/test splits
src/model.py      features, targets, evaluate(), predict_next_24h()
src/ml_improve.py training workflow: tuning, baselines, importance, intervals
src/forecast.py   loads the model, forecast with fallback warning, prediction interval
src/tariff.py     time-of-use tariff and cost
src/optimizer.py  appliance scheduler
src/evaluate_savings.py  savings of optimized vs usual schedule
tests/            model and forecasting tests
app.py            Streamlit application
```

## Pipeline
Raw minute data, cleaning, hourly resample, feature engineering, chronological split,
model training (Random Forest, XGBoost), 24-hour forecast, appliance scheduler, Streamlit app.
See `reports/figures/pipeline.png`.

## ML methodology

**Task:** multi-output regression. From features at forecast origin *t* (lags of 1, 2, 3, 24,
48 and 168 h, rolling means, calendar and hour-of-day encodings), the model predicts the load
at *t+1 ... t+24* in one step.

**Split (chronological, no shuffling):** train before 1 Jan 2009, validation = 2009,
test = Jan-Nov 2010. An origin is used for training or validation only if its last target hour
(*t+24*) falls before the next period starts, which prevents leakage.

**Models:** Random Forest and XGBoost (via `MultiOutputRegressor`). Hyperparameters were tuned on a
small grid using validation RMSE only (Random Forest: `min_samples_leaf` in {10, 20, 50},
`max_features` in {0.3, 0.5, 1.0}; XGBoost: `max_depth` in {3, 5}).
Selected configuration:
RF: `n_estimators=100`, `min_samples_leaf=10`, `max_features=0.5`;
XGBoost: `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`.

**Selection:** XGBoost, which had the lowest validation RMSE (0.635 vs 0.637 kW). The two models
perform essentially the same on the test set.

**Baselines:** same hour yesterday and same hour last week, on identical test rows.

**Test results (2010):**

| Model | MAE (kW) | RMSE (kW) | R2 |
|---|---|---|---|
| Same hour yesterday | 0.558 | 0.824 | -0.13 |
| Same hour last week | 0.579 | 0.835 | -0.16 |
| Random Forest | 0.450 | 0.610 | 0.382 |
| XGBoost | 0.451 | 0.613 | 0.376 |

Both models reduce RMSE by about 26% compared with the same-hour-yesterday baseline
(0.610 and 0.613 vs 0.824 kW).

**Uncertainty:** 80% prediction intervals from the 10th and 90th percentiles of the validation
residuals for each forecast hour. On the test set, 80.3% of actual values fell inside the interval
(79.5% to 81.7% per forecast hour).

**Feature importance:** for Random Forest, the most important inputs are the hour of day
(`hour`, `hour_sin`, `hour_cos`), the weekly rolling mean (`roll_mean_168`) and the 24-hour
rolling mean. For XGBoost, the hour encodings dominate, followed by `roll_mean_168`. Importance
shows which inputs the model relies on, not what causes consumption.
See `reports/figures/06_feature_importance.png`.

Full numbers: `reports/model_metrics.csv`, `per_horizon_metrics.csv`, `feature_importance.csv`,
`interval_coverage.csv`.

## Cost optimization results
The scheduler moves the default appliances (washing machine, dishwasher, EV charger) to cheaper
hours of the assumed time-of-use tariff (0.10 / 0.15 / 0.25 euro per kWh). Savings are computed
for the appliances only: the household forecast already contains appliance usage, so adding
appliance load on top of it would double count, and no household power-limit check is made.
Over 42 evaluated test days in 2010 (every 7th day; 5 days skipped because of missing history),
the mean daily appliance cost fell from 3.55 to 1.54 euro, an estimated saving of 2.01 euro
(56.6%). The appliance set and tariff are the same every day, so the saving is identical on each
day; only the forecast error (mean MAE 0.397 kW) varies between days. The tariff and appliances
are assumptions, so these are estimates, not a real bill. Reproduce with
`python -m src.evaluate_savings` (writes `results/savings.csv`).

## Limitations
- One household (France, 2006-2010), not an apartment in Pakistan, so absolute levels and habits differ.
- The tariff and appliance constraints are assumptions, not measured data.
- MAPE (about 64%) is unreliable because overnight load approaches zero; MAE and RMSE in kW are the main metrics.
- The app forecasts the 24 hours after the latest stored observation, since the data ends in 2010.
  Real deployment would need current smart-meter readings.
- The prediction intervals belong to the saved model: if the model is retrained, regenerate them
  with `python -m src.ml_improve`.