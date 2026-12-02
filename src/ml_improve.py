"""ml_improve.py - validation-based tuning/selection, baselines, feature importance
and prediction intervals. 
Split: train < 2009-01-01 | validation = 2009 | test = 2010 (touched only for the final report).
Model selection and tuning use VALIDATION RMSE only.
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from src.data_prep import SPLIT_DATE, VAL_DATE, load_data
from src.model import (HORIZON, MODELS_DIR, RANDOM_STATE, REPORTS_DIR,
                       build_dataset, evaluate, predict_next_24h)

FIG_DIR = os.path.join(REPORTS_DIR, "figures")
INTERVAL_ALPHA = 0.2          # 80% prediction interval (10th to 90th percentile)
MAX_MODEL_MB = 90             # GitHub rejects files over 100 MB

RF_GRID = [dict(n_estimators=100, min_samples_leaf=l, max_features=f)
           for l in (10, 20, 50) for f in (0.3, 0.5, 1.0)]
XGB_GRID = [dict(n_estimators=200, max_depth=d, learning_rate=0.05) for d in (3, 5)]


def make_rf(**p):
    return RandomForestRegressor(n_jobs=-1, random_state=RANDOM_STATE, **p)


def make_xgb(**p):
    return MultiOutputRegressor(XGBRegressor(
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=RANDOM_STATE, **p))


def split3(X, y):
    """Train / validation / test origins. The last target (t+24) of a train or
    validation origin must fall BEFORE the next period starts (no leakage)."""
    h = pd.Timedelta(hours=HORIZON)
    v0, t0 = pd.Timestamp(VAL_DATE), pd.Timestamp(SPLIT_DATE)
    tr = X.index + h < v0
    va = (X.index >= v0) & (X.index + h < t0)
    te = X.index >= t0
    return X[tr], y[tr], X[va], y[va], X[te], y[te]


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(np.asarray(y_true).ravel(), np.asarray(y_pred).ravel())))


def mape(y_true, y_pred, floor=0.1):
    """MAPE in %, ignoring hours below 0.1 kW (avoids division by ~0)."""
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    m = y_true >= floor
    return float(np.mean(np.abs(y_true[m] - y_pred[m]) / y_true[m]) * 100)


def baseline(kw, origins, lag_hours):
    """Naive forecast: value of the same hour `lag_hours` earlier (24 = yesterday, 168 = last week).
    For origin t and horizon h this is kw at t+h-lag, which is always known at time t."""
    cols = [kw.reindex(origins + pd.Timedelta(hours=h - lag_hours)).to_numpy()
            for h in range(1, HORIZON + 1)]
    return np.column_stack(cols)


def tune(make, grid, name, Xtr, ytr, Xva, yva):
    """Pick the grid entry with the lowest VALIDATION RMSE. Returns (val_rmse, params, model)."""
    best = (np.inf, None, None)
    for p in grid:
        model = make(**p).fit(Xtr, ytr.to_numpy())
        score = rmse(yva, model.predict(Xva))
        print(f"  {name} {p} -> validation RMSE {score:.4f}")
        if score < best[0]:
            best = (score, p, model)
    return best


def feature_importance(model, names):
    if hasattr(model, "feature_importances_"):                  # Random Forest
        imp = model.feature_importances_
    else:                                                       # XGBoost: average over 24 outputs
        imp = np.mean([e.feature_importances_ for e in model.estimators_], axis=0)
    return pd.Series(imp, index=names).sort_values(ascending=False)


def predict_interval(model, history, quantiles_path=os.path.join(MODELS_DIR, "residual_quantiles.json")):
    """Forecast plus an 80% interval. Returns DataFrame: forecast_kw, lower_kw, upper_kw."""
    fc = predict_next_24h(model, history)
    with open(quantiles_path) as f:
        q = json.load(f)
    lower = np.clip(fc.to_numpy() + np.array(q["lower"]), 0, None)
    upper = np.clip(fc.to_numpy() + np.array(q["upper"]), 0, None)
    return pd.DataFrame({"forecast_kw": fc.to_numpy(), "lower_kw": lower, "upper_kw": upper}, index=fc.index)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    hourly = load_data()
    X, y = build_dataset(hourly)
    Xtr, ytr, Xva, yva, Xte, yte = split3(X, y)
    print(f"Origins: train {len(Xtr):,} | validation {len(Xva):,} | test {len(Xte):,}")

    # ---- tuning and selection on VALIDATION only
    print("\nTuning Random Forest:")
    rf_val, rf_p, rf = tune(make_rf, RF_GRID, "RF", Xtr, ytr, Xva, yva)
    print("Tuning XGBoost:")
    xgb_val, xgb_p, xgb = tune(make_xgb, XGB_GRID, "XGB", Xtr, ytr, Xva, yva)
    fitted = {"random_forest": rf, "xgboost": xgb}
    val_scores = {"random_forest": rf_val, "xgboost": xgb_val}
    best_name = min(val_scores, key=val_scores.get)
    print(f"\nBest params RF: {rf_p}\nBest params XGB: {xgb_p}")
    print(f"Selected by validation RMSE: {best_name}")

    # ---- final test evaluation (baselines + models on identical rows)
    b24 = baseline(hourly["kw"], Xte.index, 24)
    b168 = baseline(hourly["kw"], Xte.index, 168)
    ok = ~np.isnan(b24).any(axis=1) & ~np.isnan(b168).any(axis=1)
    y_true = yte.to_numpy()[ok]
    preds = {"baseline_same_hour_yesterday": b24[ok], "baseline_same_hour_last_week": b168[ok]}
    for name, m in fitted.items():
        preds[name] = m.predict(Xte)[ok]

    summary, per_h = [], []
    for name, p in preds.items():
        overall, by_h = evaluate(y_true, p)
        summary.append({"model": name, "val_RMSE": val_scores.get(name, np.nan),
                        **overall, "MAPE": mape(y_true, p)})
        by_h.insert(0, "model", name)
        per_h.append(by_h)
    metrics = pd.DataFrame(summary)
    metrics.to_csv(os.path.join(REPORTS_DIR, "model_metrics.csv"), index=False)
    pd.concat(per_h, ignore_index=True).to_csv(os.path.join(REPORTS_DIR, "per_horizon_metrics.csv"), index=False)
    print(f"\nTest metrics on {ok.sum():,} origins:\n{metrics.round(4).to_string(index=False)}")

    # ---- save models (check size)
    for name, m in {**fitted, "best_model": fitted[best_name]}.items():
        path = os.path.join(MODELS_DIR, f"{name}.joblib")
        joblib.dump(m, path, compress=3)
        mb = os.path.getsize(path) / 1e6
        print(f"Saved {path} ({mb:.0f} MB)" + ("  <-- TOO BIG FOR GITHUB, raise min_samples_leaf" if mb > MAX_MODEL_MB else ""))

    # ---- feature importance
    names = list(X.columns)
    fi = pd.DataFrame({n: feature_importance(m, names) for n, m in fitted.items()}).fillna(0)
    fi.sort_values(best_name, ascending=False).to_csv(os.path.join(REPORTS_DIR, "feature_importance.csv"))
    fi[best_name].sort_values().plot.barh(figsize=(7, 5), title=f"Feature importance ({best_name})")
    plt.xlabel("Importance"); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "06_feature_importance.png"), dpi=150); plt.close()

    # ---- prediction intervals: empirical residual quantiles per horizon, calibrated on VALIDATION
    res = yva.to_numpy() - fitted[best_name].predict(Xva)
    lo, hi = INTERVAL_ALPHA / 2, 1 - INTERVAL_ALPHA / 2
    q = {"alpha": INTERVAL_ALPHA, "lower": np.quantile(res, lo, axis=0).tolist(),
         "upper": np.quantile(res, hi, axis=0).tolist()}
    with open(os.path.join(MODELS_DIR, "residual_quantiles.json"), "w") as f:
        json.dump(q, f)
    test_pred = fitted[best_name].predict(Xte)
    inside = (yte.to_numpy() >= test_pred + np.array(q["lower"])) & (yte.to_numpy() <= test_pred + np.array(q["upper"]))
    cov = pd.DataFrame({"horizon": range(1, HORIZON + 1), "coverage": inside.mean(axis=0)})
    cov.to_csv(os.path.join(REPORTS_DIR, "interval_coverage.csv"), index=False)
    print(f"\n80% interval coverage on the test set: {inside.mean():.1%} (target 80%)")

    # ---- prediction vs actual plot (first 7 test days, horizons 1 and 24)
    n = 24 * 7
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, h in zip(axes, (1, 24)):
        idx = Xte.index[:n] + pd.Timedelta(hours=h)
        ax.plot(idx, yte.to_numpy()[:n, h - 1], label="Actual")
        ax.plot(idx, test_pred[:n, h - 1], label="Predicted")
        ax.set_title(f"{h}-hour-ahead forecast ({best_name})"); ax.set_ylabel("kW"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "07_pred_vs_actual.png"), dpi=150); plt.close()


if __name__ == "__main__":
    main()