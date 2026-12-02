"""Forecast provider for the app.

Member 2 contract: predict_next_24h(model, history) -> pandas Series of 24 hourly kW
values indexed by future timestamps (in src/model.py).

get_forecast() returns a Series indexed by hour of day (0..23), so it lines up with
the tariff, which is defined per clock hour. Falls back to a dummy profile if the
model or src/model.py is not available yet.
"""
from pathlib import Path
import numpy as np
import pandas as pd

MODEL_PATH = Path("models/best_model.joblib")
QUANTILES_PATH = Path("models/residual_quantiles.json")   # written by src/ml_improve.py

# Why the last get_forecast() call used the dummy profile (None = real model was used).
# The app must show this to the user: a dummy forecast must never look like a model forecast.
FALLBACK_REASON = None


def dummy_forecast() -> pd.Series:
    """Typical household daily shape: morning bump, evening peak."""
    h = np.arange(24)
    base = 0.8 + 0.4 * np.exp(-((h - 7.5) ** 2) / 4) + 1.6 * np.exp(-((h - 19.5) ** 2) / 5)
    return pd.Series(np.round(base, 3), index=h, name="kw")


def to_hour_of_day(s) -> pd.Series:
    """Re-index 24 consecutive hourly values by clock hour (0..23)."""
    s = pd.Series(s)
    if isinstance(s.index, pd.DatetimeIndex):
        s = pd.Series(s.to_numpy(dtype=float), index=s.index.hour, name="kw").sort_index()
    else:
        s = pd.Series(s.to_numpy(dtype=float), index=range(24), name="kw")
    if len(s) != 24 or s.index.duplicated().any():
        raise ValueError("expected 24 consecutive hourly values")
    return s


def load_model():
    """Trained model from models/best_model.joblib, or None if unavailable."""
    try:
        import joblib
        return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    except Exception:
        return None


def load_history():
    """Hourly DataFrame with column 'kw' (from data_prep.load_data), or None."""
    try:
        from src.data_prep import load_data
        return load_data()
    except Exception:
        return None


def get_forecast(model=None, history=None):
    """Return (forecast Series by hour of day, source) where source is "model" or "dummy".

    Any failure (missing model, missing data, bad history, prediction error) falls back to the
    dummy profile AND records the reason in FALLBACK_REASON, so the app can warn the user.
    """
    global FALLBACK_REASON
    FALLBACK_REASON = None
    try:
        from src.model import predict_next_24h
        model = load_model() if model is None else model
        history = load_history() if history is None else history
        if model is None:
            FALLBACK_REASON = f"trained model not found or failed to load ({MODEL_PATH})"
        elif history is None:
            FALLBACK_REASON = "historical data could not be loaded (data/hourly.csv)"
        else:
            return to_hour_of_day(predict_next_24h(model, history)), "model"
    except Exception as e:                      # not only ImportError
        FALLBACK_REASON = f"{type(e).__name__}: {e}"
    return dummy_forecast(), "dummy"


def get_forecast_interval(model, history, quantiles_path=QUANTILES_PATH):
    """Forecast with an 80% prediction interval, indexed by hour of day.

    Columns: forecast_kw, lower_kw, upper_kw. The interval is the forecast plus the 10th and 90th
    percentile of the validation-year residuals for each horizon (src/ml_improve.py); its coverage
    on the 2010 test set is in reports/interval_coverage.csv. Returns None if unavailable.
    """
    import json
    from src.model import predict_next_24h
    if not Path(quantiles_path).exists():
        return None
    q = json.loads(Path(quantiles_path).read_text())
    fc = predict_next_24h(model, history)
    lower = np.clip(fc.to_numpy() + np.array(q["lower"]), 0, None)
    upper = np.clip(fc.to_numpy() + np.array(q["upper"]), 0, None)
    out = pd.DataFrame({"forecast_kw": fc.to_numpy(), "lower_kw": lower, "upper_kw": upper}, index=fc.index)
    out.index = out.index.hour
    return out.sort_index()


def forecast_for_day(model, history, day):
    """Forecast `day` using only data before it. Returns (forecast, actual) Series by hour of day,
    or (None, None) if there is not enough history or the day is incomplete."""
    from src.model import predict_next_24h
    start = pd.Timestamp(day).normalize()
    past = history[history.index < start]
    actual = history.loc[start: start + pd.Timedelta(hours=23), "kw"]
    if past.empty or len(actual) != 24:
        return None, None
    return to_hour_of_day(predict_next_24h(model, past)), to_hour_of_day(actual)


def backtest(model, history, day):
    """DataFrame(Forecast, Actual) by hour for a past day, or None."""
    fc, actual = forecast_for_day(model, history, day)
    if fc is None:
        return None
    return pd.DataFrame({"Forecast": fc, "Actual": actual})