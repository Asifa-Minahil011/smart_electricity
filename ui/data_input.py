"""CSV upload parsing for the dashboard (UI-side helper; does not touch the ML code)."""
import pandas as pd

try:
    from src.model import MIN_HISTORY_HOURS
except Exception:  # model module unavailable
    MIN_HISTORY_HOURS = 169


def parse_uploaded_csv(file) -> pd.DataFrame:
    """CSV with a datetime column (first column) and a kW column (named 'kw', else the second column).

    Returns an hourly DataFrame with column 'kw' and a DatetimeIndex.
    """
    raw = pd.read_csv(file)
    if raw.shape[1] < 2:
        raise ValueError("CSV needs a datetime column and a kW column")
    kw_col = "kw" if "kw" in raw.columns else raw.columns[1]
    idx = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
    df = pd.DataFrame({"kw": pd.to_numeric(raw[kw_col], errors="coerce").to_numpy()},
                      index=pd.DatetimeIndex(idx, name="datetime"))
    df = df[df.index.notna()].sort_index()
    df = df.resample("h").mean().interpolate(limit=6).dropna()
    if len(df) < MIN_HISTORY_HOURS:
        raise ValueError(f"need at least {MIN_HISTORY_HOURS} consecutive hourly rows, got {len(df)}")
    return df
