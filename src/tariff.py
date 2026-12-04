"""Time-of-use tariff. Edit TARIFF to change peak hours and rates (same numbers go in the report)."""
import numpy as np

# (start_hour inclusive, end_hour exclusive, price per kWh)
TARIFF = [
    (0, 7, 0.10),    # off-peak
    (7, 18, 0.15),   # standard
    (18, 22, 0.25),  # peak
    (22, 24, 0.15),  # standard
]
CURRENCY = "€"


def validate_tariff(tariff):
    """Raise ValueError unless the bands cover hours 0-23 exactly once with finite, non-negative prices."""
    seen = np.zeros(24, dtype=int)
    for band in tariff:
        if len(band) != 3:
            raise ValueError(f"tariff band must be (start, end, price): {band}")
        start, end, price = band
        if int(start) != start or int(end) != end or not (0 <= start < end <= 24):
            raise ValueError(f"tariff band hours must be integers with 0 <= start < end <= 24: {band}")
        if not np.isfinite(price) or price < 0:
            raise ValueError(f"tariff price must be finite and >= 0: {band}")
        seen[int(start):int(end)] += 1
    if (seen == 0).any():
        raise ValueError(f"tariff does not cover hours {np.flatnonzero(seen == 0).tolist()}")
    if (seen > 1).any():
        raise ValueError(f"tariff bands overlap at hours {np.flatnonzero(seen > 1).tolist()}")


def hourly_rates(tariff=TARIFF) -> np.ndarray:
    """Return 24 prices (one per hour of day). Invalid or incomplete tariffs raise ValueError."""
    validate_tariff(tariff)
    rates = np.zeros(24)
    for start, end, price in tariff:
        rates[int(start):int(end)] = price
    return rates


def _as_24(values, name):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (24,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be 24 finite hourly values")
    return arr


def daily_cost(profile_kw, rates=None) -> float:
    """Cost of a 24-value kW profile (each value = average kW over that hour = kWh)."""
    rates = hourly_rates() if rates is None else _as_24(rates, "rates")
    return float(np.dot(_as_24(profile_kw, "profile_kw"), rates))


def percent_saving(before, after) -> float:
    """100 * (before - after) / before. Returns 0.0 when before <= 0 (no cost to reduce)."""
    if not before > 0:
        return 0.0
    return 100.0 * (before - after) / before


def rate_tiers(rates) -> list:
    """Label each hour 'off-peak' (lowest rate), 'peak' (highest rate) or 'standard'.
    If all 24 rates are equal every hour is 'standard'."""
    r = _as_24(rates, "rates")
    lo, hi = r.min(), r.max()
    if np.isclose(lo, hi):
        return ["standard"] * 24
    return ["off-peak" if np.isclose(x, lo) else "peak" if np.isclose(x, hi) else "standard" for x in r]
