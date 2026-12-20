"""PeakPilot core logic: features, waste flags, and load shifting.

Kept separate from the dashboard so every rule can be unit tested and
explained in an interview.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# EPA eGRID2023 (rev. 2) U.S. average total output rate:
# 770.884 lb CO2e/MWh = 0.350 kg CO2e/kWh. Editable in the dashboard,
# because the right factor depends on the local grid.
DEFAULT_CO2_KG_PER_KWH = 0.350
DEFAULT_PEAK_PRICE = 0.22   # $/kWh, scenario assumption, editable
DEFAULT_OFFPEAK_PRICE = 0.11  # $/kWh, scenario assumption, editable


def is_probably_empty(ts: pd.Series) -> pd.Series:
    """Education/office buildings: nights and weekends are probably empty.

    This is an assumption, not a measurement. A waste flag means
    "go check this building", not "this building definitely wasted power".
    """
    hour = ts.dt.hour
    weekend = ts.dt.weekday >= 5
    night = (hour >= 22) | (hour < 5)
    return night | weekend


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, weather, and lag features. Lags never use the future."""
    out = df.sort_values(["building_id", "timestamp"]).copy()
    ts = out["timestamp"]
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.weekday
    out["month"] = ts.dt.month
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    day_of_year = ts.dt.strftime("%j").astype(int)
    out["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    # Heating / cooling degree style features around a comfort band.
    out["cooling_deg"] = (out["air_temperature_c"] - 22).clip(lower=0)
    out["heating_deg"] = (16 - out["air_temperature_c"]).clip(lower=0)

    grouped = out.groupby("building_id")["kwh"]
    out["lag_24h"] = grouped.shift(24)
    out["lag_168h"] = grouped.shift(168)  # same hour last week = baseline
    out["trailing_24h_mean"] = grouped.transform(
        lambda s: s.shift(1).rolling(24, min_periods=12).mean()
    )
    out["log_sqft"] = np.log1p(out["sqft"])
    out["is_education"] = (out["primary_use"] == "Education").astype(int)
    return out


FEATURES = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "is_weekend", "air_temperature_c", "cooling_deg", "heating_deg",
    "lag_24h", "lag_168h", "trailing_24h_mean", "log_sqft", "is_education",
]


def wape(actual: pd.Series, predicted: pd.Series) -> float:
    """Weighted absolute percentage error: total error / total actual."""
    denom = actual.abs().sum()
    return float((actual - predicted).abs().sum() / denom) if denom else float("nan")


def waste_flags(
    train: pd.DataFrame,
    test: pd.DataFrame,
    ratio_threshold: float = 1.5,
    min_excess_kwh: float = 5.0,
) -> pd.DataFrame:
    """Flag probably-empty hours far above the building's typical empty level.

    The typical level for each building and hour is learned from the
    training year only, then applied to the test year.
    """
    train_empty = train[is_probably_empty(train["timestamp"])].copy()
    train_empty["hour"] = train_empty["timestamp"].dt.hour
    typical = (
        train_empty.groupby(["building_id", "hour"])["kwh"]
        .median()
        .rename("typical_empty_kwh")
        .reset_index()
    )

    flagged = test[is_probably_empty(test["timestamp"])].copy()
    flagged["hour"] = flagged["timestamp"].dt.hour
    flagged = flagged.merge(typical, on=["building_id", "hour"], how="left")
    flagged["excess_kwh"] = flagged["kwh"] - flagged["typical_empty_kwh"]
    flagged = flagged[
        (flagged["kwh"] > ratio_threshold * flagged["typical_empty_kwh"])
        & (flagged["excess_kwh"] >= min_excess_kwh)
    ]
    return flagged.sort_values("excess_kwh", ascending=False)


def summarize_waste(
    flagged: pd.DataFrame,
    co2_kg_per_kwh: float = DEFAULT_CO2_KG_PER_KWH,
    price_per_kwh: float = DEFAULT_OFFPEAK_PRICE,
) -> pd.DataFrame:
    """Per-building waste summary. Cost and CO2 are labeled estimates."""
    if flagged.empty:
        return pd.DataFrame(
            columns=["building_id", "flagged_hours", "excess_kwh",
                     "est_cost_usd", "est_co2_kg"]
        )
    summary = (
        flagged.groupby("building_id")
        .agg(flagged_hours=("excess_kwh", "size"), excess_kwh=("excess_kwh", "sum"))
        .reset_index()
        .sort_values("excess_kwh", ascending=False)
    )
    summary["est_cost_usd"] = summary["excess_kwh"] * price_per_kwh
    summary["est_co2_kg"] = summary["excess_kwh"] * co2_kg_per_kwh
    return summary


def shift_load(
    hourly_kwh: list[float] | np.ndarray,
    peak_hours: list[int],
    offpeak_hours: list[int],
    flexible_share: float,
    peak_price: float = DEFAULT_PEAK_PRICE,
    offpeak_price: float = DEFAULT_OFFPEAK_PRICE,
    co2_kg_per_kwh: float = DEFAULT_CO2_KG_PER_KWH,
) -> dict:
    """Move a share of peak-window load into off-peak hours.

    Total energy stays the same; only timing changes. Cost changes because
    peak and off-peak prices differ. CO2 uses one average grid factor, so
    shifting alone does not change estimated CO2 unless the user supplies
    different peak/off-peak factors later. That honesty is deliberate.
    """
    if not 0 <= flexible_share <= 1:
        raise ValueError("flexible_share must be between 0 and 1")
    load = np.asarray(hourly_kwh, dtype=float).copy()
    if len(load) != 24:
        raise ValueError("hourly_kwh must have 24 values")

    moved = load[peak_hours].sum() * flexible_share
    shifted = load.copy()
    shifted[peak_hours] *= (1 - flexible_share)
    if offpeak_hours and moved > 0:
        shifted[offpeak_hours] += moved / len(offpeak_hours)

    def cost(profile: np.ndarray) -> float:
        prices = np.full(24, offpeak_price)
        prices[peak_hours] = peak_price
        return float((profile * prices).sum())

    return {
        "original_peak_kw": float(load.max()),
        "shifted_peak_kw": float(shifted.max()),
        "peak_reduction_kw": float(load.max() - shifted.max()),
        "peak_reduction_pct": float(
            100 * (load.max() - shifted.max()) / load.max()
        ) if load.max() else 0.0,
        "moved_kwh": float(moved),
        "est_cost_before_usd": cost(load),
        "est_cost_after_usd": cost(shifted),
        "est_cost_saving_usd": cost(load) - cost(shifted),
        "est_co2_kg": float(load.sum() * co2_kg_per_kwh),
        "shifted_profile": shifted.round(2).tolist(),
    }
