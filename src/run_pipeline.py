"""Train the forecast model, score it honestly, and export dashboard data.

Time split: train on 2016, test on 2017. The baseline is the same hour
last week. No tuning on the test year.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from peakpilot import (
    DEFAULT_CO2_KG_PER_KWH,
    FEATURES,
    add_features,
    shift_load,
    summarize_waste,
    wape,
    waste_flags,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(PROCESSED / "hourly_energy.csv.gz", parse_dates=["timestamp"])
    featured = add_features(data).dropna(subset=FEATURES + ["kwh"])

    train = featured[featured["timestamp"].dt.year == 2016]
    test = featured[featured["timestamp"].dt.year == 2017].copy()
    print(f"train rows {len(train):,}  test rows {len(test):,}")

    model = HistGradientBoostingRegressor(
        max_iter=350, learning_rate=0.06, max_leaf_nodes=63,
        min_samples_leaf=40, random_state=42,
    )
    model.fit(train[FEATURES], train["kwh"])
    test["forecast_kwh"] = np.clip(model.predict(test[FEATURES]), 0, None)
    test["baseline_kwh"] = test["lag_168h"]

    metrics = {
        "buildings": int(data["building_id"].nunique()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "model_mae_kwh": float(mean_absolute_error(test["kwh"], test["forecast_kwh"])),
        "model_rmse_kwh": float(np.sqrt(mean_squared_error(test["kwh"], test["forecast_kwh"]))),
        "model_wape": wape(test["kwh"], test["forecast_kwh"]),
        "baseline_mae_kwh": float(mean_absolute_error(test["kwh"], test["baseline_kwh"])),
        "baseline_wape": wape(test["kwh"], test["baseline_kwh"]),
    }
    metrics["wape_improvement_pct"] = float(
        100 * (metrics["baseline_wape"] - metrics["model_wape"]) / metrics["baseline_wape"]
    )
    print(json.dumps(metrics, indent=2))

    # Waste flags: typical empty level learned from 2016, applied to 2017.
    flagged = waste_flags(train, test)
    waste = summarize_waste(flagged)
    waste.to_csv(OUTPUTS / "waste_report.csv", index=False)
    print(f"flagged empty hours: {len(flagged):,}  excess: {flagged['excess_kwh'].sum():,.0f} kWh")

    # Demo day: the summer 2017 weekday with the highest forecast portfolio peak.
    portfolio = (
        test.groupby("timestamp")[["kwh", "forecast_kwh"]].sum().reset_index()
    )
    summer = portfolio[
        (portfolio["timestamp"].dt.month.isin([6, 7, 8]))
        & (portfolio["timestamp"].dt.weekday < 5)
    ]
    demo_date = summer.loc[summer["forecast_kwh"].idxmax(), "timestamp"].date()
    demo = test[test["timestamp"].dt.date == demo_date].copy()
    demo_portfolio = (
        demo.groupby(demo["timestamp"].dt.hour)[["kwh", "forecast_kwh"]]
        .sum()
        .reindex(range(24), fill_value=0)
    )
    peak_hour = int(demo_portfolio["forecast_kwh"].idxmax())
    # Utility-style afternoon peak window. A narrow window around the single
    # peak hour would just move the peak to the next hour on a broad plateau.
    peak_window = list(range(12, 18))
    offpeak_window = [h for h in range(0, 6)]
    example_shift = shift_load(
        demo_portfolio["forecast_kwh"].tolist(), peak_window, offpeak_window,
        flexible_share=0.15,
    )

    buildings = []
    info = (
        data.groupby("building_id")
        .agg(site_id=("site_id", "first"), primary_use=("primary_use", "first"),
             sqft=("sqft", "first"))
        .reset_index()
    )
    waste_by_id = waste.set_index("building_id").to_dict("index")
    for _, row in info.iterrows():
        bid = row["building_id"]
        day = (
            demo[demo["building_id"] == bid]
            .groupby(demo.loc[demo["building_id"] == bid, "timestamp"].dt.hour)[
                ["kwh", "forecast_kwh"]
            ]
            .sum()
            .reindex(range(24), fill_value=0)
        )
        w = waste_by_id.get(bid, {})
        buildings.append(
            {
                "building_id": bid,
                "site_id": row["site_id"],
                "primary_use": row["primary_use"],
                "sqft": float(row["sqft"]),
                "flagged_hours": int(w.get("flagged_hours", 0)),
                "excess_kwh": float(w.get("excess_kwh", 0)),
                "est_cost_usd": float(w.get("est_cost_usd", 0)),
                "est_co2_kg": float(w.get("est_co2_kg", 0)),
                "demo_actual": day["kwh"].round(1).tolist(),
                "demo_forecast": day["forecast_kwh"].round(1).tolist(),
            }
        )
    buildings.sort(key=lambda b: b["excess_kwh"], reverse=True)

    dashboard = {
        "metrics": metrics,
        "demo_date": str(demo_date),
        "peak_hour": peak_hour,
        "peak_window": peak_window,
        "offpeak_window": offpeak_window,
        "portfolio_actual": demo_portfolio["kwh"].round(1).tolist(),
        "portfolio_forecast": demo_portfolio["forecast_kwh"].round(1).tolist(),
        "example_shift_15pct": example_shift,
        "waste_total": {
            "flagged_hours": int(len(flagged)),
            "excess_kwh": float(flagged["excess_kwh"].sum()),
            "est_cost_usd": float(waste["est_cost_usd"].sum()) if len(waste) else 0,
            "est_co2_kg": float(waste["est_co2_kg"].sum()) if len(waste) else 0,
        },
        "assumptions": {
            "co2_kg_per_kwh": DEFAULT_CO2_KG_PER_KWH,
            "co2_source": "EPA eGRID2023 U.S. average, 770.884 lb CO2e/MWh",
            "peak_price_usd_per_kwh": 0.22,
            "offpeak_price_usd_per_kwh": 0.11,
            "empty_hours": "22:00-05:00 and weekends, assumed for Education/Office",
            "data_source": "Building Data Genome Project 2, CC BY-SA 4.0",
        },
        "buildings": buildings,
    }
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUTPUTS / "dashboard_data.json").write_text(json.dumps(dashboard, indent=2))
    demo[["timestamp", "building_id", "kwh", "forecast_kwh", "baseline_kwh"]].to_csv(
        OUTPUTS / "forecast_demo_day.csv", index=False
    )
    joblib.dump(model, OUTPUTS / "forecast_model.joblib")
    print(f"demo day {demo_date}, forecast peak hour {peak_hour}:00")


if __name__ == "__main__":
    main()
