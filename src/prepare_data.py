"""Select a clean, explainable sample of BDG2 buildings.

Selection rules, fixed before modeling:
- Education or Office buildings in U.S. time zones, with an electricity meter
- 5,000 to 300,000 sq ft, so one huge building cannot dominate the story
- At least 90% hourly coverage in both 2016 and 2017
- Mean load at least 5 kWh per hour, so waste flags are meaningful
- Data-quality screen added after a first inspection on 2026-12-19:
  mean intensity at most 3 W/sq ft and 2017/2016 mean-load ratio between
  0.7 and 1.4. A few BDG2 meters have implausible scale or a level shift
  between years, which would create fake waste flags.
- Up to 36 buildings, balanced across Education and Office where possible
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


def select_buildings(meta: pd.DataFrame, elec: pd.DataFrame) -> pd.DataFrame:
    candidates = meta[
        (meta["electricity"] == "Yes")
        & meta["primaryspaceusage"].isin(["Education", "Office"])
        & meta["timezone"].str.startswith("US/")
        & meta["sqft"].between(5_000, 300_000)
    ].copy()
    candidates = candidates[candidates["building_id"].isin(elec.columns)]

    years = elec["timestamp"].dt.year
    stats = []
    for building_id in candidates["building_id"]:
        series = elec[building_id]
        stats.append(
            {
                "building_id": building_id,
                "coverage_2016": series[years == 2016].notna().mean(),
                "coverage_2017": series[years == 2017].notna().mean(),
                "mean_kwh": series.mean(),
                "mean_2016": series[years == 2016].mean(),
                "mean_2017": series[years == 2017].mean(),
                "p99_kwh": series.quantile(0.99),
            }
        )
    stats = pd.DataFrame(stats)
    chosen = candidates.merge(stats, on="building_id")
    chosen["mean_w_per_sqft"] = 1000 * chosen["mean_kwh"] / chosen["sqft"]
    chosen["year_ratio"] = chosen["mean_2017"] / chosen["mean_2016"]
    chosen = chosen[
        (chosen["coverage_2016"] >= 0.90)
        & (chosen["coverage_2017"] >= 0.90)
        & (chosen["mean_kwh"] >= 5)
        & (chosen["mean_w_per_sqft"] <= 3)
        & chosen["year_ratio"].between(0.7, 1.4)
    ].sort_values(["primaryspaceusage", "coverage_2017", "building_id"],
                  ascending=[True, False, True])

    picked = pd.concat(
        [group.head(18) for _, group in chosen.groupby("primaryspaceusage")]
    ).sort_values("building_id")
    return picked


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(RAW / "metadata.csv")

    # Only read candidate building columns from the 175 MB wide file.
    header = pd.read_csv(RAW / "electricity_cleaned.csv", nrows=0).columns
    candidate_ids = [
        b for b in meta.loc[
            (meta["electricity"] == "Yes")
            & meta["primaryspaceusage"].isin(["Education", "Office"])
            & meta["timezone"].str.startswith("US/")
            & meta["sqft"].between(5_000, 300_000),
            "building_id",
        ]
        if b in header
    ]
    elec = pd.read_csv(
        RAW / "electricity_cleaned.csv",
        usecols=["timestamp"] + candidate_ids,
        parse_dates=["timestamp"],
    )

    buildings = select_buildings(meta, elec)
    print(f"selected {len(buildings)} buildings")
    print(buildings["primaryspaceusage"].value_counts().to_dict())

    long = elec[["timestamp"] + buildings["building_id"].tolist()].melt(
        id_vars="timestamp", var_name="building_id", value_name="kwh"
    ).dropna(subset=["kwh"])
    long = long[long["kwh"] >= 0]

    weather = pd.read_csv(
        RAW / "weather.csv",
        usecols=["timestamp", "site_id", "airTemperature"],
        parse_dates=["timestamp"],
    ).rename(columns={"airTemperature": "air_temperature_c"})

    info = buildings[
        ["building_id", "site_id", "primaryspaceusage", "sqft", "timezone"]
    ].rename(columns={"primaryspaceusage": "primary_use"})
    data = long.merge(info, on="building_id", how="left").merge(
        weather, on=["timestamp", "site_id"], how="left"
    )
    # Weather gaps: fill within each site by time order, then with site median.
    data = data.sort_values(["site_id", "timestamp"])
    data["air_temperature_c"] = data.groupby("site_id")[
        "air_temperature_c"
    ].transform(lambda s: s.interpolate(limit_direction="both"))
    data["air_temperature_c"] = data.groupby("site_id")[
        "air_temperature_c"
    ].transform(lambda s: s.fillna(s.median()))

    data.to_csv(PROCESSED / "hourly_energy.csv.gz", index=False)
    buildings.to_csv(PROCESSED / "selected_buildings.csv", index=False)
    print(f"rows: {len(data):,}  range: {data.timestamp.min()} to {data.timestamp.max()}")


if __name__ == "__main__":
    main()
