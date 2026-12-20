import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from peakpilot import add_features, is_probably_empty, shift_load, wape, waste_flags


def test_probably_empty_night_and_weekend():
    ts = pd.Series(pd.to_datetime([
        "2017-07-03 10:00",  # Monday morning: occupied
        "2017-07-03 23:00",  # Monday night: empty
        "2017-07-08 10:00",  # Saturday morning: empty
    ]))
    assert is_probably_empty(ts).tolist() == [False, True, True]


def test_lags_do_not_use_future():
    rows = 200
    df = pd.DataFrame({
        "timestamp": pd.date_range("2017-01-01", periods=rows, freq="h"),
        "building_id": "A",
        "kwh": range(rows),
        "air_temperature_c": 20.0,
        "sqft": 10000,
        "primary_use": "Office",
    })
    out = add_features(df)
    row = out.iloc[180]
    assert row["lag_24h"] == 156
    assert row["lag_168h"] == 12


def test_wape():
    assert wape(pd.Series([100.0, 100.0]), pd.Series([110.0, 90.0])) == pytest.approx(0.10)


def test_waste_flags_use_training_typical_level():
    train = pd.DataFrame({
        "timestamp": pd.to_datetime(["2016-01-02 02:00", "2016-01-03 02:00"]),
        "building_id": "A",
        "kwh": [10.0, 10.0],
    })
    test = pd.DataFrame({
        "timestamp": pd.to_datetime(["2017-01-01 02:00", "2017-01-02 02:00"]),
        "building_id": "A",
        "kwh": [12.0, 40.0],
    })
    flagged = waste_flags(train, test)
    assert len(flagged) == 1
    assert flagged.iloc[0]["excess_kwh"] == 30.0


def test_shift_load_moves_energy_and_cuts_peak():
    profile = [100.0] * 24
    profile[15] = 1000.0
    result = shift_load(profile, peak_hours=[14, 15, 16, 17],
                        offpeak_hours=list(range(6)), flexible_share=0.15)
    assert result["moved_kwh"] == pytest.approx(195.0)
    assert sum(result["shifted_profile"]) == pytest.approx(sum(profile))
    assert result["shifted_peak_kw"] < result["original_peak_kw"]
    assert result["est_cost_saving_usd"] > 0


def test_shift_load_rejects_bad_share():
    with pytest.raises(ValueError):
        shift_load([1.0] * 24, [15], [0], flexible_share=1.5)
