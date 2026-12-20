"""PeakPilot Streamlit app. Run: streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
data = json.loads((ROOT / "outputs" / "dashboard_data.json").read_text())
m, w = data["metrics"], data["waste_total"]

st.set_page_config(page_title="PeakPilot", page_icon="⚡", layout="wide")
st.title("PeakPilot")
st.caption(
    "Which buildings waste power while probably empty, when will the peak "
    "hit, and what could shifting flexible load save?"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast WAPE (2017)", f"{m['model_wape']*100:.1f}%",
          f"baseline {m['baseline_wape']*100:.1f}%")
c2.metric("Buildings", m["buildings"])
c3.metric("Flagged excess, 2017", f"{w['excess_kwh']/1e6:.2f} GWh")
c4.metric("Est. value of excess", f"${w['est_cost_usd']:,.0f}")

st.subheader(f"Forecast vs actual, {data['demo_date']}")
chart = pd.DataFrame(
    {"Forecast kW": data["portfolio_forecast"], "Actual kW": data["portfolio_actual"]},
    index=[f"{h}:00" for h in range(24)],
)
st.line_chart(chart)

st.subheader("Load-shift simulator")
share = st.slider("Share of peak-window load to move to night hours (%)", 0, 30, 15)
load = data["portfolio_forecast"]
moved = sum(load[h] for h in data["peak_window"]) * share / 100
shifted = load.copy()
for h in data["peak_window"]:
    shifted[h] *= 1 - share / 100
for h in data["offpeak_window"]:
    shifted[h] += moved / len(data["offpeak_window"])
st.write(
    f"Forecast peak {max(load):,.0f} kW → {max(shifted):,.0f} kW, "
    f"moving {moved:,.0f} kWh. Cost saving is an estimate under the "
    "scenario prices in the README."
)

st.subheader("Buildings to check first")
buildings = pd.DataFrame(data["buildings"])[
    ["building_id", "primary_use", "sqft", "flagged_hours",
     "excess_kwh", "est_cost_usd", "est_co2_kg"]
].head(10)
st.dataframe(buildings, use_container_width=True)
st.caption(
    "Probably-empty hours are assumed (nights and weekends), not measured. "
    "A flag means go check the building. Data: Building Data Genome "
    "Project 2, CC BY-SA 4.0."
)
