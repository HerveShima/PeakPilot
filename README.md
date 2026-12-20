# PeakPilot

**Which buildings waste power while they are probably empty, when will
tomorrow's peak hit, and what could shifting flexible load save?**

**Live dashboard:** https://herveshima.github.io/PeakPilot/

PeakPilot is a building-energy forecasting and waste-flagging tool built
by Shima Herve Ndikuryayo. It uses real hourly electricity meter data,
forecasts the next day's load, flags probably-empty hours that run far
above a building's own typical empty level, and simulates shifting
flexible load out of the afternoon peak window.

![PeakPilot dashboard](outputs/dashboard-preview.png)

## Results (real data, honest split)

- Data: Building Data Genome Project 2, hourly whole-building electricity,
  2016-2017. Sample: **36 buildings** (18 Education, 18 Office, U.S. sites),
  **625,012 building-hours** after feature lags.
- Split: train on **2016**, test on **2017**. The model never sees the test
  year during training, and there was no tuning on the test year.
- Forecast: gradient-boosted trees with calendar cycles, outdoor
  temperature, building size and use, and lagged load (24h, 168h, trailing
  24h mean).
- **WAPE 7.7%** on 2017, versus **12.7%** for the same-hour-last-week
  baseline: **39% more accurate**. MAE 11.3 kWh per building-hour,
  versus 18.5 kWh for the baseline.
- Waste flags: **10,165 probably-empty hours** in 2017 ran far above each
  building's typical empty level (learned from 2016), totaling
  **1.14 GWh of excess**, an estimated **$124,962** and **398 metric tons
  CO2e** under the stated price and EPA grid-factor assumptions. These are
  prompts to check a building, not verified waste or verified savings.
- Load-shift example: on the demo day (2017-07-06, the highest forecast
  summer weekday peak), shifting 15% of 12:00-18:00 load to night hours
  moves 8,029 kWh, cuts the forecast peak from 9,158 kW to 8,695 kW
  (-5.1%), and saves an estimated $883 that day at scenario prices of
  $0.22/kWh peak and $0.11/kWh off-peak.

## Why I built it

I have seen what resource limits look like growing up in Rwanda, I taught
Python to high school students in Kigali, and at Develop for Good I
designed for medically vulnerable and unhoused users. Sustainability, to
me, is not only using cleaner energy. It is also not wasting the energy
people already have. Buildings often run at night and on weekends as if
they were full. PeakPilot makes that invisible waste visible, in numbers
a facilities coordinator can act on the same morning.

## Run it

Windows (PowerShell), from this folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\download_data.py      # public BDG2 data, about 195 MB
python src\prepare_data.py       # select 36 buildings, join weather
python src\run_pipeline.py       # train, score, export dashboard data
python src\build_dashboard.py    # refresh docs\data.js
python -m pytest tests\ -q
```

Then open `docs\index.html` in a browser, or run the Streamlit
version with `streamlit run app.py`.

## How it works

- `src/peakpilot.py` - core logic: probably-empty rule, leak-free lag
  features, waste flags, load shifting. Unit tested in `tests/`.
- `src/prepare_data.py` - building selection rules, including a
  data-quality screen (mean intensity at most 3 W/sq ft, stable load
  between years) after a first inspection found a few meters with
  implausible scale or a level shift that would create fake waste flags.
- `src/run_pipeline.py` - trains on 2016, scores on 2017 against the
  baseline, builds the waste report and dashboard data.
- `docs/` - static one-page dashboard with an interactive
  load-shift simulator. No build step.
- `BRAINSTORM.md` - the locked MVP scope and kill test, written before
  any model results were seen.

## Assumptions and limits

- Probably empty means 22:00-05:00 and weekends for Education/Office
  buildings. Occupancy is assumed, not measured, so weekend classes or
  events can look like waste.
- CO2 uses the EPA eGRID2023 U.S. average factor, 0.350 kg CO2e/kWh.
  The right factor depends on the local grid.
- Prices are scenario assumptions, not a real campus tariff.
- Shifting load changes timing and cost. With one average CO2 factor it
  does not change estimated CO2; claiming otherwise would need hourly
  grid-mix data.
- BDG2 buildings are anonymized. This is not Augustana meter data yet.
  Next step: show the dashboard to campus facilities and sustainability
  staff, and ask what a weekly waste report would need to be useful.

## Data and license

Building Data Genome Project 2 (CC BY-SA 4.0):
Miller et al., "The Building Data Genome Project 2, energy meter data
from the ASHRAE Great Energy Predictor III competition",
*Scientific Data* 7, 368 (2020). https://doi.org/10.1038/s41597-020-00712-x
