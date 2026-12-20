# PeakPilot brainstorm and locked MVP scope

Date locked: 2026-12-19, before any model results were seen.

## The person and the moment

Maya is a campus facilities or sustainability coordinator. It is Monday at
8:00 a.m. Today she gets a utility bill and a vague feeling that some
buildings ran all weekend. She cannot tell which building wasted power,
how much, or when tomorrow's peak will hit. PeakPilot gives her one page:
which buildings look wasteful while empty, tomorrow's hourly forecast and
peak, and what shifting flexible load away from the peak could save.

## Why this project for Shima

- It creates the missing sustainability and energy thread for ABB's
  Sustainable Talent Program: electrification, automation, and a
  resource-efficient future, shown through a working tool instead of only
  an essay claim.
- It reuses skills already on her resume: Python, pandas, scikit-learn,
  dashboards, and UX design for non-technical users.
- Her edge is the story around it: resource limits seen in Rwanda,
  teaching students in Kigali, and designing for vulnerable users at
  Develop for Good. The tool is about not wasting power that people need.

## Data source (real, public, no login)

Building Data Genome Project 2 (BDG2): hourly whole-building electricity
meter data from 1,636 non-residential buildings in 2016 and 2017, with
building metadata and weather. License: CC BY-SA 4.0. Citation: Miller et
al., Scientific Data 7, 368 (2020), https://doi.org/10.1038/s41597-020-00712-x

MVP sample: education and office buildings with good data coverage,
2016 for training and 2017 for testing, so the split respects time.

## MVP v1 (build now)

1. Forecast: next-day hourly electricity per building. Features: hour and
   day-of-week cycles, weekend flag, outdoor temperature, building size
   and primary use, and lagged use 24 hours and 168 hours (one week) ago
   plus a trailing 24-hour mean. Model: gradient-boosted trees.
2. Honest baseline: same hour last week (persistence). The model must be
   compared with it on 2017 data using MAE and WAPE.
3. Waste flags: hours when a building is probably empty (22:00 to 05:00,
   and weekends for education and office buildings) where actual use is
   well above that building's own typical empty-hour level. Report the
   excess in kWh, with estimated cost and CO2 clearly labeled estimates.
4. Load-shift simulator: move a chosen share of flexible load out of the
   forecast peak window into off-peak hours. Report peak kW reduction and
   estimated cost and CO2 change under editable price assumptions.
5. Dashboard: one page a non-technical coordinator can read in a minute,
   plus a Streamlit app version using the same processed data.

## Deliberately left out of v1

- No Augustana meter data yet (buildings in BDG2 are anonymized). A campus
  pilot needs facilities permission and real meter access.
- No hardware, no smart-meter integration, no automated control of HVAC.
  PeakPilot recommends; a human decides.
- No claim of verified savings. Every dollar and CO2 number is a scenario
  estimate with its assumptions shown.

## Kill test, set before results

- Model test: if the forecast does not beat the same-hour-last-week
  baseline on 2017 WAPE, say so plainly and simplify the product to the
  waste report only. Do not tune on the test year to force a win.
- User test: show the dashboard to 3 people in campus facilities,
  sustainability, or a related club. Pass if at least 2 say they would
  review a weekly waste report and can name a building or schedule they
  would check first. Fail means rethink the user, not add features.

## Biggest risks

- Occupancy is assumed from building type and hour, not measured, so a
  waste flag is a prompt to check, not proof of waste.
- CO2 per kWh depends on the local grid mix; the dashboard must show the
  factor it uses and let the user change it.
- A model trained on anonymized buildings elsewhere may not transfer to
  Augustana buildings without local data.
