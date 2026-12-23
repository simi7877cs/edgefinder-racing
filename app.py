import streamlit as st
import requests
import pandas as pd
import numpy as np
import re
from datetime import datetime
from zoneinfo import ZoneInfo
=====================================================
EDGEFINDER RACING V3
STATISTICAL PREDICTION PLATFORM
=====================================================
st.set_page_config(
page_title="EdgeFinder Racing V3",
page_icon="🏇",
layout="wide"
)
st.title("🏇 EDGEFINDER RACING")
st.caption(
"Statistical horse performance | Race analysis | "
"Predicted rankings"
)
=====================================================
SIDEBAR
=====================================================
with st.sidebar:
st.header("Model configuration")
st.write("API: The Racing API")
st.write("Subscription: Free")
st.write("Mode: Statistical")
st.divider()
st.write("Stage 1: API connection")
st.write("Stage 2: Racecard extraction")
st.write("Stage 3: Data validation")
st.write("Stage 4: Statistical scoring")
st.write("Stage 5: Historical analysis")
st.divider()
st.caption("EdgeFinder V3.0")
=====================================================
SETTINGS
=====================================================
st.header("Model settings")
col1, col2 = st.columns(2)
with col1:
rating_weight = st.slider(
"Official rating importance",
0, 100, 60
)
with col2:
form_weight = st.slider(
"Recent form importance",
0, 100, 40
)
if rating_weight + form_weight == 0:
st.warning("At least one scoring weight must be above zero.")
=====================================================
DATA EXTRACTION
=====================================================
def first_value(data, keys):
for key in keys:
value = data.get(key)
if value is not None and value != "":
return value
return None

def extract_races(payload):
races = []
def walk(obj, inherited=None):
if inherited is None:
inherited = {}
if isinstance(obj, list):
for item in obj:
walk(item, inherited)
return
if not isinstance(obj, dict):
return
context = inherited.copy()
fields = [
"id", "race_id",
"course", "course_name",
"race_time", "off_time", "time",
"race_name", "date", "race_date",
"distance", "distance_f",
"going", "race_type", "type",
"class", "age_band", "prize"
]
for field in fields:
if obj.get(field) is not None:
context[field] = obj[field]
runners = obj.get("runners")
if isinstance(runners, list):
extracted = []
for runner in runners:
if not isinstance(runner, dict):
continue
horse = first_value(
runner,
["horse_name", "horse",
"runner_name", "name"]
)
if isinstance(horse, dict):
horse = first_value(
horse, ["name", "horse_name"]
)
if not horse:
continue
extracted.append({
"Horse": horse,
"Horse ID": first_value(
runner, ["horse_id", "id"]
),
"Jockey": first_value(
runner, ["jockey_name", "jockey"]
),
"Trainer": first_value(
runner, ["trainer_name", "trainer"]
),
"Age": first_value(
runner, ["age"]
),
"Official Rating": first_value(
runner,
["official_rating", "or"]
),
"Performance Rating": first_value(
runner, ["performance_rating"]
),
"Speed Rating": first_value(
runner, ["speed_rating"]
),
"Weight": first_value(
runner, ["weight", "lbs"]
),
"Draw": first_value(
runner, ["draw"]
),
"Number": first_value(
runner, ["number", "cloth_number"]
),
"Form": first_value(
runner, ["form"]
),
"Status": first_value(
runner, ["status", "non_runner"]
)
})
if extracted:
races.append({
"Race ID": first_value(
context, ["race_id", "id"]
),
"Course": first_value(
context, ["course", "course_name"]
),
"Time": first_value(
context,
["race_time", "off_time", "time"]
),
"Date": first_value(
context, ["race_date", "date"]
),
"Race Name": context.get("race_name"),
"Race Type": first_value(
context, ["race_type", "type"]
),
"Distance": first_value(
context, ["distance", "distance_f"]
),
"Going": context.get("going"),
"Class": context.get("class"),
"Prize": context.get("prize"),
"Runners": extracted
})
return
for value in obj.values():
if isinstance(value, (dict, list)):
walk(value, context)
walk(payload.get("data", payload))
return races

=====================================================
NUMERIC DATA
=====================================================
def number(value):
if value is None:
return None
try:
value = str(value).replace(",", "").strip()
if value in ["", "-", "N/A", "None"]:
return None
result = float(value)
if np.isfinite(result):
return result
except (ValueError, TypeError):
pass
return None

def non_runner(status):
if status is None:
return False
if isinstance(status, bool):
return status
return str(status).strip().lower() in [
"nr", "non-runner", "non runner",
"nonrunner", "withdrawn", "scratched",
"true"
]

=====================================================
FORM ANALYSIS
=====================================================
def form_analysis(form):
if form is None:
return None, 0
text = str(form).strip()
# Extract actual finishing positions.
# Ignore letters, dashes and other symbols.
digits = re.findall(r"\d+", text)
if not digits:
return None, 0
positions = []
for digit in digits[-5:]:
position = int(digit)
if position > 0:
positions.append(position)
if not positions:
return None, 0
# Recent form is read right-to-left.
# Newest result receives the greatest weight.
weights = list(range(1, len(positions) + 1))
points = []
for position in positions:
if position == 1:
points.append(10)
elif position == 2:
points.append(8)
elif position == 3:
points.append(7)
elif position == 4:
points.append(6)
elif position == 5:
points.append(5)
elif position == 6:
points.append(4)
elif position == 7:
points.append(3)
elif position == 8:
points.append(2)
else:
points.append(1)
weighted_score = sum(
p * w for p, w in zip(points, weights)
) / sum(weights)
return weighted_score, len(positions)

=====================================================
HISTORICAL DATA
=====================================================
st.divider()
st.header("Historical performance database")
st.write(
"Optional: upload historical race results to improve "
"horse-specific performance analysis."
)
st.caption(
"Expected columns: Horse, Position, Runners. "
"Optional columns: Date, Course, Distance, Going, "
"Race Type, Official Rating."
)
history_file = st.file_uploader(
"Upload historical results CSV",
type=["csv"]
)
history_df = None
if history_file is not None:
try:
history_df = pd.read_csv(history_file)
required = ["Horse", "Position", "Runners"]
if all(c in history_df.columns for c in required):
history_df["Position"] = pd.to_numeric(
history_df["Position"],
errors="coerce"
)
history_df["Runners"] = pd.to_numeric(
history_df["Runners"],
errors="coerce"
)
st.success(
f"Historical database loaded: "
f"{len(history_df)} records."
)
else:
st.error(
"CSV missing required columns: "
"Horse, Position, Runners."
)
history_df = None
except Exception as e:
st.error(f"Could not read historical CSV: {e}")
history_df = None
=====================================================
HISTORICAL HORSE STATISTICS
=====================================================
def horse_history(horse_name):
if history_df is None:
return None
if not all(
c in history_df.columns
for c in ["Horse", "Position", "Runners"]
):
return None
matches = history_df[
history_df["Horse"].astype(str).str.strip().str.lower()
== str(horse_name).strip().lower()
].copy()
matches = matches.dropna(
subset=["Position", "Runners"]
)
matches = matches[
(matches["Position"] >= 1)
& (matches["Runners"] >= 1)
& (matches["Position"] <= matches["Runners"])
]
if len(matches) < 3:
return None
runs = len(matches)
wins = int(
(matches["Position"] == 1).sum()
)
places = int(
(matches["Position"] <= 3).sum()
)
win_rate = wins / runs * 100
place_rate = places / runs * 100
return {
"Runs": runs,
"Wins": wins,
"Places": places,
"Win Rate": win_rate,
"Place Rate": place_rate
}

=====================================================
API CONNECTION
=====================================================
st.divider()
st.header("Live racecards")
today = datetime.now(
ZoneInfo("Europe/London")
).date()
st.write(
f"Today: {today.strftime('%d %B %Y')}"
)
race_day = st.radio(
"Select racecards",
["Today", "Tomorrow"],
horizontal=True
)
if st.button(
"LOAD RACE CARDS",
type="primary",
use_container_width=True
):
try:
username = st.secrets["RACING_API_USERNAME"]
password = st.secrets["RACING_API_PASSWORD"]
response = requests.get(
"https://api.theracingapi.com/v1/racecards/free",
params={"day": race_day.lower()},
auth=(username, password),
timeout=30
)
response.raise_for_status()
st.session_state["racecard_data"] = response.json()
st.session_state["racecard_day"] = race_day
st.success("Racecards successfully downloaded.")
except KeyError:
st.error("API credentials missing.")
except requests.exceptions.RequestException as e:
st.error(f"API connection error: {e}")
except ValueError:
st.error("Invalid API response.")

=====================================================
STATISTICAL SCORING
=====================================================
def calculate_race_scores(runners):
active = [
r for r in runners
if not non_runner(r["Status"])
]
rating_values = [
number(r["Official Rating"])
for r in active
]
performance_values = [
number(r["Performance Rating"])
for r in active
]
speed_values = [
number(r["Speed Rating"])
for r in active
]
def normalise(values):
available = [
v for v in values if v is not None
]
if not available:
return [None] * len(values)
low = min(available)
high = max(available)
if high == low:
return [
50 if v is not None else None
for v in values
]
return [
(
(v - low) / (high - low) * 100
if v is not None else None
)
for v in values
]
rating_scores = normalise(rating_values)
performance_scores = normalise(performance_values)
speed_scores = normalise(speed_values)
results = []
for i, runner in enumerate(active):
form_score, form_count = form_analysis(
runner["Form"]
)
historical = horse_history(runner["Horse"])
# The model only uses components with evidence.
# No automatic bonus for missing fields.
components = []
if rating_scores[i] is not None:
components.append((
"Official rating",
rating_scores[i],
rating_weight
))
if performance_scores[i] is not None:
components.append((
"Performance rating",
performance_scores[i],
20
))
if speed_scores[i] is not None:
components.append((
"Speed rating",
speed_scores[i],
20
))
if form_score is not None and form_weight > 0:
components.append((
"Recent form",
form_score * 10,
form_weight
))
if historical is not None:
components.append((
"Historical win rate",
historical["Win Rate"],
30
))
total_weight = sum(
component[2] for component in components
)
if total_weight > 0:
score = sum(
value * weight
for _, value, weight in components
) / total_weight
else:
score = None
explanations = [
name for name, _, _ in components
]
results.append({
"Horse": runner["Horse"],
"Official Rating": runner["Official Rating"],
"Performance Rating": runner["Performance Rating"],
"Speed Rating": runner["Speed Rating"],
"Form": runner["Form"],
"Form Score": (
round(form_score * 10, 1)
if form_score is not None else None
),
"Historical Runs": (
historical["Runs"]
if historical else None
),
"Historical Win %": (
round(historical["Win Rate"], 1)
if historical else None
),
"Historical Place %": (
round(historical["Place Rate"], 1)
if historical else None
),
"Statistical Score": (
round(score, 1)
if score is not None else None
),
"Evidence Used": ", ".join(explanations),
"Data Coverage": (
f"{len(components)} components"
),
"Jockey": runner["Jockey"],
"Trainer": runner["Trainer"],
"Age": runner["Age"],
"Weight": runner["Weight"],
"Draw": runner["Draw"],
"Status": runner["Status"]
})
results.sort(
key=lambda x: (
x["Statistical Score"]
if x["Statistical Score"] is not None
else -1
),
reverse=True
)
for rank, result in enumerate(results, start=1):
result["Predicted Rank"] = (
rank if result["Statistical Score"] is not None
else None
)
return results

=====================================================
MAIN DASHBOARD
=====================================================
if "racecard_data" in st.session_state:
races = extract_races(
st.session_state["racecard_data"]
)
st.divider()
st.header("Race analysis dashboard")
if not races:
st.warning("No racecards found.")
else:
total_runners = sum(
len(r["Runners"]) for r in races
)
c1, c2, c3 = st.columns(3)
c1.metric("Races", len(races))
c2.metric("Total runners", total_runners)
c3.metric(
"Historical database",
"Loaded" if history_df is not None else "Not loaded"
)
all_predictions = []
for index, race in enumerate(races):
title = (
f"{race['Time'] or 'Unknown'} | "
f"{race['Course'] or 'Unknown course'} | "
f"{race['Race Name'] or 'Race'}"
)
predictions = calculate_race_scores(
race["Runners"]
)
for prediction in predictions:
record = {
"Race ID": race["Race ID"],
"Course": race["Course"],
"Time": race["Time"],
"Date": race["Date"],
"Race Name": race["Race Name"],
"Race Type": race["Race Type"],
"Distance": race["Distance"],
"Going": race["Going"]
}
record.update(prediction)
all_predictions.append(record)
with st.expander(
title,
expanded=(index == 0)
):
a, b, c = st.columns(3)
a.metric(
"Distance",
race["Distance"] or "Unknown"
)
b.metric(
"Going",
race["Going"] or "Unknown"
)
c.metric(
"Runners",
len(predictions)
)
st.subheader("Predicted ranking")
if predictions and any(
p["Statistical Score"] is not None
for p in predictions
):
for prediction in predictions:
score = prediction["Statistical Score"]
if score is None:
continue
rank = prediction["Predicted Rank"]
st.write(
f"{rank}. "
f"{prediction['Horse']}"
)
st.progress(
max(0.0, min(1.0, score / 100))
)
st.caption(
f"Statistical score: {score}/100"
)
st.caption(
f"Evidence: {prediction['Evidence Used']}"
)
else:
st.warning(
"Insufficient numerical evidence "
"to rank this race."
)
st.subheader("Full runner analysis")
display = pd.DataFrame(predictions)
st.dataframe(
display,
use_container_width=True,
hide_index=True
)
st.caption(
"Scores are relative race-ranking scores, "
"not probabilities of winning."
)
# =================================================
# OVERALL RANKINGS
# =================================================
st.divider()
st.header("Top statistical performers")
final_df = pd.DataFrame(all_predictions)
if not final_df.empty:
ranked = final_df.dropna(
subset=["Statistical Score"]
).sort_values(
"Statistical Score",
ascending=False
)
st.dataframe(
ranked[
[
"Course",
"Time",
"Horse",
"Statistical Score",
"Predicted Rank",
"Official Rating",
"Form",
"Historical Win %",
"Evidence Used"
]
].head(25),
use_container_width=True,
hide_index=True
)
# =================================================
# DATA AUDIT
# =================================================
st.divider()
st.header("Data quality audit")
fields = [
"Official Rating",
"Performance Rating",
"Speed Rating",
"Form",
"Age",
"Weight",
"Draw",
"Jockey",
"Trainer"
]
audit = []
for field in fields:
available = sum(
1 for race in races
for runner in race["Runners"]
if runner.get(field) is not None
and str(runner[field]).strip() != ""
)
audit.append({
"Field": field,
"Available": available,
"Missing": total_runners - available,
"Coverage %": round(
available / total_runners * 100, 1
) if total_runners else 0
})
audit_df = pd.DataFrame(audit)
st.dataframe(
audit_df,
use_container_width=True,
hide_index=True
)
# =================================================
# DOWNLOAD
# =================================================
st.divider()
st.header("Export EdgeFinder analysis")
st.download_button(
"Download all race predictions CSV",
final_df.to_csv(index=False).encode("utf-8"),
"edgefinder_predictions.csv",
"text/csv",
use_container_width=True
)
st.download_button(
"Download data audit CSV",
audit_df.to_csv(index=False).encode("utf-8"),
"edgefinder_data_audit.csv",
"text/csv",
use_container_width=True
)
# =================================================
# MODEL DISCLAIMER
# =================================================
st.divider()
st.info(
"EdgeFinder V3 produces race-relative statistical "
"rankings using available numerical evidence. "
"Historical statistics are only included when a "
"valid historical CSV is supplied. Rankings have "
"not yet been calibrated as winning probabilities."
)
with st.expander("Inspect original API JSON"):
st.json(st.session_state["racecard_data"])

=====================================================
FOOTER
=====================================================
st.divider()
st.caption(
"EDGEFINDER RACING V3 | Statistical prediction platform"
)

Sent from Outlook for iOS

From: Callum Steele <cal_23@hotmail.co.uk>
Sent: Wednesday, 23 December 2026 12:34:25
To: Callum Steele <calsteele16@icloud.com>
Subject: Re:
response = requests.get( "https://api.theracingapi.com/v1/racecards/free", params={"day": race_day.lower()}, auth=(username, password), timeout=30 )
