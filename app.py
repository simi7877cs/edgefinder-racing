import streamlit as st
import pandas as pd
import numpy as np
import requests
import hashlib
import json
from datetime import datetime
from zoneinfo import ZoneInfo

# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------

st.set_page_config(
 page_title="EdgeFinder Racing",
 page_icon="🏇",
 layout="wide"
)

st.title("🏇 EdgeFinder Racing")
st.caption("UK & Ireland | Flat | All-weather | National Hunt")

st.warning(
 "V1 is a research prototype. Probabilities are not calibrated "
 "and must not be treated as proven betting edges."
)

# --------------------------------------------------
# MODEL SETTINGS
# --------------------------------------------------

with st.sidebar:
 st.header("Model settings")

 temperature = st.slider(
 "Probability spread",
 0.5, 2.5, 1.0, 0.1
 )

 simulations = st.select_slider(
 "Finishing-order simulations",
 options=[1000, 2500, 5000, 10000],
 value=5000
 )

 st.caption("No bets are placed automatically.")

# --------------------------------------------------
# RACING API CONNECTION
# --------------------------------------------------

st.header("1. Live racing data")

today = datetime.now(
 ZoneInfo("Europe/London")
).date()

api_day = st.radio(
 "Select racecards",
 ["Today", "Tomorrow"],
    horizontal=True
)

if st.button("Load racecards", type="primary"):
 try:
 username = st.secrets["RACING_API_USERNAME"]
 password = st.secrets["RACING_API_PASSWORD"]

 day_value = (
 "today" if api_day == "Today" else "tomorrow"
 )

 response = requests.get(
 "https://api.theracingapi.com/v1/racecards/free",
 params={"day": day_value},
 auth=(username, password),
 timeout=30
 )

 response.raise_for_status()
 payload = response.json()

 st.session_state["api_payload"] = payload
 st.success("Racecard request completed.")

 except requests.exceptions.HTTPError as e:
 st.error(f"API HTTP error: {e}")

 except requests.exceptions.RequestException as e:
 st.error(f"API connection failed: {e}")

 except KeyError:
 st.error("API credentials missing from Streamlit Secrets.")

 except ValueError:
 st.error("API returned invalid JSON.")
 params={"day": day_value},
 auth=(username, password),
 timeout=30
 )

 if response.status_code == 401:
 st.error(
 "Authentication failed. Check your Streamlit Secrets."
 )
 st.stop()

 if response.status_code == 403:
 st.error(
 "Your account does not have access to this endpoint."
 )
 st.stop()

 response.raise_for_status()
 payload = response.json()

 st.session_state["api_payload"] = payload

 st.success("Racecard request completed.")

 except KeyError:
 st.error(
 "Missing RACING_API_USERNAME or RACING_API_PASSWORD "
 "in Streamlit Secrets."
 )

 except requests.exceptions.RequestException as e:
 st.error(f"API connection failed: {e}")

 except ValueError:
 st.error("The API returned invalid JSON.")

# --------------------------------------------------
# EXTRACT RACES AND RUNNERS
# --------------------------------------------------

def extract_runners(payload):

 output = []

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

 useful_fields = [
 "race_id", "course", "course_name",
 "race_time", "off_time", "time",
 "race_name", "date", "distance",
 "going", "race_type", "type"
 ]

 for key in useful_fields:
 if key in obj and obj[key] is not None:
 context[key] = obj[key]

 runners = obj.get("runners")

 if isinstance(runners, list):

 for runner in runners:

 if not isinstance(runner, dict):
 continue

 horse = (
 runner.get("horse_name")
 or runner.get("horse")
 or runner.get("runner_name")
 or runner.get("name")
 )

 if isinstance(horse, dict):
 horse = (
 horse.get("name")
 or horse.get("horse_name")
 )

 output.append({
 "Race ID": context.get("race_id"),
 "Date": context.get("date"),
 "Course": (
 context.get("course")
 or context.get("course_name")
 ),
 "Time": (
 context.get("race_time")
 or context.get("off_time")
 or context.get("time")
 ),
 "Race": context.get("race_name"),
 "Type": (
 context.get("race_type")
 or context.get("type")
 ),
 "Distance": context.get("distance"),
 "Going": context.get("going"),
 "Horse": horse,
 "Runner data": json.dumps(
 runner, default=str
 )
 })

 return

 for value in obj.values():
 if isinstance(value, (dict, list)):
 walk(value, context)

 root = payload.get("data", payload)
 walk(root)

 return pd.DataFrame(output)


if "api_payload" in st.session_state:

 api_df = extract_runners(
 st.session_state["api_payload"]
 )

 if api_df.empty:

 st.warning(
 "The API responded, but the runner structure "
 "was not recognised. Inspect the raw response below."
 )

 else:

 st.success(
 f"Retrieved {len(api_df)} runner records "
 f"across {api_df['Race ID'].nunique()} races."
 )

 st.dataframe(
 api_df.drop(columns=["Runner data"]),
 use_container_width=True,
 hide_index=True
 )

 st.download_button(
 "Download API racecards CSV",
 api_df.drop(columns=["Runner data"]).to_csv(
 index=False
 ).encode("utf-8"),
 "edgefinder_api_racecards.csv",
 "text/csv"
 )

 with st.expander("Inspect original API response"):
 st.json(st.session_state["api_payload"])

# --------------------------------------------------
# MODEL FEATURES
# --------------------------------------------------

REQUIRED = [
 "race_id",
 "race_date",
 "course",
 "race_time",
 "race_type",
 "horse",
 "odds_decimal"
]

FEATURES = {
 "official_rating": 0.15,
 "speed_rating": 0.20,
 "recent_form_score": 0.20,
 "course_distance_score": 0.12,
 "going_score": 0.10,
 "pace_score": 0.15,
 "trainer_14d_sr": 0.04,
 "jockey_14d_sr": 0.04
}


def softmax(values):

 values = np.asarray(values, dtype=float)

 values = values - np.max(values)

 exp_values = np.exp(values)

 return exp_values / exp_values.sum()


def prepare(df):

 missing = [
 col for col in REQUIRED
 if col not in df.columns
 ]

 if missing:
 raise ValueError(
 "Missing columns: " + ", ".join(missing)
 )

 df = df.copy()

 df["odds_decimal"] = pd.to_numeric(
 df["odds_decimal"],
 errors="coerce"
 )

 if (
 df["odds_decimal"].isna().any()
 or (df["odds_decimal"] <= 1).any()
 ):
 raise ValueError(
 "All runners need valid decimal odds greater than 1."
 )

 for col in FEATURES:

 if col not in df.columns:
 df[col] = np.nan

 df[col] = pd.to_numeric(
 df[col],
 errors="coerce"
 )

 for col in ["places", "place_fraction"]:

 if col not in df.columns:
 df[col] = np.nan

 df[col] = pd.to_numeric(
 df[col],
 errors="coerce"
 )

 df["race_type"] = (
 df["race_type"]
 .astype(str)
 .str.lower()
 .str.strip()
 )

 return df


def score_group(group):

 group = group.copy()

 score = np.zeros(len(group))
 used = []

 for col, weight in FEATURES.items():

 values = group[col].astype(float)

 if values.notna().sum() < 2:
 continue

 filled = values.fillna(values.median())

 sd = filled.std(ddof=0)

 if not np.isfinite(sd) or sd == 0:
 continue

 z = (
 (filled - filled.mean()) / sd
 ).clip(-2.5, 2.5)

 score += z.to_numpy() * weight

 used.append(col)

 if not used:

 group["model_score"] = 0.0

 group["win_probability"] = (
 1.0 / len(group)
 )

 group["data_quality"] = (
 "Insufficient ratings - equal probabilities"
 )

 else:

 group["model_score"] = score

 group["win_probability"] = softmax(
 score / temperature
 )

 group["data_quality"] = (
 "Hand-weighted baseline - uncalibrated"
 )

 return group


def simulate_positions(group, n_sims, seed):

 group = group.copy()

 rng = np.random.default_rng(seed)

 strengths = group[
 "win_probability"
 ].to_numpy(dtype=float)

 n = len(group)

 counts = np.zeros((n, n), dtype=int)

 for _ in range(n_sims):

 remaining = np.arange(n)

 weights = strengths.copy()

 for rank in range(n):

 probabilities = weights[remaining]

 probabilities = (
 probabilities / probabilities.sum()
 )

 chosen = rng.choice(
 remaining,
 p=probabilities
 )

 counts[chosen, rank] += 1

 remaining = remaining[
 remaining != chosen
 ]

 for k in range(1, min(n, 5) + 1):

 group[f"top_{k}_probability"] = (
 counts[:, :k].sum(axis=1) / n_sims
 )

 return group


# --------------------------------------------------
# CSV RACE CARD IMPORT
# --------------------------------------------------

st.header("2. Prediction engine")

st.write(
 "Upload a runner-level racecard CSV containing "
 "bookmaker odds and available performance ratings."
)

template = pd.DataFrame([{
 "race_id": "EXAMPLE_1300",
 "race_date": "2026-12-26",
 "course": "Example course",
 "race_time": "13:00",
 "race_type": "chase",
 "horse": "Example Runner",
 "odds_decimal": 5.0,
 "official_rating": 120,
 "speed_rating": 85,
 "recent_form_score": 7,
 "course_distance_score": 7,
 "going_score": 6,
 "pace_score": 8,
 "trainer_14d_sr": 0.15,
 "jockey_14d_sr": 0.12,
 "places": 3,
 "place_fraction": 0.2
}])

st.download_button(
 "Download racecard template",
 template.to_csv(index=False).encode("utf-8"),
 "edgefinder_template.csv",
 "text/csv"
)

uploaded = st.file_uploader(
 "Upload your racecard CSV",
 type=["csv"]
)

if uploaded:

 try:

 raw = pd.read_csv(uploaded)

 df = prepare(raw)

 st.success(
 f"Loaded {len(df)} runners "
 f"across {df['race_id'].nunique()} races."
 )

 outputs = []

 for race_id, group in df.groupby(
 "race_id",
 sort=False
 ):

 scored = score_group(group)

 stable_seed = int(
 hashlib.sha256(
 str(race_id).encode()
 ).hexdigest()[:8],
 16
 )

 scored = simulate_positions(
 scored,
 simulations,
 stable_seed
 )

 outputs.append(scored)

 result = pd.concat(
 outputs,
 ignore_index=True
 )

 result["fair_decimal_odds"] = (
 1 / result["win_probability"]
 )

 result["win_ev_pct"] = (
 result["win_probability"]
 * result["odds_decimal"] - 1
 ) * 100

 result["market_implied_pct"] = (
 100 / result["odds_decimal"]
 )

 ew_values = []

 for _, row in result.iterrows():

 places = row["places"]
 fraction = row["place_fraction"]

 if (
 pd.isna(places)
 or pd.isna(fraction)
 or not (0 < fraction <= 1)
 ):
 ew_values.append(np.nan)
 continue

 k = int(places)

 place_col = f"top_{k}_probability"

 if place_col not in result.columns:
 ew_values.append(np.nan)
 continue

 p_win = row["win_probability"]

 p_place = row[place_col]

 odds = row["odds_decimal"]

 place_odds = (
 1 + (odds - 1) * fraction
 )

 win_ev = (
 p_win * odds - 1
 ) * 0.5

 place_ev = (
 p_place * place_odds - 1
 ) * 0.5

 ew_values.append(
 (win_ev + place_ev) * 100
 )

 result["each_way_ev_pct"] = ew_values

 # ------------------------------------------
 # DISPLAY SELECTED RACE
 # ------------------------------------------

 st.header("3. Race analysis")

 races = result[
 ["race_id", "course", "race_time", "race_type"]
 ].drop_duplicates()

 choices = races.apply(
 lambda r: (
 f"{r['race_time']} | {r['course']} | "
 f"{r['race_type']} | {r['race_id']}"
 ),
 axis=1
 ).tolist()

 selected = st.selectbox(
 "Choose a race",
 choices
 )

 race_id = races.iloc[
 choices.index(selected)
 ]["race_id"]

 race = result[
 result["race_id"] == race_id
 ].copy()

 race = race.sort_values(
 "win_probability",
 ascending=False
 )

 display = pd.DataFrame({
 "Horse": race["horse"],
 "Model win %": (
 race["win_probability"] * 100
 ).round(1),
 "Fair odds": race[
 "fair_decimal_odds"
 ].round(2),
 "Bookmaker odds": race[
 "odds_decimal"
 ].round(2),
 "Market implied %": race[
 "market_implied_pct"
 ].round(1),
 "Win EV %": race[
 "win_ev_pct"
 ].round(1),
 "Top 2 %": (
 race["top_2_probability"] * 100
 ).round(1),
 "Each-way EV %": race[
 "each_way_ev_pct"
 ].round(1)
 })

 st.dataframe(
 display,
 use_container_width=True,
 hide_index=True
 )

 st.caption(
 "Positive EV is not proof of an edge. "
 "Probabilities remain uncalibrated."
 )

 st.header("4. Model checks")

 c1, c2, c3 = st.columns(3)

 c1.metric("Runners", len(race))

 c2.metric(
 "Top-rated runner",
 race.iloc[0]["horse"]
 )

 c3.metric(
 "Usable feature count",
 len([
 col for col in FEATURES
 if race[col].notna().sum() >= 2
 ])
 )

 st.header("5. Export predictions")

 st.download_button(
 "Download all predictions",
 result.to_csv(index=False).encode("utf-8"),
 "edgefinder_predictions.csv",
 "text/csv"
 )

 except Exception as e:

 st.error(f"Prediction error: {e}")

else:

 st.info(
 "Upload a runner-level CSV to generate predictions."
 )

st.divider()

st.caption(
 "EdgeFinder Racing V1 | Forward-looking research tool | "
 "No automated betting | No proven profitability claim"
)
