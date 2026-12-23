import streamlit as st
import pandas as pd
import numpy as np
import requests
import hashlib
import json
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo

# ==================================================
# 1. PAGE SETUP
# ==================================================

st.set_page_config(
 page_title="EdgeFinder Racing",
 page_icon="🏇",
 layout="wide"
)

st.title("🏇 EdgeFinder Racing")
st.caption(
 "UK & Ireland | Flat | All Weather | National Hunt | "
 "Forward Predictions"
)

st.warning(
 "Research prototype. Predictions are experimental and "
 "have not yet been statistically calibrated."
)

# ==================================================
# 2. MODEL SETTINGS
# ==================================================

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

 st.divider()

 st.caption("EdgeFinder Racing V1.1")
 st.caption("No automatic betting.")

# ==================================================
# 3. MODEL FEATURES
# ==================================================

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

REQUIRED = [
 "race_id",
 "race_date",
 "course",
 "race_time",
 "race_type",
 "horse"
]


# ==================================================
# 4. HELPER FUNCTIONS
# ==================================================

def pick(data, keys, default=None):

    for key in keys:
        value = data.get(key)

        if value is not None and value != "":
            return value

    return default
def decimal_odds(value):

 if isinstance(value, dict):
 value = pick(
 value,
 ["decimal", "decimal_odds", "price", "odds"]
 )

 if value is None:
 return np.nan

 try:
 return float(value)

 except (ValueError, TypeError):
 pass

 try:
 if "/" in str(value):
 numerator, denominator = str(value).split("/")
 return 1 + float(numerator) / float(denominator)
 except (ValueError, ZeroDivisionError):
 pass

 return np.nan


# ==================================================
# 5. EXTRACT RUNNERS FROM API
# ==================================================

def extract_runners(payload):

 output = []

 race_fields = [
 "race_id",
 "id",
 "course",
 "course_name",
 "race_time",
 "off_time",
 "time",
 "race_name",
 "date",
 "race_date",
 "distance",
 "going",
 "race_type",
 "type"
 ]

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

 for key in race_fields:
 if obj.get(key) is not None:
 context[key] = obj[key]

 runners = obj.get("runners")

 if isinstance(runners, list):

 for runner in runners:

 if not isinstance(runner, dict):
 continue

 horse = pick(
 runner,
 [
 "horse_name",
 "horse",
 "runner_name",
 "name"
 ]
 )

 if isinstance(horse, dict):
 horse = pick(
 horse,
 ["name", "horse_name"]
 )

 if not horse:
 continue

 odds = decimal_odds(
 pick(
 runner,
 [
 "odds_decimal",
 "decimal_odds",
 "odds",
 "price",
 "best_odds"
 ]
 )
 )

 record = {
 "race_id": pick(
 context,
 ["race_id", "id"],
 f"{context.get('course', 'Race')}_"
 f"{context.get('race_time', 'Unknown')}"
 ),

 "race_date": pick(
 context,
 ["race_date", "date"]
 ),

 "course": pick(
 context,
 ["course", "course_name"]
 ),

 "race_time": pick(
 context,
 ["race_time", "off_time", "time"]
 ),

 "race_type": pick(
 context,
 ["race_type", "type"],
 "Unknown"
 ),

 "horse": horse,

 "odds_decimal": odds,

 "official_rating": pick(
 runner,
 ["official_rating", "or"]
 ),

 "speed_rating": pick(
 runner,
 ["speed_rating", "speed"]
 ),

 "recent_form_score": pick(
 runner,
 ["recent_form_score"]
 ),

 "course_distance_score": pick(
 runner,
 ["course_distance_score"]
 ),

 "going_score": pick(
 runner,
 ["going_score"]
 ),

 "pace_score": pick(
 runner,
 ["pace_score"]
 ),

 "trainer_14d_sr": pick(
 runner,
 ["trainer_14d_sr"]
 ),

 "jockey_14d_sr": pick(
 runner,
 ["jockey_14d_sr"]
 ),

 "places": pick(
 runner,
 ["places", "ew_places"]
 ),

 "place_fraction": pick(
 runner,
 ["place_fraction", "ew_fraction"]
 ),

 "raw_data": json.dumps(
 runner,
 default=str
 )
 }

 output.append(record)

 for key, value in obj.items():

 if key == "runners":
 continue

 if isinstance(value, (dict, list)):
 walk(value, context)

 root = payload.get("data", payload)

 walk(root)

 return pd.DataFrame(output)


# ==================================================
# 6. PREPARE DATA
# ==================================================

def prepare(df):

 df = df.copy()

 missing = [
 col for col in REQUIRED
 if col not in df.columns
 ]

 if missing:
 raise ValueError(
 "Missing columns: " + ", ".join(missing)
 )

 if "odds_decimal" not in df.columns:
 df["odds_decimal"] = np.nan

 df["odds_decimal"] = pd.to_numeric(
 df["odds_decimal"],
 errors="coerce"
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

 df["race_id"] = df["race_id"].astype(str)
 df["horse"] = df["horse"].astype(str)

 df["race_type"] = (
 df["race_type"]
 .astype(str)
 .str.lower()
 .str.strip()
 )

 return df


# ==================================================
# 7. PREDICTION ENGINE
# ==================================================

def softmax(values):

 values = np.asarray(values, dtype=float)

 values = values - np.max(values)

 exp_values = np.exp(values)

 return exp_values / exp_values.sum()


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
 1 / len(group)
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
 "Experimental ratings model"
 )

 return group


# ==================================================
# 8. FINISHING POSITION SIMULATIONS
# ==================================================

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


# ==================================================
# 9. RUN COMPLETE MODEL
# ==================================================

def run_model(raw):

 df = prepare(raw)

 outputs = []

 for race_id, group in df.groupby(
 "race_id",
 sort=False
 ):

 if len(group) < 2:
 continue

 scored = score_group(group)

 seed = int(
 hashlib.sha256(
 str(race_id).encode()
 ).hexdigest()[:8],
 16
 )

 scored = simulate_positions(
 scored,
 simulations,
 seed
 )

 outputs.append(scored)

 if not outputs:
 raise ValueError(
 "No races containing at least two runners."
 )

 result = pd.concat(
 outputs,
 ignore_index=True
 )

 result["fair_decimal_odds"] = (
 1 / result["win_probability"]
 )

 result["market_implied_pct"] = np.where(
 result["odds_decimal"] > 1,
 100 / result["odds_decimal"],
 np.nan
 )

 result["win_ev_pct"] = np.where(
 result["odds_decimal"] > 1,
 (
 result["win_probability"]
 * result["odds_decimal"] - 1
 ) * 100,
 np.nan
 )

 result["each_way_ev_pct"] = np.nan

 for index, row in result.iterrows():

 places = row["places"]
 fraction = row["place_fraction"]
 odds = row["odds_decimal"]

 if (
 pd.isna(places)
 or pd.isna(fraction)
 or pd.isna(odds)
 or odds <= 1
 or not (0 < fraction <= 1)
 ):
 continue

 k = int(places)

 place_col = f"top_{k}_probability"

 if place_col not in result.columns:
 continue

 p_win = row["win_probability"]

 p_place = row[place_col]

 place_odds = (
 1 + (odds - 1) * fraction
 )

 win_ev = (
 p_win * odds - 1
 ) * 0.5

 place_ev = (
 p_place * place_odds - 1
 ) * 0.5

 result.loc[
 index,
 "each_way_ev_pct"
 ] = (
 win_ev + place_ev
 ) * 100

 return result


# ==================================================
# 10. LIVE RACE CARD CONNECTION
# ==================================================

st.header("1. Live racecards")

today = datetime.now(
 ZoneInfo("Europe/London")
).date()

selected_date = st.date_input(
 "Select racing date",
 value=date(2026, 12, 26),
 min_value=today,
 max_value=today + timedelta(days=7)
)

st.caption(
 "Future dates beyond tomorrow require the Pro API endpoint."
)

if st.button(
 "Load racecards",
 type="primary",
 use_container_width=True
):

 try:

 username = st.secrets[
 "RACING_API_USERNAME"
 ]

 password = st.secrets[
 "RACING_API_PASSWORD"
 ]

 if selected_date <= today + timedelta(days=1):

 endpoint = (
 "https://api.theracingapi.com/"
 "v1/racecards/free"
 )

 day_value = (
 "today"
 if selected_date == today
 else "tomorrow"
 )

 params = {
 "day": day_value,
 "region_codes": ["gb", "ire"]
 }

 else:

 endpoint = (
 "https://api.theracingapi.com/"
 "v1/racecards/pro"
 )

 params = {
 "date": selected_date.isoformat(),
 "region_codes": ["gb", "ire"]
 }

 with st.spinner(
 "Connecting to The Racing API..."
 ):

 response = requests.get(
 endpoint,
 params=params,
 auth=(username, password),
 timeout=30
 )

 if response.status_code == 401:

 st.error(
 "Authentication failed. Check your API credentials "
 "and subscription."
 )

 st.stop()

 if response.status_code == 403:

 st.error(
 "Your subscription does not have access to this "
 "racecard endpoint. Future racecards require Pro access."
 )

 st.stop()

 if response.status_code == 404:

 st.warning(
 "No racecards were found for this date."
 )

 st.stop()

 if response.status_code == 429:

 st.error(
 "API rate limit reached. Please wait before retrying."
 )

 st.stop()

 response.raise_for_status()

 payload = response.json()

 api_df = extract_runners(payload)

 if api_df.empty:

 st.warning(
 "The API responded but no runners were recognised. "
 "Inspect the raw response below."
 )

 else:

 st.session_state["api_payload"] = payload

 st.session_state["api_df"] = api_df

 st.session_state["api_date"] = selected_date

 st.success(
 f"Retrieved {len(api_df)} runners across "
 f"{api_df['race_id'].nunique()} races."
 )

 except KeyError:

 st.error(
 "Missing RACING_API_USERNAME or "
 "RACING_API_PASSWORD in Streamlit Secrets."
 )

 except requests.exceptions.HTTPError as e:

 st.error(f"API HTTP error: {e}")

 except requests.exceptions.RequestException as e:

 st.error(f"API connection failed: {e}")

 except ValueError as e:

 st.error(f"Invalid API response: {e}")


# ==================================================
# 11. DISPLAY LIVE RACE CARDS
# ==================================================

if "api_df" in st.session_state:

 api_df = st.session_state["api_df"]

 st.subheader(
 f"Racecards: {st.session_state['api_date']}"
 )

 st.dataframe(
 api_df.drop(
 columns=["raw_data"],
 errors="ignore"
 ),
 use_container_width=True,
 hide_index=True
 )

 st.download_button(
 "Download racecards CSV",
 api_df.drop(
 columns=["raw_data"],
 errors="ignore"
 ).to_csv(index=False).encode("utf-8"),
 "edgefinder_racecards.csv",
 "text/csv"
 )

 with st.expander("Inspect original API response"):

 st.json(
 st.session_state["api_payload"]
 )


# ==================================================
# 12. MANUAL DATA IMPORT
# ==================================================

st.divider()

st.header("2. Additional ratings import")

st.write(
 "You can upload a runner-level CSV containing additional "
 "ratings. This is useful when you have more detailed "
 "performance data than the basic API feed provides."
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
 "Download CSV template",
 template.to_csv(index=False).encode("utf-8"),
 "edgefinder_template.csv",
 "text/csv"
)

uploaded = st.file_uploader(
 "Upload additional ratings CSV (optional)",
 type=["csv"]
)


# ==================================================
# 13. SELECT PREDICTION SOURCE
# ==================================================

source = st.radio(
 "Prediction data source",
 [
 "Live API racecards",
 "Uploaded CSV"
 ],
 horizontal=True
)

raw_data = None

if source == "Live API racecards":

 if "api_df" in st.session_state:

 raw_data = st.session_state["api_df"].copy()

 raw_data = raw_data.drop(
 columns=["raw_data"],
 errors="ignore"
 )

 else:

 st.info(
 "Load live racecards above before running predictions."
 )

else:

 if uploaded is not None:

 try:

 raw_data = pd.read_csv(uploaded)

 except Exception as e:

 st.error(f"CSV error: {e}")


# ==================================================
# 14. RUN PREDICTIONS
# ==================================================

st.divider()

st.header("3. Prediction engine")

if raw_data is not None:

 if st.button(
 "Run EdgeFinder predictions",
 type="primary",
 use_container_width=True
 ):

 try:

 with st.spinner(
 "Analysing runners and simulating finishing positions..."
 ):

 result = run_model(raw_data)

 st.session_state["predictions"] = result

 st.success(
 f"Predictions generated for "
 f"{result['race_id'].nunique()} races."
 )

 except Exception as e:

 st.error(
 f"Prediction error: {e}"
 )


# ==================================================
# 15. RACE ANALYSIS
# ==================================================

if "predictions" in st.session_state:

 result = st.session_state["predictions"]

 st.header("4. Race analysis")

 races = result[
 ["race_id", "course", "race_time", "race_type"]
 ].drop_duplicates()

 races = races.reset_index(drop=True)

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

 race["Rank"] = range(1, len(race) + 1)

 display = pd.DataFrame({
 "Rank": race["Rank"],
 "Horse": race["horse"],

 "Model win %": (
 race["win_probability"] * 100
 ).round(1),

 "Fair odds": (
 race["fair_decimal_odds"]
 ).round(2),

 "Bookmaker odds": (
 race["odds_decimal"]
 ).round(2),

 "Market implied %": (
 race["market_implied_pct"]
 ).round(1),

 "Win EV %": (
 race["win_ev_pct"]
 ).round(1),

 "Top 2 %": (
 race["top_2_probability"] * 100
 ).round(1) if "top_2_probability" in race else np.nan,

 "Top 3 %": (
 race["top_3_probability"] * 100
 ).round(1) if "top_3_probability" in race else np.nan,

 "Top 4 %": (
 race["top_4_probability"] * 100
 ).round(1) if "top_4_probability" in race else np.nan,

 "Each-way EV %": (
 race["each_way_ev_pct"]
 ).round(1)
 })

 st.dataframe(
 display,
 use_container_width=True,
 hide_index=True
 )

 winner = race.iloc[0]

 st.subheader("Model selection")

 st.metric(
 "Highest-rated runner",
 winner["horse"],
 f"{winner['win_probability'] * 100:.1f}% win probability"
 )

 c1, c2, c3 = st.columns(3)

 c1.metric(
 "Runners",
 len(race)
 )

 c2.metric(
 "Available bookmaker prices",
 int(race["odds_decimal"].notna().sum())
 )

 c3.metric(
 "Usable model features",
 len([
 col for col in FEATURES
 if race[col].notna().sum() >= 2
 ])
 )

 st.caption(
 "The model selection is not automatically a betting "
 "recommendation. Missing ratings can result in equal "
 "probabilities. Simulated positions are experimental."
 )


# ==================================================
# 16. ALL PREDICTIONS
# ==================================================

if "predictions" in st.session_state:

 result = st.session_state["predictions"]

 st.header("5. All race predictions")

 all_predictions = result.sort_values(
 ["race_time", "win_probability"],
 ascending=[True, False]
 )

 st.dataframe(
 all_predictions[
 [
 "race_id",
 "course",
 "race_time",
 "horse",
 "win_probability",
 "fair_decimal_odds",
 "odds_decimal",
 "win_ev_pct",
 "data_quality"
 ]
 ],
 use_container_width=True,
 hide_index=True
 )

 st.download_button(
 "Download all predictions CSV",
 result.to_csv(index=False).encode("utf-8"),
 "edgefinder_predictions.csv",
 "text/csv"
 )


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
 "EdgeFinder Racing V1.1 | Forward-looking research tool | "
 "Experimental probability model | No automated betting"
)

