
import streamlit as st
import pandas as pd
import numpy as np
import requests
from io import BytesIO

st.set_page_config(page_title="EdgeFinder Racing", page_icon="🏇", layout="wide")
st.title("🏇 EdgeFinder Racing")
st.caption("V1 prototype · UK & Ireland · Flat and National Hunt · Bookmaker odds")

st.warning(
    "Prototype only: this version uses a transparent, hand-weighted baseline score. "
    "Its probabilities are NOT yet empirically calibrated and must not be treated as proven betting edges. "
    "No live odds are fetched. Upload a racecard CSV with captured bookmaker prices."
)

with st.sidebar:
    st.header("Model settings")
    temperature = st.slider("Probability spread", 0.5, 2.5, 1.0, 0.1,
                            help="Lower values concentrate probability on top-rated runners. This is a display/model parameter, not fitted calibration.")
    simulations = st.select_slider("Finishing-order simulations", options=[1000, 2500, 5000, 10000], value=5000)
    st.caption("V1 does not place bets or connect to bookmaker accounts.")
st.subheader("🏇 Live Racing Data")

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

today = datetime.now(ZoneInfo("Europe/London")).date()

date_choice = st.radio(
    "Which racing would you like to analyse?",
    ["Today", "Tomorrow", "Choose date"],
    horizontal=True
)

if date_choice == "Today":
    race_date = today

elif date_choice == "Tomorrow":
    race_date = today + timedelta(days=1)

else:
    race_date = st.date_input(
        "Select racing date",
        value=today,
        min_value=today
    )

st.info(f"Showing racing for {race_date.strftime('%d %B %Y')}")

if st.button("Load Racing Data"):
    try:
        api_key = st.secrets["HORSE_RACING_API_KEY"]

        url = (
            "https://api.horseracingapi.co.uk/v1/racecards/"
            f"{race_date.isoformat()}"
        )

        response = requests.get(
            url,
            headers={"X-API-Key": api_key},
            timeout=20
        )

        response.raise_for_status()
        data = response.json()

        meetings = data.get("data", [])

        if not isinstance(meetings, list):
            st.error("Unexpected API response format.")

        elif not meetings:
            st.warning("No race meetings returned for this date.")

        else:
            st.success(
                f"Successfully retrieved {len(meetings)} race meetings."
            )

            rows = []

            for meeting in meetings:
                for race in meeting.get("races", []):
                    rows.append({
                        "Course": meeting.get("course"),
                        "Time": race.get("time"),
                        "Race": race.get("name"),
                        "Type": race.get("run_type"),
                        "Distance": race.get("distance"),
                        "Going": race.get("going"),
                        "Runners": race.get("runners"),
                        "Race ID": race.get("race_id")
                    })

            if rows:
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning("No races found in the returned meetings.")

   except requests.exceptions.HTTPError as e:
    st.error(
        f"API request failed: HTTP {e.response.status_code}"
    )

    try:
        error_data = e.response.json()

        safe_error = {
            "error": error_data.get("error"),
            "code": error_data.get("code"),
            "message": error_data.get("message")
        }

        st.json(safe_error)

    except (ValueError, AttributeError):
        st.warning("No structured API error details available.")

    except requests.exceptions.RequestException:
        st.error("Could not connect to the racing data provider.")

    except KeyError:
        st.error("API key not found in Streamlit Secrets.")

    except ValueError:
        st.error("The API did not return valid JSON.")
st.subheader("1. Import a racecard")
st.write("Upload a CSV containing one row per runner. A sample template is available below.")
template = pd.DataFrame([{
    "race_id":"EXAMPLE_2026-12-23_1300_ABC","race_date":"2026-12-23","course":"Example course",
    "race_time":"13:00","race_type":"flat","horse":"Example Runner 1","odds_decimal":4.0,
    "official_rating":82,"speed_rating":78,"recent_form_score":7,"course_distance_score":6,
    "going_score":7,"pace_score":6,"trainer_14d_sr":0.15,"jockey_14d_sr":0.12,
    "days_since_run":21,"weight_lbs":130,"places":3,"place_fraction":0.2,
    "finishing_position":""
}])
csv_bytes = template.to_csv(index=False).encode("utf-8")
st.download_button("Download CSV template", csv_bytes, "edgefinder_racecard_template.csv", "text/csv")
uploaded = st.file_uploader("Upload racecard CSV", type=["csv"])

REQUIRED = ["race_id","race_date","course","race_time","race_type","horse","odds_decimal"]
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
LOWER_BETTER = {"days_since_run"} # reserved for later feature engineering

def softmax(x):
    x = np.asarray(x, dtype=float)
    x = x - np.nanmax(x)
    e = np.exp(x)
    return e / e.sum()

def prepare(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df = df.copy()
    df["odds_decimal"] = pd.to_numeric(df["odds_decimal"], errors="coerce")
    if df["odds_decimal"].isna().any() or (df["odds_decimal"] <= 1).any():
        raise ValueError("Every runner needs valid decimal bookmaker odds greater than 1.0.")
    for col in FEATURES:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["places","place_fraction"]:
        if col not in df.columns: df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["race_type"] = df["race_type"].astype(str).str.lower().str.strip()
    valid_types = {"flat","all-weather","aw","hurdle","chase","nhf","national-hunt-flat","jumps"}
    bad = sorted(set(df["race_type"]) - valid_types)
    if bad:
        raise ValueError("Unrecognised race_type values: " + ", ".join(bad))
    return df

def score_group(g):
    g = g.copy()
    # Within-race robust standardisation. Missing features contribute zero (field average).
    score = np.zeros(len(g), dtype=float)
    used = []
    for col, weight in FEATURES.items():
        vals = g[col].astype(float)
        if vals.notna().sum() < 2:
            continue
        med = vals.median()
        filled = vals.fillna(med)
        sd = filled.std(ddof=0)
        if not np.isfinite(sd) or sd == 0:
            continue
        z = ((filled - filled.mean()) / sd).clip(-2.5, 2.5)
        score += z.to_numpy() * weight
        used.append(col)
    # If no usable form/rating data, do not disguise equal chances as a model edge.
    if not used:
        g["model_score"] = 0.0
        g["win_probability"] = 1.0 / len(g)
        g["data_quality"] = "Insufficient ratings — equal-probability fallback"
    else:
        g["model_score"] = score
        probs = softmax(score / temperature)
        g["win_probability"] = probs
        g["data_quality"] = "Baseline score · uncalibrated"
    return g

def simulate_positions(g, n_sims, seed=20261223):
    rng = np.random.default_rng(seed)
    strengths = g["win_probability"].to_numpy(dtype=float)
    n = len(g)
    counts = np.zeros((n, n), dtype=int)
    # Plackett-Luce sequential sampling: pick each next finisher proportional to remaining strength.
    for _ in range(n_sims):
        remaining = np.arange(n)
        order = []
        weights = strengths.copy()
        for _rank in range(n):
            p = weights[remaining]
            p = p / p.sum()
            chosen = rng.choice(remaining, p=p)
            order.append(chosen)
            remaining = remaining[remaining != chosen]
        for rank, idx in enumerate(order):
            counts[idx, rank] += 1
    out = g.copy()
    for k in range(1, min(n, 6) + 1):
        out[f"top_{k}_probability"] = counts[:, :k].sum(axis=1) / n_sims
    return out

if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        df = prepare(raw)
        st.success(f"Loaded {len(df)} runners across {df['race_id'].nunique()} races.")
        outputs = []
        for race_id, group in df.groupby("race_id", sort=False):
            scored = score_group(group)
            scored = simulate_positions(scored, simulations, seed=abs(hash(str(race_id))) % (2**32))
            outputs.append(scored)
        result = pd.concat(outputs, ignore_index=True)
        result["fair_decimal_odds"] = 1 / result["win_probability"]
        result["win_ev_pct"] = (result["win_probability"] * result["odds_decimal"] - 1) * 100
        result["market_implied_pct"] = 100 / result["odds_decimal"]
        # Each-way calculation uses the supplied bookmaker place terms.
        if "places" not in result: result["places"] = np.nan
        if "place_fraction" not in result: result["place_fraction"] = np.nan
        ew_ev = []
        for _, row in result.iterrows():
            places = row.get("places", np.nan)
            frac = row.get("place_fraction", np.nan)
            if pd.isna(places) or pd.isna(frac) or not (0 < frac <= 1):
                ew_ev.append(np.nan); continue
            k = int(places)
            p_place = row.get(f"top_{k}_probability", np.nan)
            if pd.isna(p_place):
                ew_ev.append(np.nan); continue
            d = row["odds_decimal"]
            p_win = row["win_probability"]
            place_profit_if_placed = (d - 1) * frac
            # Total £1 EW stake: 50p win + 50p place.
            win_leg_ev = 0.5 * (p_win * (d - 1) - (1 - p_win))
            place_leg_ev = 0.5 * (p_place * place_profit_if_placed - (1 - p_place))
            ew_ev.append((win_leg_ev + place_leg_ev) * 100)
        result["each_way_ev_pct"] = ew_ev

        st.subheader("2. Race analysis")
        races = result[["race_id","course","race_time","race_type"]].drop_duplicates()
        choices = races.apply(lambda r: f"{r['race_time']} · {r['course']} · {r['race_type']} · {r['race_id']}", axis=1).tolist()
        selected = st.selectbox("Choose a race", choices)
        race_id = races.iloc[choices.index(selected)]["race_id"]
        r = result[result["race_id"] == race_id].copy().sort_values("win_probability", ascending=False)
        display = pd.DataFrame({
            "Horse": r["horse"],
            "Model win %": (r["win_probability"]*100).round(1),
            "Fair odds": r["fair_decimal_odds"].round(2),
            "Bookmaker odds": r["odds_decimal"].round(2),
            "Market implied %": r["market_implied_pct"].round(1),
            "Win EV %": r["win_ev_pct"].round(1),
            "Top 2 %": (r.get("top_2_probability", pd.Series(np.nan,index=r.index))*100).round(1),
            "Top 3 %": (r.get("top_3_probability", pd.Series(np.nan,index=r.index))*100).round(1),
            "Each-way EV %": r["each_way_ev_pct"].round(1)
        })
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.caption("EV is a mathematical expectation from the supplied odds and baseline probabilities, not evidence of a real edge. Place terms must be supplied correctly.")
        st.subheader("3. Model checks")
        c1,c2,c3 = st.columns(3)
        c1.metric("Runners", len(r))
        c2.metric("Top-rated runner", r.iloc[0]["horse"])
        c3.metric("Usable rating features", int(r.iloc[0]["data_quality"] != "Insufficient ratings — equal-probability fallback"))
        st.info("A positive EV flag is only a research lead. V1 probabilities are uncalibrated; do not stake real money based on this prototype.")
        st.subheader("4. Export predictions")
        export_cols = [c for c in result.columns if c not in []]
        st.download_button("Download all race predictions", result[export_cols].to_csv(index=False).encode("utf-8"),
                           "edgefinder_predictions.csv", "text/csv")
        st.subheader("5. Historical evaluation")
        if "finishing_position" in raw.columns and raw["finishing_position"].notna().any():
            hist = result.merge(raw[["race_id","horse","finishing_position"]], on=["race_id","horse"], how="left", suffixes=("","_actual"))
            actual_col = "finishing_position_actual" if "finishing_position_actual" in hist else "finishing_position"
            hist[actual_col] = pd.to_numeric(hist[actual_col], errors="coerce")
            settled = hist[hist[actual_col].notna()].copy()
            if len(settled):
                settled["winner"] = (settled[actual_col] == 1).astype(int)
                brier = np.mean((settled["win_probability"] - settled["winner"])**2)
                st.metric("Runner-level Brier score (lower is better)", f"{brier:.4f}")
                st.caption("This is a preliminary metric. Proper evaluation must use chronological holdouts and only features available before each race.")
            else:
                st.write("No numeric finishing positions found.")
        else:
            st.write("Add numeric finishing_position values (1 = winner) to settled race data to begin evaluation.")
    except Exception as e:
        st.error(str(e))
else:
    st.info("Upload a racecard CSV to begin. The included template shows the expected columns; its example runner is fictional.")
    st.markdown("**Required columns:** `race_id`, `race_date`, `course`, `race_time`, `race_type`, `horse`, `odds_decimal`.")
    st.markdown("**Recommended rating columns:** `official_rating`, `speed_rating`, `recent_form_score`, `course_distance_score`, `going_score`, `pace_score`, `trainer_14d_sr`, `jockey_14d_sr`.")
    st.markdown("**Optional each-way columns:** `places`, `place_fraction`. For example, 3 places at 1/5 odds means `places=3`, `place_fraction=0.2`.")
    st.markdown("**Optional results column:** `finishing_position` (1 = winner, 2 = second, etc.).")
