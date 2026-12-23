import streamlit as st
import requests
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta

st.set_page_config(
 page_title="EdgeFinder Racing V2",
 page_icon="🏇",
 layout="wide"
)

st.title("🏇 EdgeFinder Racing V2")
st.caption("Statistical Horse Racing Prediction Engine")

st.info(
 "EdgeFinder ranks horses using performance ratings, "
 "speed ratings, official ratings and recent form. "
 "Bookmaker odds are deliberately excluded."
)

API_URL = "https://api.theracingapi.com/v1/racecards/free"


def get_credentials():
    try:
        username = st.secrets["RACING_API_USERNAME"]
        password = st.secrets["RACING_API_PASSWORD"]
        return username, password
    except Exception:
        return None, None


def safe_number(value):
 try:
 if value is None:
 return np.nan

 if isinstance(value, str):
 value = value.strip()

 if value == "" or value.lower() in [
 "none", "null", "n/a", "-"
 ]:
 return np.nan

 return float(value)

 except (ValueError, TypeError):
 return np.nan


def calculate_form(form):
 if not isinstance(form, str):
 return np.nan

 scores = []

 for character in form:
 if character.isdigit():
 position = int(character)

 if position == 0:
 continue

 scores.append(max(0, 11 - position))

 elif character.upper() == "P":
 scores.append(1)

 elif character.upper() == "F":
 scores.append(0)

 elif character.upper() == "U":
 scores.append(0)

 if not scores:
 return np.nan

 recent_scores = scores[-5:]

 return sum(recent_scores) / len(recent_scores)


def normalise_column(series):
 values = pd.to_numeric(series, errors="coerce")

 if values.notna().sum() == 0:
 return pd.Series(50.0, index=series.index)

 minimum = values.min()
 maximum = values.max()

 if maximum == minimum:
 return pd.Series(50.0, index=series.index)

 return ((values - minimum) / (maximum - minimum)) * 100


def get_racecards(day_value):

 username, password = get_credentials()

 if not username or not password:
 st.error(
 "Racing API credentials missing. "
 "Check your Streamlit secrets."
 )
 return []

 try:
 response = requests.get(
 API_URL,
 auth=(username, password),
 params={"day": day_value},
 timeout=30
 )

 response.raise_for_status()

 data = response.json()

 if isinstance(data, list):
 return data

 if isinstance(data, dict):
 return (
 data.get("racecards")
 or data.get("races")
 or []
 )

 return []

 except requests.exceptions.HTTPError:
 st.error(
 f"Racing API returned HTTP {response.status_code}."
 )
 return []

 except requests.exceptions.RequestException as error:
 st.error(f"API connection failed: {error}")
 return []

 except ValueError:
 st.error("The API returned an invalid response.")
 return []


def extract_runners(races):

 records = []

 for race in races:

 runners = (
 race.get("runners")
 or race.get("horses")
 or []
 )

 for horse in runners:

 records.append({

 "Course": race.get("course", ""),

 "Time": race.get("off_time")
 or race.get("time", ""),

 "Date": race.get("date", ""),

 "Race": race.get("race_name")
 or race.get("name", ""),

 "Race Type": race.get("type", ""),

 "Distance": race.get("distance", ""),

 "Going": race.get("going", ""),

 "Class": race.get("class", ""),

 "Horse": horse.get("horse")
 or horse.get("name", ""),

 "Horse ID": horse.get("horse_id", ""),

 "Jockey": horse.get("jockey", ""),

 "Trainer": horse.get("trainer", ""),

 "Age": safe_number(horse.get("age")),

 "Official Rating": safe_number(
 horse.get("ofr")
 or horse.get("official_rating")
 ),

 "Performance Rating": safe_number(
 horse.get("performance_rating")
 or horse.get("pr")
 ),

 "Speed Rating": safe_number(
 horse.get("speed_rating")
 or horse.get("sr")
 ),

 "Weight": horse.get("weight", ""),

 "Draw": safe_number(horse.get("draw")),

 "Number": horse.get("number", ""),

 "Form": horse.get("form", ""),

 "Status": horse.get("status", "")

 })

 return records


def predict_race(race_df):

 df = race_df.copy()

 df["Form Score"] = df["Form"].apply(calculate_form)

 rating_columns = [
 "Official Rating",
 "Performance Rating",
 "Speed Rating",
 "Form Score"
 ]

 available_columns = [
 column for column in rating_columns
 if df[column].notna().any()
 ]

 if not available_columns:
 df["EdgeFinder Score"] = np.nan
 df["Prediction"] = "Insufficient data"
 return df

 weights = {
 "Official Rating": 0.25,
 "Performance Rating": 0.30,
 "Speed Rating": 0.30,
 "Form Score": 0.15
 }

 total_weight = sum(
 weights[column] for column in available_columns
 )

 df["EdgeFinder Score"] = 0.0

 for column in available_columns:

 normalised = normalise_column(df[column])

 weight = weights[column] / total_weight

 df["EdgeFinder Score"] += normalised * weight

 df["EdgeFinder Score"] = df["EdgeFinder Score"].round(2)

 df = df.sort_values(
 "EdgeFinder Score",
 ascending=False
 ).reset_index(drop=True)

 df["Rank"] = range(1, len(df) + 1)

 df["Prediction"] = df["Rank"].apply(
 lambda rank:
 "Top statistical selection" if rank == 1
 else "Main challenger" if rank == 2
 else "Secondary contender" if rank == 3
 else "Other"
 )

 return df


st.sidebar.header("Racecard Selection")

race_day = st.sidebar.radio(
 "Select racecard",
 ["Today", "Tomorrow"]
)

day_value = race_day.lower()

st.sidebar.write("Prediction model: V2")
st.sidebar.write("Odds weighting: Disabled")

if st.button("Load Racecards", type="primary"):

 with st.spinner("Connecting to Racing API..."):

 races = get_racecards(day_value)

 if not races:

 st.warning("No racecards were returned.")

 else:

 records = extract_runners(races)

 if not records:

 st.warning("Racecards found but no runners returned.")

 else:

 df = pd.DataFrame(records)

 df["Status"] = df["Status"].fillna("").astype(str)

 non_runners = df["Status"].str.lower().isin([
 "non-runner",
 "non runner",
 "nr",
 "withdrawn"
 ])

 df = df[~non_runners].copy()

 st.session_state["race_data"] = df

 st.success(
 f"Successfully loaded {len(races)} races "
 f"and {len(df)} active runners."
 )


if "race_data" in st.session_state:

 df = st.session_state["race_data"].copy()

 st.divider()

 st.subheader("Racecard Overview")

 col1, col2, col3 = st.columns(3)

 col1.metric(
 "Total runners",
 len(df)
 )

 col2.metric(
 "Courses",
 df["Course"].nunique()
 )

 col3.metric(
 "Races",
 df.groupby(["Course", "Time"], dropna=False).ngroups
 )

 courses = sorted(
 df["Course"].dropna().astype(str).unique()
 )

 selected_course = st.selectbox(
 "Select racecourse",
 courses
 )

 course_df = df[
 df["Course"].astype(str) == selected_course
 ].copy()

 race_options = sorted(
 course_df["Time"].dropna().astype(str).unique()
 )

 selected_time = st.selectbox(
 "Select race time",
 race_options
 )

 race_df = course_df[
 course_df["Time"].astype(str) == selected_time
 ].copy()

 st.divider()

 st.subheader(
 f"EdgeFinder Prediction: {selected_course} {selected_time}"
 )

 predicted = predict_race(race_df)

 if predicted["EdgeFinder Score"].notna().any():

 winner = predicted.iloc[0]

 st.success(
 f"Top statistical selection: {winner['Horse']} "
 f"with an EdgeFinder score of "
 f"{winner['EdgeFinder Score']}"
 )

 display_columns = [
 "Rank",
 "Horse",
 "Jockey",
 "Trainer",
 "Age",
 "Official Rating",
 "Performance Rating",
 "Speed Rating",
 "Form",
 "Form Score",
 "EdgeFinder Score",
 "Prediction"
 ]

 display_columns = [
 column for column in display_columns
 if column in predicted.columns
 ]

 st.dataframe(
 predicted[display_columns],
 use_container_width=True,
 hide_index=True
 )

 else:

 st.warning(
 "Not enough rating information to produce "
 "a statistical ranking for this race."
 )

 st.divider()

 st.subheader("Full Racecard Data")

 st.dataframe(
 race_df,
 use_container_width=True,
 hide_index=True
 )

 csv = predicted.to_csv(index=False).encode("utf-8")

 st.download_button(
 label="Download Race Prediction CSV",
 data=csv,
 file_name="edgefinder_predictions.csv",
 mime="text/csv"
 )

 st.caption(
 "EdgeFinder scores are relative rankings within each race. "
 "They are not verified win probabilities. "
 "Missing ratings are excluded and remaining factors "
 "are reweighted."
 )

else:

 st.info("Select Load Racecards to begin.")
