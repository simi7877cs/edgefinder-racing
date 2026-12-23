import streamlit as st
import requests
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="EdgeFinder Racing V2",
    page_icon="🏇",
    layout="wide"
)

st.title("🏇 EdgeFinder Racing V2")
st.caption("Pure statistical horse racing prediction engine")

API_URL = "https://api.theracingapi.com/v1/racecards/free"


def get_credentials():
    username = st.secrets.get("RACING_API_USERNAME")
    password = st.secrets.get("RACING_API_PASSWORD")
    return username, password


def load_racecards(day):
    username, password = get_credentials()

    if not username or not password:
        st.error("Racing API credentials are missing.")
        return []

    try:
        response = requests.get(
            API_URL,
            auth=(username, password),
            params={"day": day},
            timeout=30
        )

        response.raise_for_status()
        data = response.json()

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            return data.get("racecards", data.get("races", []))

        return []

    except requests.exceptions.RequestException as error:
        st.error(f"API connection failed: {error}")
        return []

    except ValueError:
        st.error("Invalid API response.")
        return []


def safe_number(value):
    try:
        if value is None or value == "":
            return np.nan
        return float(value)
    except (ValueError, TypeError):
        return np.nan


def calculate_form(form):
    if not isinstance(form, str):
        return np.nan

    scores = []

    for character in form[-5:]:
        if character.isdigit():
            position = int(character)
            if position > 0:
                scores.append(max(0, 11 - position))
        elif character.upper() == "P":
            scores.append(1)
        elif character.upper() in ["F", "U"]:
            scores.append(0)

    if len(scores) == 0:
        return np.nan

    return sum(scores) / len(scores)


def extract_runners(races):
    records = []

    for race in races:
        runners = race.get("runners", [])

        for horse in runners:
            records.append({
                "Course": race.get("course", ""),
                "Time": race.get("off_time", race.get("time", "")),
                "Date": race.get("date", ""),
                "Race": race.get("race_name", ""),
                "Race Type": race.get("type", ""),
                "Distance": race.get("distance", ""),
                "Going": race.get("going", ""),
                "Horse": horse.get("horse", horse.get("name", "")),
                "Jockey": horse.get("jockey", ""),
                "Trainer": horse.get("trainer", ""),
                "Age": safe_number(horse.get("age")),
                "Official Rating": safe_number(horse.get("ofr")),
                "Performance Rating": safe_number(horse.get("performance_rating")),
                "Speed Rating": safe_number(horse.get("speed_rating")),
                "Weight": horse.get("weight", ""),
                "Draw": safe_number(horse.get("draw")),
                "Form": horse.get("form", ""),
                "Status": horse.get("status", "")
            })

    return pd.DataFrame(records)


def normalise(series):
    values = pd.to_numeric(series, errors="coerce")

    if values.notna().sum() == 0:
        return pd.Series(50.0, index=series.index)

    minimum = values.min()
    maximum = values.max()

    if minimum == maximum:
        return pd.Series(50.0, index=series.index)

    return ((values - minimum) / (maximum - minimum)) * 100


def predict_race(race):
    df = race.copy()

    df["Form Score"] = df["Form"].apply(calculate_form)

    weights = {
        "Official Rating": 0.25,
        "Performance Rating": 0.30,
        "Speed Rating": 0.30,
        "Form Score": 0.15
    }

    available = [
        column for column in weights
        if df[column].notna().any()
    ]

    if not available:
        df["EdgeFinder Score"] = np.nan
        return df

    total_weight = sum(weights[column] for column in available)

    df["EdgeFinder Score"] = 0.0

    for column in available:
        score = normalise(df[column])
        df["EdgeFinder Score"] += score * (
            weights[column] / total_weight
        )

    df["EdgeFinder Score"] = df["EdgeFinder Score"].round(2)

    df = df.sort_values(
        "EdgeFinder Score",
        ascending=False
    ).reset_index(drop=True)

    df["Rank"] = range(1, len(df) + 1)

    df["Prediction"] = df["Rank"].apply(
        lambda rank: "Top Selection" if rank == 1
        else "Main Challenger" if rank == 2
        else "Contender" if rank == 3
        else "Other"
    )

    return df


st.sidebar.header("Race Selection")

race_day = st.sidebar.radio(
    "Select racecard",
    ["Today", "Tomorrow"]
)

if st.button("Load Racecards", type="primary"):
    day = race_day.lower()

    with st.spinner("Loading racecards..."):
        races = load_racecards(day)

    if races:
        race_data = extract_runners(races)

        if not race_data.empty:
            race_data["Status"] = race_data["Status"].fillna("").astype(str)

            race_data = race_data[
                ~race_data["Status"].str.lower().isin(
                    ["nr", "non-runner", "non runner", "withdrawn"]
                )
            ].copy()

            st.session_state["race_data"] = race_data

            st.success(
                f"Loaded {len(races)} races and "
                f"{len(race_data)} active runners."
            )
        else:
            st.warning("No runners were returned.")
    else:
        st.warning("No racecards available for this selection.")


if "race_data" in st.session_state:
    df = st.session_state["race_data"].copy()

    st.divider()
    st.subheader("Racecard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Runners", len(df))
    col2.metric("Racecourses", df["Course"].nunique())
    col3.metric("Races", df.groupby(["Course", "Time"]).ngroups)

    courses = sorted(df["Course"].dropna().unique().tolist())

    selected_course = st.selectbox(
        "Select racecourse",
        courses
    )

    course_data = df[df["Course"] == selected_course].copy()

    times = sorted(course_data["Time"].dropna().unique().tolist())

    selected_time = st.selectbox(
        "Select race",
        times
    )

    selected_race = course_data[
        course_data["Time"] == selected_time
    ].copy()

    st.divider()
    st.subheader("Statistical Predictions")

    predictions = predict_race(selected_race)

    if predictions["EdgeFinder Score"].notna().any():
        winner = predictions.iloc[0]

        st.success(
            f"Top selection: {winner['Horse']} "
            f"({winner['EdgeFinder Score']} points)"
        )

        columns = [
            "Rank",
            "Horse",
            "Jockey",
            "Trainer",
            "Official Rating",
            "Performance Rating",
            "Speed Rating",
            "Form",
            "EdgeFinder Score",
            "Prediction"
        ]

        st.dataframe(
            predictions[columns],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("Insufficient rating data to rank this race.")

    st.divider()
    st.subheader("Complete Racecard")

    st.dataframe(
        selected_race,
        use_container_width=True,
        hide_index=True
    )

    csv = predictions.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Predictions",
        csv,
        "edgefinder_predictions.csv",
        "text/csv"
    )

    st.caption(
        "Scores are relative rankings within each race, "
        "not verified win probabilities. Missing data is "
        "excluded and remaining factors are reweighted."
    )

else:
    st.info("Load racecards to start EdgeFinder Racing.")
