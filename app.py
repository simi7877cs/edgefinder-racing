import streamlit as st
import requests
import json
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo

# ==========================================
# EDGEFINDER RACING V2
# STAGE 2 - RACE CARD EXTRACTION
# ==========================================

st.set_page_config(
    page_title="EdgeFinder Racing V2",
    page_icon="🏇",
    layout="wide"
)

st.title("🏇 EdgeFinder Racing V2")

st.caption(
    "UK & Ireland | Flat | All Weather | National Hunt"
)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("Model settings")

    st.write("API subscription: Free")

    st.write("Stage 1: API connection")
    st.write("Stage 2: Racecard extraction")

    st.divider()

    st.caption("Version 2.0.2")

# ==========================================
# RACE EXTRACTION FUNCTION
# ==========================================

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
            "race_id",
            "course",
            "course_name",
            "race_time",
            "off_time",
            "time",
            "race_name",
            "date",
            "race_date",
            "distance",
            "distance_f",
            "going",
            "race_type",
            "type",
            "class",
            "age_band",
            "prize"
        ]

        for field in fields:

            if obj.get(field) is not None:
                context[field] = obj[field]

        runners = obj.get("runners")

        if isinstance(runners, list):

            race_runners = []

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

                if not horse:
                    continue

                race_runners.append({

                    "Horse": horse,

                    "Jockey": (
                        runner.get("jockey_name")
                        or runner.get("jockey")
                    ),

                    "Trainer": (
                        runner.get("trainer_name")
                        or runner.get("trainer")
                    ),

                    "Age": runner.get("age"),

                    "Official Rating": (
                        runner.get("official_rating")
                        or runner.get("or")
                    ),

                    "Weight": (
                        runner.get("weight")
                        or runner.get("lbs")
                    ),

                    "Draw": runner.get("draw"),

                    "Number": (
                        runner.get("number")
                        or runner.get("cloth_number")
                    ),

                    "Form": runner.get("form"),

                    "Odds": (
                        runner.get("odds")
                        or runner.get("decimal_odds")
                    ),

                    "Status": (
                        runner.get("status")
                        or runner.get("non_runner")
                    )

                })

            if race_runners:

                race_record = {

                    "Race ID": (
                        context.get("race_id")
                        or context.get("id")
                    ),

                    "Course": (
                        context.get("course")
                        or context.get("course_name")
                    ),

                    "Time": (
                        context.get("race_time")
                        or context.get("off_time")
                        or context.get("time")
                    ),

                    "Date": (
                        context.get("race_date")
                        or context.get("date")
                    ),

                    "Race Name": context.get("race_name"),

                    "Race Type": (
                        context.get("race_type")
                        or context.get("type")
                    ),

                    "Distance": (
                        context.get("distance")
                        or context.get("distance_f")
                    ),

                    "Going": context.get("going"),

                    "Class": context.get("class"),

                    "Age Band": context.get("age_band"),

                    "Prize": context.get("prize"),

                    "Runners": race_runners

                }

                races.append(race_record)

            return

        for key, value in obj.items():

            if isinstance(value, (dict, list)):
                walk(value, context)

    root = payload.get("data", payload)

    walk(root)

    return races


# ==========================================
# STAGE 1 - API CONNECTION
# ==========================================

st.header("1. Live racecards")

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

        username = st.secrets[
            "RACING_API_USERNAME"
        ]

        password = st.secrets[
            "RACING_API_PASSWORD"
        ]

        response = requests.get(

            "https://eur01.safelinks.protection.outlook.com/?url=https%3A%2F%2Fapi.theracingapi.com%2Fv1%2Fracecards%2Ffree&data=05%7C02%7Ccsteele3%40anglianwater.co.uk%7C461edb87d178428c444008df60f0a20f%7Ce7ba1d022aa248d58185e3dc6bf7b86d%7C0%7C0%7C639336258783966345%7CUnknown%7CTWFpbGZsb3d8eyJFbXB0eU1hcGkiOnRydWUsIlYiOiIwLjAuMDAwMCIsIlAiOiJXaW4zMiIsIkFOIjoiTWFpbCIsIldUIjoyfQ%3D%3D%7C0%7C%7C%7C&sdata=JisQwCEcadEDG0jSF7%2FHBHYNQc9E5Lqg%2FUV1o5lKTUA%3D&reserved=0",

            params={
                "day": race_day.lower(),
                "region_codes": ["gb", "ire"]
            },

            auth=(username, password),

            timeout=30

        )

        if response.status_code == 401:

            st.error("API authentication failed.")

            st.stop()

        if response.status_code == 403:

            st.error("API access denied.")

            st.stop()

        response.raise_for_status()

        payload = response.json()

        st.session_state["racecard_data"] = payload

        st.session_state["racecard_day"] = race_day

        st.success("API connection successful.")

    except KeyError:

        st.error(
            "API credentials missing from Streamlit Secrets."
        )

    except requests.exceptions.RequestException as e:

        st.error(f"API connection error: {e}")

    except ValueError:

        st.error("Invalid API JSON response.")


# ==========================================
# STAGE 2 - EXTRACT RACE CARDS
# ==========================================

if "racecard_data" in st.session_state:

    payload = st.session_state["racecard_data"]

    st.divider()

    st.header("2. Extracted racecards")

    races = extract_races(payload)

    if not races:

        st.warning(
            "No races or runners were identified. "
            "Inspect the original JSON response below."
        )

    else:

        total_runners = sum(
            len(race["Runners"])
            for race in races
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Races found", len(races))

        col2.metric("Runners found", total_runners)

        col3.metric(
            "Race date",
            st.session_state["racecard_day"]
        )

        st.success(
            "Racecard extraction completed."
        )

        # ==================================
        # DISPLAY EACH RACE
        # ==================================

        for index, race in enumerate(races):

            course = race["Course"] or "Unknown course"

            race_time = race["Time"] or "Unknown time"

            title = (
                f"{race_time} | {course} | "
                f"{race['Race Name'] or 'Race'}"
            )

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
                    "Declared runners",
                    len(race["Runners"])
                )

                st.write(
                    f"**Race type:** {race['Race Type'] or 'Unknown'}"
                )

                st.write(
                    f"**Class:** {race['Class'] or 'Unknown'}"
                )

                st.write(
                    f"**Prize:** {race['Prize'] or 'Unknown'}"
                )

                runner_df = pd.DataFrame(
                    race["Runners"]
                )

                st.dataframe(
                    runner_df,
                    use_container_width=True,
                    hide_index=True
                )

        # ==================================
        # EXPORT ALL RUNNERS
        # ==================================

        all_runners = []

        for race in races:

            for runner in race["Runners"]:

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

                record.update(runner)

                all_runners.append(record)

        export_df = pd.DataFrame(all_runners)

        st.divider()

        st.header("3. Download racecard data")

        st.download_button(
            "Download all runners CSV",

            export_df.to_csv(index=False).encode("utf-8"),

            "edgefinder_runners.csv",

            "text/csv",

            use_container_width=True
        )

    # ==================================
    # RAW JSON
    # ==================================

    with st.expander("Inspect original API response"):

        st.json(payload)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "EdgeFinder Racing V2 | Stage 2 | "
    "Automatic racecard extraction"
)
