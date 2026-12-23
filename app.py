import streamlit as st
import requests
import json
from datetime import datetime
from zoneinfo import ZoneInfo

# ==========================================
# EDGEFINDER RACING V2
# STAGE 1 - API CONNECTION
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

st.info(
    "Stage 1: Establishing a reliable live racecard connection."
)

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.header("Model settings")

    st.write("API subscription: Free")

    st.write("Available racecards:")
    st.write("- Today")
    st.write("- Tomorrow")

    st.divider()

    st.caption("Version 2.0.0")
    st.caption("No automatic betting.")

# ==========================================
# DATE AND TIME
# ==========================================

today = datetime.now(
    ZoneInfo("Europe/London")
).date()

st.header("1. Racing data")

st.write(
    f"Today's date: {today.strftime('%d %B %Y')}"
)

race_day = st.radio(
    "Select racecards",
    ["Today", "Tomorrow"],
    horizontal=True
)

# ==========================================
# API CONNECTION
# ==========================================

API_URL = (
    "https://api.theracingapi.com/v1/racecards/free"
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

        params = {
            "day": race_day.lower(),
            "region_codes": ["gb", "ire"]
        }

        with st.spinner(
            "Connecting to The Racing API..."
        ):

            response = requests.get(
                API_URL,
                params=params,
                auth=(username, password),
                timeout=30
            )

        if response.status_code == 401:

            st.error(
                "Authentication failed. "
                "Check your API username and password."
            )

            st.stop()

        if response.status_code == 403:

            st.error(
                "Your account does not have access "
                "to this endpoint."
            )

            st.stop()

        if response.status_code == 429:

            st.error(
                "API rate limit reached. "
                "Please wait before trying again."
            )

            st.stop()

        response.raise_for_status()

        payload = response.json()

        st.session_state["racecard_data"] = payload

        st.session_state["racecard_day"] = race_day

        st.success(
            "Successfully connected to The Racing API!"
        )

    except KeyError:

        st.error(
            "API credentials missing. "
            "Check Streamlit Secrets."
        )

    except requests.exceptions.Timeout:

        st.error(
            "The API request timed out. Try again."
        )

    except requests.exceptions.RequestException as e:

        st.error(
            f"API connection failed: {e}"
        )

    except ValueError:

        st.error(
            "The API returned invalid JSON."
        )

# ==========================================
# DISPLAY RESULTS
# ==========================================

if "racecard_data" in st.session_state:

    payload = st.session_state["racecard_data"]

    st.divider()

    st.header("2. Retrieved racecards")

    st.success(
        f"Loaded {st.session_state['racecard_day']} racecards."
    )

    st.json(payload)

    # Download original API response

    json_download = json.dumps(
        payload,
        indent=4,
        default=str
    )

    st.download_button(
        label="Download original racecard data",
        data=json_download,
        file_name="edgefinder_racecards.json",
        mime="application/json",
        use_container_width=True
    )

    # Basic response information

    st.header("3. Connection checks")

    st.metric(
        "API connection",
        "Successful"
    )

    st.metric(
        "Selected day",
        st.session_state["racecard_day"]
    )

    st.caption(
        "Original API response preserved for Stage 2."
    )

else:

    st.info(
        "Select Today or Tomorrow and press "
        "LOAD RACE CARDS to begin."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "EdgeFinder Racing V2 | Stage 1 | "
    "Live API connection | Research prototype"
)
