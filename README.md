# EdgeFinder Racing V1

A free-first Streamlit prototype for UK and Irish Flat and National Hunt racing.

## What V1 does
- Imports one-row-per-runner racecard CSVs.
- Calculates a transparent, within-race baseline rating.
- Converts ratings to uncalibrated win probabilities.
- Simulates finishing orders using a Plackett-Luce approach to estimate top-2, top-3 etc.
- Compares model probabilities with bookmaker decimal odds supplied in the CSV.
- Calculates illustrative win EV and each-way EV where place terms are supplied.
- Exports predictions and provides a preliminary Brier score when results are included.

## Important limitations
- No live bookmaker odds or live racecard feed is connected.
- Probabilities are not empirically calibrated and are not validated betting edges.
- The current weights are initial engineering defaults, not learned coefficients.
- Historical evaluation must use chronological train/test splits and only pre-race information.
- Do not use the prototype to stake real money.

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free
1. Create a GitHub repository and upload `app.py` and `requirements.txt`.
2. Sign in to Streamlit Community Cloud.
3. Create an app from the repository, selecting `app.py`.
4. Keep credentials out of source code if data connectors are added later.

## CSV schema
Required: `race_id,race_date,course,race_time,race_type,horse,odds_decimal`

Recommended features:
`official_rating,speed_rating,recent_form_score,course_distance_score,going_score,pace_score,trainer_14d_sr,jockey_14d_sr`

Optional:
`days_since_run,weight_lbs,places,place_fraction,finishing_position`

`race_type` examples: `flat`, `all-weather`, `hurdle`, `chase`, `nhf`.

For each-way terms, `places=3` and `place_fraction=0.2` represents 3 places at 1/5 odds.
