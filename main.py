import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Transfer Value Predictor", page_icon="⚽", layout="centered")
st.title("⚽ Football Transfer Value Predictor")
st.caption("Pick a player and a buying club — stats are pulled automatically from your CSVs.")

TOP5 = ["GB1", "ES1", "IT1", "L1", "FR1"]

@st.cache_resource
def load_bundle():
    return joblib.load("transfer_value_model_v1.joblib")

@st.cache_data
def load_data():
    # Top 5 buying clubs
    clubs = pd.read_csv("data/clubs.csv")
    clubs_top5 = clubs[clubs["domestic_competition_id"].isin(TOP5)][
        ["club_id", "name", "domestic_competition_id"]
    ].sort_values("name").copy()

    # Active top 5 players (keeps the dropdown clean & fast)
    players = pd.read_csv("data/players.csv")
    players = players[
        (players["current_club_domestic_competition_id"].isin(TOP5))
        & (players["last_season"] >= 2024)
        & (players["date_of_birth"].notna())
    ].copy()
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"])
    players["label"] = players["name"] + " (" + players["current_club_name"].fillna("Unknown") + ")"
    players = players.sort_values("name")

    # Load only the columns we need from appearances (for active top 5 players)
    app = pd.read_csv(
        "data/appearances.csv",
        usecols=["player_id", "date", "competition_id", "yellow_cards", "red_cards", "goals", "assists", "minutes_played"],
    )
    app = app[app["player_id"].isin(set(players["player_id"]))].copy()
    app["date"] = pd.to_datetime(app["date"])
    ref_date = app["date"].max()

    return clubs_top5, players, app, ref_date

bundle = load_bundle()
clubs_top5, players, app, ref_date = load_data()

club_names = clubs_top5["name"].tolist()
club_lookup = clubs_top5.set_index("name")
player_labels = players["label"].tolist()
player_lookup = players.set_index("label")

# Just 2 inputs!
player_choice = st.selectbox("Select player", player_labels)
buying_club = st.selectbox("Select buying club", club_names)

if st.button("Predict Transfer Fee", type="primary", use_container_width=True):
    p = player_lookup.loc[player_choice]
    if isinstance(p, pd.DataFrame):
        p = p.iloc[0]

    pid = int(p["player_id"])
    from_id = int(p["current_club_id"])
    from_lg = str(p["current_club_domestic_competition_id"])
    to_id = int(club_lookup.loc[buying_club, "club_id"])
    to_lg = str(club_lookup.loc[buying_club, "domestic_competition_id"])

    # Exact age as of latest match date in dataset
    age = float((ref_date - p["date_of_birth"]).days / 365.25)

    # Pull this player's last 365-day & 730-day match stats automatically
    grp = app[app["player_id"] == pid]
    win_365 = grp[grp["date"] >= ref_date - pd.Timedelta(days=365)]
    win_730 = grp[grp["date"] >= ref_date - pd.Timedelta(days=730)]

    games_365 = int(len(win_365))
    minutes_365 = int(win_365["minutes_played"].sum())
    goals_365 = int(win_365["goals"].sum())
    assists_365 = int(win_365["assists"].sum())
    yellow_365 = int(win_365["yellow_cards"].sum())
    red_365 = int(win_365["red_cards"].sum())

    minutes_730 = int(win_730["minutes_played"].sum())
    goals_730 = int(win_730["goals"].sum())
    assists_730 = int(win_730["assists"].sum())
    cl_minutes_730 = int(win_730[win_730["competition_id"] == "CL"]["minutes_played"].sum())
    el_minutes_730 = int(win_730[win_730["competition_id"] == "EL"]["minutes_played"].sum())

    has_stats = int(minutes_365 > 0)
    nineties = minutes_365 / 90.0
    g90 = min(goals_365 / nineties, 1.5) if minutes_365 > 0 else 0.0
    a90 = min(assists_365 / nineties, 1.2) if minutes_365 > 0 else 0.0
    ga90 = min(g90 + a90, 2.0)

    row = pd.DataFrame([{
        "age": age,
        "age_sq": (age - 24.0) ** 2,
        "height_in_cm": p["height_in_cm"],
        "has_stats_365": has_stats,
        "games_365": games_365,
        "minutes_365": minutes_365,
        "goals_365": goals_365,
        "assists_365": assists_365,
        "yellow_cards_365": yellow_365,
        "red_cards_365": red_365,
        "goals_per_90": g90,
        "assists_per_90": a90,
        "ga_per_90": ga90,
        "yellow_per_90": (yellow_365 / nineties) if minutes_365 > 0 else 0.0,
        "red_per_90": (red_365 / nineties) if minutes_365 > 0 else 0.0,
        "mins_per_game": (minutes_365 / games_365) if games_365 > 0 else 0.0,
        "transfer_year": ref_date.year,
        "is_winter_window": 0,
        "minutes_730": minutes_730,
        "goals_730": goals_730,
        "assists_730": assists_730,
        "cl_minutes_730": cl_minutes_730,
        "el_minutes_730": el_minutes_730,
        "uefa_minutes_730": cl_minutes_730 + el_minutes_730,
        "position": p["position"],
        "sub_position": p["sub_position"],
        "foot": p["foot"],
        "from_league": from_lg,
        "to_league": to_lg,
        "country_of_citizenship": p["country_of_citizenship"],
        "from_club_id": from_id,
        "to_club_id": to_id,
    }])

    ridge_pred = bundle["ridge"].predict(row)[0]
    gb_pred = bundle["gb"].predict(row)[0]
    log_pred = bundle["w_ridge"] * ridge_pred + bundle["w_gb"] * gb_pred
    fee_m = float(np.expm1(log_pred))

    st.success(f"### Predicted Fee: **€{fee_m:.2f}M**")
    st.caption(f"Typical error (median): ±€3.30M  •  Stats as of {ref_date.date()}")

    # Show the auto-loaded stats so you can verify what the model saw
    st.divider()
    st.subheader("Auto-loaded player profile")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Age", f"{age:.1f}")
    c2.metric("Position", p["position"])
    c3.metric("Goals (1 yr)", goals_365)
    c4.metric("Assists (1 yr)", assists_365)

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Minutes (1 yr)", f"{minutes_365:,}")
    c6.metric("Minutes (2 yrs)", f"{minutes_730:,}")
    c7.metric("UCL Mins (2 yrs)", f"{cl_minutes_730:,}")
    c8.metric("Nationality", p["country_of_citizenship"])