import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="TransferFee AI — Football Valuation", page_icon="⚽", layout="centered")
st.title("⚽ Transfer Fee Estimator")
st.caption("Estimate realistic transfer fees across Europe's top five leagues using recent match performance, European pedigree, and club market context.")

@st.cache_resource
def load_bundle():
    return joblib.load("transfer_value_model_v1.joblib")

@st.cache_data
def load_data():
    clubs_top5 = pd.read_csv("clubs_top5.csv")
    players = pd.read_csv("player_stats.csv")
    ref_date = pd.to_datetime(players["ref_date"].iloc[0])
    return clubs_top5, players, ref_date

bundle = load_bundle()
clubs_top5, players, ref_date = load_data()

club_names = clubs_top5["name"].tolist()
club_lookup = clubs_top5.set_index("name")
player_labels = players["label"].tolist()
player_lookup = players.set_index("label")

player_choice = st.selectbox("Player", player_labels)
buying_club = st.selectbox("Buying club", club_names)

if st.button("Estimate Transfer Fee", type="primary", use_container_width=True):
    p = player_lookup.loc[player_choice]
    if isinstance(p, pd.DataFrame):
        p = p.iloc[0]

    from_id = int(p["current_club_id"])
    from_lg = str(p["current_club_domestic_competition_id"])
    to_id = int(club_lookup.loc[buying_club, "club_id"])
    to_lg = str(club_lookup.loc[buying_club, "domestic_competition_id"])

    if to_id == from_id:
        st.warning(f"{p['name']} already plays for **{buying_club}**. Please select a different buying club.")
        st.stop()

    age = float(p["age"])
    games_365 = int(p["games_365"])
    minutes_365 = int(p["minutes_365"])
    goals_365 = int(p["goals_365"])
    assists_365 = int(p["assists_365"])
    yellow_365 = int(p["yellow_cards_365"])
    red_365 = int(p["red_cards_365"])

    minutes_730 = int(p["minutes_730"])
    goals_730 = int(p["goals_730"])
    assists_730 = int(p["assists_730"])
    cl_minutes_730 = int(p["cl_minutes_730"])
    el_minutes_730 = int(p["el_minutes_730"])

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
        "transfer_year": int(p["ref_year"]),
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

    st.success(f"### Estimated Transfer Fee: **€{fee_m:.2f}M**")
    st.caption(f"Historical median error: ±€3.30M  •  Data updated through {ref_date.strftime('%b %Y')}")

    st.divider()
    st.subheader("Player Snapshot")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Age", f"{age:.1f}")
    c2.metric("Position", p["position"])
    c3.metric("Goals (12m)", goals_365)
    c4.metric("Assists (12m)", assists_365)

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Minutes (12m)", f"{minutes_365:,}")
    c6.metric("Minutes (24m)", f"{minutes_730:,}")
    c7.metric("UCL Mins (24m)", f"{cl_minutes_730:,}")
    c8.metric("Nationality", p["country_of_citizenship"])

st.divider()
st.caption("Dataset through June 28, 2026  •  Valuations are powered by historical top-5 league transfers and pre-transfer performance data. Actual fees may vary due to contract length, release clauses, and club negotiations.")
