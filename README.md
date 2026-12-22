# ⚽ Football Transfer Value Predictor

**Live App:** [football-transfer-value-predictor-2026.streamlit.app](https://football-transfer-value-predictor-2026.streamlit.app/)

An end-to-end machine learning project that predicts **actual permanent transfer fees** across Europe's top five leagues (Premier League, La Liga, Serie A, Bundesliga, and Ligue 1) using **pure pre-transfer match stats and context** — no Transfermarkt market values used.

## Dataset & Filtering Pipeline
Source: Kaggle *Football Data from Transfermarkt* (`davidcariboo/player-scores`).

- **Raw tables:**
  - `transfers.csv` — `175,165` transfers (`17,554` with fee > 0, `96,085` free/€0, `61,526` missing)
  - `players.csv` — `50,149` players (`market_value_in_eur`, `highest_market_value_in_eur`, and current-snapshot leakage columns like `contract_expiration_date` excluded)
  - `appearances.csv` — `1,894,350` match rows (`2012-07-03` to `2026-06-28`)
  - `clubs.csv` — `796` clubs (`176` in top 5 leagues)
- **Scope filter (both clubs in top 5 leagues, paid deals only):** `3,527` transfers
  - Attack: `1,120` • Defender: `1,079` • Midfield: `1,049` • Goalkeeper: `279`
- **Cleanup (removed 161 pre-2013-07-01, 47 post-2026-06-28, 2 missing DOB, 14 fee < €100k):** **`3,304` clean transfers**
  - Includes `657` deals flagged with `has_stats_365 = 0` (mostly second-division/Championship moves into the top 5)
- **Time-based split (cutoff `2024-07-01`, no data leakage):**
  - **Train:** `2,570` transfers (`77.8%`, `2013-07-01` to `2024-02-01`)
  - **Test:** `734` transfers (`22.2%`, `2024-07-01` to `2026-02-02`)

Target was log-transformed (`log(1 + fee_m)`) during training and converted back to €M for evaluation.

## Model Progression (2024–2026 Test Set)

| Version | Model & Changes | MAE (avg miss) | Median Error | Log RMSE |
|---|---|---:|---:|---:|
| Baseline | Always predict training median (€6.30M) | €11.14M | €5.30M | 1.067 |
| v1 | Ridge (leagues + 12m stats + bio/timing) | €6.85M | €4.01M | 0.678 |
| v1 (tree) | Random Forest (300 trees, same v1 features) | €7.51M | €3.83M | 0.717 |
| v2 | Ridge (+ buying & selling club IDs) | €6.52M | €3.94M | 0.626 |
| v3 | Ridge (+ 24m stats & UCL/EL pedigree minutes) | €6.23M | €3.45M | 0.596 |
| v4 | Ridge (+ quadratic age curve `age_sq`) | €6.15M | €3.47M | 0.591 |
| v4 (tree) | HistGradientBoosting (same v4 features) | €6.67M | €3.33M | 0.623 |
| Blend 70/30 | 70% Ridge v4 / 30% HistGradientBoosting v4 | €6.08M | €3.42M | 0.584 |
| **Final (60/40)** | **60% Ridge v4 / 40% HistGradientBoosting v4** | **€6.10M** | **€3.30M** | **0.585** |
| Blend 50/50 | 50% Ridge v4 / 50% HistGradientBoosting v4 | €6.15M | €3.23M | 0.587 |
| Blend 40/60 | 40% Ridge v4 / 60% HistGradientBoosting v4 | €6.23M | €3.22M | 0.591 |

Overall improvement from baseline to final 60/40 ensemble: **-45.2% MAE**, **-37.7% median error**, and **-45.2% Log RMSE**.

## Key EDA Findings
- **Log skew:** Transfer fees range from `€0.1M` to `€222M` (median `€6.5M`, mean `€12.31M`).
- **Age curve:** Median fee rises from `€5M` at age 18 to a peak around `€8M+` at ages 21–25, then drops steeply after 27 (`~€2.5M` by 32–33).
- **Premier League effect:** Median buying fee `~€15M` (vs. `€4.5M–€5.8M` in other leagues) and median selling fee `~€11M` (vs. `€4.9M–€6.2M`).
- **Cross-league vs. same-league:** Cross-league moves had a higher median fee (`€10.0M`) than same-league moves (`€5.0M`) across all five leagues.

## Project Structure
- `eda.ipynb` — full step-by-step workflow: cleaning, EDA plots, feature engineering, model versions, and error analysis
- `app.py` — Streamlit web app (pick a player and buying club for an instant fee estimate)
- `transfer_value_model_v1.joblib` — saved 60/40 Ridge + HistGradientBoosting ensemble
- `player_stats.csv` (`3,776` active players) & `clubs_top5.csv` (`176` clubs) — compact pre-aggregated deployment files
- `requirements.txt` — Python dependencies

## Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Notes
- Raw Transfermarkt CSVs (`data/`) are excluded via `.gitignore` due to GitHub's 100 MB file limit.
- Dataset coverage: match stats through `June 28, 2026` (training/test paid top-5 transfers through `February 2, 2026`). Actual transfer fees vary due to contract length, release clauses, and club negotiations.
