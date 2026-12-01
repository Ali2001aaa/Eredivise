# Eredivisie Prediction System: Phase 1 (data pipeline)

Status: Phase 1 only. No models, no Streamlit pages yet.

## Run (on a machine with internet)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -v                # 15 tests
python -m scripts.run_phase1                           # downloads 2021/22 .. 2026/27, loads, validates
python -m scripts.run_phase1 --csv my_file.csv --season 2024/25   # manual CSV upload
```
Output: `data/processed/eredivisie.db`, immutable timestamped raw files in `data/raw/football_data_co_uk/`,
and a printed coverage / validation report. Every finding is in table `data_quality_log`.

## Data source investigation (checked 2026-11-14)
| Source | Eredivisie? | Seasons | Stats | Live | Licence / limits |
|---|---|---|---|---|---|
| football-data.co.uk `mmz4281/{yyyy}/N1.csv` | Yes | 1993/94 to 2026/27 (page updated 10/11/26) | FT/HT goals; shots, SoT, corners, fouls, cards listed for 2017/18 onward; odds incl. closing | No | Free; **no explicit licence found**, only a liability disclaimer. Data compiled from third parties (BBC, Flashscore, ESPN etc. per notes.txt) |
| API-Football v3 | Yes (league id to be confirmed with `/leagues`) | "several years" (confirm per season via coverage flags) | fixtures, stats, lineups, events, odds | Yes (15 s updates) | Free 100 req/day; paid tiers; check ToS for storage/redistribution |
| football-data.org | Yes (free tier) | not verified | scores/tables; detailed stats paywalled | limited | Free 10 req/min |
| StatsBomb open data | Not found in free competition list | n/a | event data | No | Non-commercial licence, attribution required |
| TheStatsAPI | Yes | back to 1998 | results, events, player stats | n/a | Paid ($50/mo), 7-day trial |

Not provided by football-data.co.uk (verified from the 2024/25 file header): possession, lineups, referee,
xG, live data. Referee/xG/attendance columns are documented in notes.txt but absent in that file.

## Design decisions / caveats
* Missing stats are stored as NULL, never 0. Coverage report counts both teams.
* Kickoff `Time` timezone is undocumented by the source; **UK time is assumed** (`config/settings.py`). Verify.
* `team_aliases.json` only contains variants actually observed; review the per-season team list for others.
* `match_status` is FINISHED/SCHEDULED only; postponements cannot be detected from this source.
* Odds columns are in the raw files but are not ingested until Phase 5.

---
# Phase 2: EDA, leak-free features, baselines
```bash
python -m unittest discover -s tests -v     # 33 tests (synthetic fixtures only)
python -m scripts.run_phase2                # needs the Phase 1 database
```
* `src/features/pre_match.py`: chronological, day-by-day builder; a match never sees its own result nor any
  same-day/later match (enforced by a rebuild-from-the-past-only test). 202 columns: rolling 5/10/20, EWM
  (half-life 5), season-to-date, venue-only (last 10), W/D/L rates, rest days, congestion, Elo, limited H2H,
  home-minus-away diffs, `n_prior` counts. Team averages are shrunk toward the league mean to date
  (k = 3 pseudo-matches), so newly promoted teams get the league prior, not an invented value.
* Limitations: league matches only (no cups/Europe), no referee/lineup/xG; Elo constants and shrinkage k are fixed, untuned.
* `src/evaluation/backtesting.py`: chronological split; seasons 2025/26 and 2026/27 are locked and raise an error
  unless `unlock_final_test=True`. Matches where either team has < 5 prior matches are excluded and counted.
* Baselines: league frequency, pooled/home-away league mean, team rolling mean, Poisson regression (sklearn),
  multinomial logistic regression; 1X2 also derived from Poisson scorelines. Evaluated on 2024/25 only.
* Reports are saved to `data/processed/reports/*.csv`; features to table `features_pre_match`.

---
# Phase 3: warm-up history, walk-forward, advanced models, calibration, market benchmark
```bash
pip install -r requirements.txt            # catboost is optional but recommended
python -m scripts.run_phase1               # now also loads warm-up seasons 2017/18-2020/21 (idempotent)
python -m unittest discover -s tests -v    # 58 tests (synthetic data)
python -m scripts.run_phase3               # walk-forward on 2023/24 + 2024/25
python -m scripts.run_phase3 --no-counts   # faster first look (skips count models)
```
* **Warm-up seasons** (`config.settings.WARMUP_SEASONS`) feed features/Elo only; training, walk-forward and splits
  refuse them (tests enforce it). Held-out seasons 2025/26 and 2026/27 stay locked.
* **Walk-forward** (`src/evaluation/walk_forward.py`): expanding window, refit every 28 days (56 for count models),
  training strictly before each block.
* **Models**: logistic regression, Poisson-GLM scorelines, Dixon-Coles (time decay, ridge, rho), HistGradientBoosting,
  optional CatBoost (outcome by default, counts via `--catboost-counts`), equal-weight blend. Counts: league mean,
  Poisson GLM, NB GLM, gradient boosting + NB; NB dispersion is fit on out-of-fold predictions; totals are modelled directly.
* **Calibration**: temperature / Platt / isotonic, fit on the earlier eval season and tested on the later one
  (`p3_calibration.csv`, `p3_reliability.png`).
* **Evidence**: paired bootstrap CIs of log-loss differences, permutation importance, and a benchmark against
  de-margined bookmaker probabilities (columns read from the raw CSVs, closing odds preferred; used only for evaluation).
* Fixed, untuned hyper-parameters (DC half-life 365 d / ridge 1.0, shrinkage k, Elo constants, GB depth 3). The
  CatBoost wrappers could not be executed in the development sandbox (plumbing is tested with sklearn boosting).

---
# Final historical test (season 2025/26): one-shot
```bash
python -m scripts.run_final_test --confirm-final-test   # first and only time models are fit
python -m scripts.run_final_test                        # later: re-prints the report from the FROZEN predictions
```
* Model choice is frozen in `config/final_selection.json`; hypotheses H1-H5 are declared in `src/evaluation/final_test.py`
  and judged mechanically (paired-bootstrap CIs), not by eye.
* Protocol: expanding walk-forward on 2025/26; each block is predicted by models refit on eligible finished matches strictly
  before it (2021/22..2024/25 plus earlier 2025/26 blocks). 2026/27 and warm-up seasons stay locked.
* Predictions are saved and a lock file (`models/final_test.lock`, with SHA-256 of the prediction files) is written BEFORE any
  metric is computed. A second fit is refused; tampering with the saved predictions is detected. Do not delete the lock.
* The frozen blend includes CatBoost, so `catboost` must be installed.
* If the script crashes before the lock exists, nothing was seen and it can be re-run.

---
# Phase 4: models in production + Streamlit interface (pages 1, 2, 5)
```bash
pip install -r requirements.txt                 # includes streamlit and plotly
python -m scripts.train_production              # trains the frozen selection on ALL data, promotes only if gates allow
streamlit run app.py
```
* **Production models** (`src/models/production.py`): the frozen selection refit on every eligible finished match (2021/22..2026/27; warm-up
  seasons only feed features). Needs `models/final_test.lock` (final test already run). Artifacts are immutable versions in
  `models/artifacts/<version>/` (`bundle.joblib`, `metadata.json`: training window, feature schema, selection hash, seed, library versions, gate results).
* **Gates** (`retrain`): a candidate is always saved as a NEW version but promoted only if (1) it still beats the league-frequency baseline on the most
  recent matches (cannot be forced) and (2) vs the champion on matches the champion never saw (>= 30) it is not significantly worse. `--force` overrides (2) only.
* **Pages**: `1_Dashboard` (season, model status, last/upcoming matches, data completeness, validated-skill table), `2_Match_Prediction` (1X2, scoreline
  heatmap, goal markets, shots/corners/fouls/cards with 80% intervals, per-quantity validation labels, uncertainty indicators, "Insufficient confidence"
  banner), `5_Model_Performance` (versions/promotion, retrain, final-test and walk-forward reports, by-season and by-team performance with sample sizes).
* Fixture features use the current state, so the match date must be after the last finished match (a past date would leak later results).
* Validation labels come from `config/reliability.json` (hand-derived from the final test; update only after a new pre-declared evaluation).
* Not yet built: pages 3 (Live), 4 (Historical Analysis), 6 (Odds), 7 (Data Management). The Streamlit pages were executed in tests only
  against a fake Streamlit (no real rendering in the dev sandbox).

## Odds sources (update)
* football-data.co.uk Pinnacle closing odds (`PSCH/D/A`) cover only part of 2025/26 (142 of 306 matches in the author's file); market-average closing
  (`AvgCH/D/A`) and Bet365 closing cover all of them. `parse_odds(source="auto")` now picks the best-covered closing triple per season; named sources are
  `pinnacle_closing`, `market_avg_closing`, `bet365_closing` (and opening variants).
* The pre-declared final-test hypothesis H3 still uses Pinnacle closing. A clearly labelled POST HOC supplement compares against market-average closing
  odds for all matches (a softer benchmark: larger margin than Pinnacle). It never changes the verdicts table.

## User-facing vs administrator view
The pages show only user-relevant content by default: predictions, plain-Russian reliability notes ("На что можно полагаться",
"Подробнее о надёжности прогноза") and a short validation summary. Technical sections (model versions and metadata, retraining,
promotion, final-test / walk-forward reports, by-season and by-team tables, data-coverage table, model-name columns) appear only with the sidebar
checkbox "Режим администратора" or `EREDIVISIE_ADMIN=1`.

---
# Phase 4b: Historical Analysis, Odds Analysis, Data Management
```bash
python -m scripts.build_history        # out-of-sample prediction history (needs the final-test lock for 2025/26 and 2026/27)
streamlit run app.py
```
* **History** (`src/evaluation/history.py`): 2023/24 and 2024/25 walk-forward (models refit before each block), 2025/26 read from the locked final-test
  predictions (SHA-256 verified, never recomputed), 2026/27 walk-forward live monitoring. Files: `data/processed/reports/history_*.csv`.
* **Historical Analysis** (page 4): filter by season, team, prediction type; predicted vs actual, errors, calibration, distributions, quality over time, sample sizes.
* **Odds Analysis** (page 6): manual decimal odds; raw and margin-free implied probabilities, edge, EV, comparable historical matches (+/-5 pp) with Wilson
  intervals and historical return at market-average closing odds. The page never recommends a bet: it lists why a gap should not be read as an advantage
  (small sample, poor local calibration, insufficient reliability, no demonstrated edge over bookmakers on the test season).
* **Data Management** (page 7): export for everyone; administrator tabs: CSV upload (preview of new / changed / unchanged matches, explicit confirmation,
  raw copy kept), refresh from football-data.co.uk, data-quality check and log export, API-key status (names only, never values), retraining.
* Not yet built: page 3 (Live Predictions: needs an API-Football key and a snapshot collector).
