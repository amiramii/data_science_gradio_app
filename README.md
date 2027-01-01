# Paris 2024: athletes, teams, schedule and medals

A Gradio dashboard for Paris 2024 Olympic data. It keeps the original athlete and team analysis (clusters, team composition, global analysis and medals) and adds the competition schedule, venue map, results explorer, timing analysis, and two supervised models: a country medal-count regressor and a participant-event medal-likelihood model.

## Run (Python 3.12+, tested on 3.13.1)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app/app.py          # open http://127.0.0.1:7860
```

All cleaned datasets, charts, metrics and model artifacts are already saved, so no training is needed to launch the app.

## Dashboard tabs

| Tab | What it shows |
|---|---|
| Overview and information | KPI cards, top countries and disciplines, and a searchable table of athletes, teams, coaches and technical officials. |
| Athlete clusters | KMeans, Agglomerative and DBSCAN comparison, PCA view, group sizes and average cluster profiles. |
| Team composition | Team size and gender charts plus team clustering profiles. |
| Competition Arena & Schedule | Venue map, interactive session Gantt timeline, preliminary-vs-final schedule comparison, descriptive timing/rest patterns and optional torch route. |
| Results Explorer | Filters for sport, NOC, participant type, medal entries only and text search; KPI strip, chart and first 500 rows. |
| Global analysis | Medal counts by country and continent. |
| Medals | Medal explorer filtered by country, sport and medal type. |
| Country Medal Predictor | Out-of-fold medal-total estimate, empirical 80% range, delegation drivers and model performance for each participating NOC. |
| Medal Likelihood | Per-entry medal probability for a selected event, baseline-vs-schedule comparison, event ranking and model inputs. |
| Models explained | Explanations of clustering settings and the two supervised models. |

### Competition Arena & Schedule details

- Venue map covers the 34 metropolitan France venues; Teahupo'o (Tahiti, French Polynesia) is noted separately and is in the 35-venue summary table.
- Interactive timeline filters by sport, venue and status; sessions are coloured by medal type.
- Preliminary-vs-final comparison includes overall and per-sport session, medal-session, day and venue differences.
- Timing and rest/progression patterns are descriptive associations, not causal effects. Post-event progression variables are not used as model predictors.
- Optional torch route: 73 rows, including 68 numbered relay stages plus milestone rows.

## Data

Existing teammate inputs remain in `data/processed/` (athletes, teams, coaches, technical officials, final schedules, venues, medal tables and medallists), with their analysis outputs in `artifacts/`. New processed datasets from notebooks 12-17:

| File | Size | Notes |
|---|---:|---|
| `medals_clean.csv` | 1,044 x 13 | Cleaned individual medal rows. |
| `nocs_clean.csv` | 224 x 5 | All NOC rows kept (206 participating, 15 historical, 3 non-participating); dashboard and Model A use the 206 participating NOCs. |
| `schedules_preliminary_clean.csv` | 2,006 x 21 | Cleaned preliminary schedule with its own schema and Paris local dates. |
| `torch_route_clean.csv` | 73 x 7 | Cleaned torch route stages and milestones. |
| `results_clean.csv` | 21,316 x 25 | Cleaned results with 24-column union, `sport`, and stage/result fields. |
| `venue_coordinates.csv` | 35 x 7 | Static documented coordinates for 35 canonical venues. |
| `venue_code_mapping.csv` | 40 x 3 | Maps 40 schedule venue codes to the 35 canonical venues. |

The existing final schedule `schedules_clean.csv` (3,887 rows) is used by the schedule tab and Model B alongside the venue lookup.

## Rebuild / retrain (optional)

Open the notebooks in order (VS Code or Jupyter) and Run All. Existing notebooks 01-11 are unchanged. The new work is in:

- `12_medals_cleaning.ipynb` - `medals_clean.csv`
- `13_nocs_cleaning.ipynb` - `nocs_clean.csv`
- `14_schedules_preliminary_cleaning.ipynb` - `schedules_preliminary_clean.csv`
- `15_torch_route_cleaning.ipynb` - `torch_route_clean.csv`
- `16_results_cleaning.ipynb` - `results_clean.csv`
- `17_schedule_timing_analysis.ipynb` - venue coordinates/mapping, charts and 11 analysis tables in `artifacts/metrics/`
- `18_country_medal_model.ipynb` - Model A training, evaluation and saved artifacts
- `19_schedule_medal_model.ipynb` - Model B training, evaluation and saved artifacts

## Models

### Model A - Country medal-count regressor

- **Task:** predict total medals for each participating NOC from pre-competition delegation features.
- **Data:** 206 participating NOCs, including 114 with zero medals; target total medals from `medals_total_clean.csv` (sum 1,043).
- **Features:** 28 pre-competition features covering athletes, entries, events, teams and coaches. No medal, rank or results-derived feature is used.
- **Selected model:** Extra Trees regressor `et_log1p_leaf1` on `log1p(total medals)`.
- **Validation:** repeated 5-fold CV (3 repeats) RMSE 5.94 +/- 3.75, MAE 2.27, R2 0.725, Spearman 0.807; single 5-fold out-of-fold (OOF) RMSE 6.57, MAE 2.16, R2 0.786, Spearman 0.813.
- **Intervals:** empirical 80% half-width +/-2.30 (80.1% OOF coverage); 90% half-width +/-4.44 (89.8% coverage).
- **Top permutation drivers:** `entries_team_n`, `person_events_n`, `entries_events_n`, `entries_n`, `athletes_disciplines_n`.
- **Outputs:** `artifacts/models/country_medal_model.joblib`, `country_medal_model_metadata.json`, and `artifacts/metrics/country_medal_*.csv`.
- **App behaviour:** the tab displays OOF estimates and stored intervals for honest historical estimates, not the optimistic in-sample fit; the saved model is refit on all 206 NOCs for reuse.

### Model B - Participant-event medal likelihood

- **Task:** estimate the probability that a participant-event entry wins any medal.
- **Data:** 8,520 entries (7,199 Person + 1,321 Team) across 329 events, with 1,044 medal entries (12.25% positive rate).
- **Features:** 10 baseline participation-context features plus 14 planned schedule features (24 total). No post-event progression, rounds reached, rest days or rank features are used.
- **Validation:** 5-fold `StratifiedGroupKFold` grouped by event.
- **Candidates:** HGB baseline, HGB + planned schedule (selected as `hgb_schedule`), Logistic Regression baseline and Logistic Regression + planned schedule.
- **Selected model OOF metrics:** ROC-AUC 0.7481, PR-AUC 0.3169, log loss 0.3264, Brier 0.0966. Baseline HGB: ROC-AUC 0.7492, PR-AUC 0.3116, log loss 0.3262, Brier 0.0968.
- **Schedule effect:** PR-AUC improves by 0.0053 while ROC-AUC is 0.0011 lower than baseline; the schedule gain is small and is reported honestly.
- **Outputs:** `artifacts/models/schedule_medal_model.joblib`, `schedule_medal_model_metadata.json`, and `artifacts/metrics/entry_medal_*.csv` / `medal_likelihood_*.csv`.
- **App behaviour:** shows per-entry probability, event ranking, baseline-vs-schedule delta and model inputs with an explicit association-not-causation note.

## W&B

Paste your key after `WANDB_API_KEY=` in `.env` (never commit it).

- **Clustering (existing):** `python src/wandb_tracking.py` logs every clustering setting plus the data and report artifacts. It does not retrain.
- **Supervised models (new):** `src/wandb_models.py` is called by notebooks 18 and 19. With `wandb` installed and a key available, it logs metrics, config, tables and artifacts to the project from `WANDB_PROJECT` (default `paris2024-member1-athletes`).
- **Offline fallback:** without a key (or without `wandb` installed), the notebooks still complete. Each run saves a local payload in `artifacts/wandb_payloads/` and records its status (`logged`, `skipped_no_api_key`, `skipped_no_wandb_package` or `error`) in `artifacts/metrics/wandb_model_runs.csv`.
- Re-run notebooks 18 and 19 after adding the key to upload both model runs and artifacts.

## How it works

- `src/common.py`: row-wise cleaning helpers and shared paths.
- `src/wandb_tracking.py`: existing clustering W&B logging.
- `src/wandb_models.py`: optional W&B logging for Model A and Model B with offline payload fallback.
- Notebooks 01-11: existing teammate cleaning, EDA and clustering work. Notebooks 12-16: new dataset cleaning. Notebook 17: schedule/timing analysis and venue lookup. Notebooks 18-19: Model A and Model B.
- `app/app.py`: loads cleaned CSVs and saved model/metric files; no model training happens on launch.
- Tab modules: existing `global_tab.py` and `medals_tab.py` are preserved; new `schedule_tab.py`, `results_tab.py`, `country_model_tab.py`, `medal_model_tab.py` and shared `ui_utils.py`.
- `artifacts/models/`: saved `.joblib` models and metadata JSON files.
- `artifacts/metrics/`: generated analysis tables, predictions, metrics, feature importances and W&B status.

## Decisions and limits

- The original discipline prediction model was removed on request and is still not part of the project. The project now contains clustering plus the two supervised models above.
- Missing birth place/country are filled from nationality. This is an assumption; see `birth_filled`.
- 818 of 7,808 team member codes have no match in `athletes.csv`; team averages use matched members only.
- Athletes without a recorded height are left out of athlete clustering.
- `nocs_clean.csv` keeps 224 rows (206 participating, 15 historical, 3 non-participating). Historical and non-participating NOCs are retained for reference but are not used in the 206-NOC country medal model or predictor.
- Model A target follows `medals_total_clean.csv` (sum 1,043). `medals_clean.csv` has 1,044 rows because an Indonesia bronze appears in the medal rows but not in the country medal table.
- Model A is fit on a single Games edition, includes 114 zero-medal NOCs, and has larger errors for the largest delegations. Its intervals are empirical OOF intervals, not guarantees for future editions; the UI therefore shows OOF estimates rather than in-sample fits.
- Model B is descriptive association, not causation. Planned schedule features provide only a small PR-AUC gain and slightly lower ROC-AUC than the baseline. Event-grouped CV and exclusion of post-event progression, rounds and rest variables prevent leakage; results and medals remain evaluation-only.
- Venue coordinates come from a static documented lookup: 35 canonical venues mapped from 40 schedule venue codes. The map shows metropolitan France and notes Teahupo'o, Tahiti separately. Schedule times use Paris local time.
- Results Explorer is for exploration only; results data is not used as a pre-competition feature for Model B.
