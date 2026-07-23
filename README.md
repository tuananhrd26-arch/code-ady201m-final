# Spotify Recommendation Analytics

This project analyzes five cleaned Spotify datasets, evaluates four popularity
regression experiments, and serves a persisted content-based track recommender
through Streamlit. Run every command below from the repository root so the
relative `data/`, `models/`, and `generated_outputs/` paths resolve correctly.

## Project structure

```text
.
|-- data/                       # five accepted, read-only CSV inputs
|-- generated_outputs/          # regenerated report outputs
|-- models/                     # five accepted, read-only model artifacts
|-- python/
|   `-- spotify_analysis.ipynb
|-- tests/
|-- README.md
|-- requirements.txt
`-- streamlit_app.py
```

The accepted datasets are:

- `data_clean.csv` (170,653 track-level rows);
- `data_by_artist_clean.csv`;
- `data_by_genres_clean.csv`;
- `data_by_year_clean.csv`; and
- `data_w_genres_clean.csv`.

The notebook reads these files without changing them. All data preparation is
performed in memory.

## Installation

Python 3.12 is recommended. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Notebook workflow

Open and run the notebook from the repository root:

```powershell
jupyter notebook python\spotify_analysis.ipynb
```

With the safe default `REBUILD_MODELS = False`, **Run All still creates the
same train/test split and fits all four regression experiments in memory**:

| Feature set | Model |
|---|---|
| Audio Only | Linear Regression |
| Audio Only | Ridge Regression (`alpha=10.0`) |
| Extended | Linear Regression |
| Extended | Ridge Regression (`alpha=10.0`) |

Every experiment uses `test_size=0.2`, `random_state=42`, and a
`Pipeline(StandardScaler, model)`. MAE, RMSE, and R² are calculated from the
real `y_test` and predictions. The best model is selected with unrounded R².
The accepted metrics table is only a reproducibility oracle: the notebook
checks the newly calculated values with `np.allclose` and raises an
`AssertionError` if they drift. Accepted metrics are never substituted for
fit/predict results.

`REBUILD_MODELS` controls artifact output only:

- `False`: fit all four regressions in memory, calculate every report output,
  and load accepted artifacts only for validation; nothing is written to
  `models/`.
- `True`: do the same calculations and write newly fitted artifacts to
  `generated_outputs/model_artifacts/`.
- Accepted `models/` can be overwritten only after manually changing the
  separate `OVERWRITE_ACCEPTED_MODELS = True` confirmation in the notebook.

For an isolated rebuild test, set environment variables before executing the
notebook:

```powershell
$env:SPOTIFY_REBUILD_MODELS = "true"
$env:SPOTIFY_GENERATED_OUTPUT_DIR = "C:\path\to\temporary-output"
jupyter nbconvert --to notebook --execute python\spotify_analysis.ipynb `
  --output spotify_analysis-rebuild.ipynb
```

## Generated report outputs

Each successful run creates 15 tables under `generated_outputs/tables/`:

1. `dataset_overview.csv`
2. `missing_values.csv`
3. `descriptive_statistics.csv`
4. `categorical_summary.csv`
5. `duplicate_summary.csv`
6. `decade_summary.csv`
7. `decade_explicit_multiindex.csv`
8. `genre_decade_popularity_pivot.csv`
9. `correlation_matrix.csv`
10. `popularity_correlations.csv`
11. `regression_metrics.csv`
12. `regression_coefficients.csv`
13. `regression_prediction_sample.csv`
14. `recommendation_examples.csv`
15. `recommendation_validation.csv`

It also creates 10 visual outputs under `generated_outputs/figures/`:

1. `tracks_by_decade.png`
2. `audio_feature_trends_by_year.png`
3. `popularity_distribution.png`
4. `popularity_by_decade_boxplot.png`
5. `correlation_heatmap.png`
6. `energy_loudness_scatter.html`
7. `energy_loudness_scatter.png`
8. `regression_actual_vs_predicted.png`
9. `regression_residuals.png`
10. `regression_coefficients.png`

`generated_outputs/run_summary.json` records timestamps and duration, all five
dataset dimensions, output counts, the four calculated regression results,
the unrounded best-model result, recommender feature order, five-seed
validation status, artifact inventory, and both rebuild flags.

## Recommendation contract

The recommender uses exactly these nine ordered features:
`acousticness`, `danceability`, `energy`, `instrumentalness`, `liveness`,
`loudness`, `speechiness`, `tempo`, and `valence`.

A fitted `StandardScaler` feeds `NearestNeighbors(metric="cosine")`, and
similarity is `1 - cosine distance`. Results exclude the seed by both fitted
model index and track ID. They also exclude repeated track/artist pairs after
normalizing both values with `str(value).strip().casefold()`. The result always
contains the exact requested Top N with consecutive ranks and finite
similarities, and repeated calls are checked for deterministic output.

Notebook validation uses five seeds, including `_model_index=19611` (Dakiti),
with Top 10 for each seed. It writes 50 example rows plus one validation row per
seed.

## Streamlit application

Run the app from the repository root:

```powershell
python -m streamlit run streamlit_app.py
```

The Track Recommender loads only these four persisted recommender artifacts:

- `recommender_scaler.joblib`;
- `nearest_neighbors_recommender.joblib`;
- `recommender_features.json`; and
- `recommender_catalog.csv`.

The app never fits a model and never writes artifacts. It validates catalog
alignment and uses the same normalized duplicate exclusion as the notebook.
`best_popularity_model.joblib` is deliberately not an app dependency.

## Accepted model snapshot

The immutable `models/` directory still contains five artifacts in total:

- `best_popularity_model.joblib` for notebook validation;
- `recommender_scaler.joblib`;
- `nearest_neighbors_recommender.joblib`;
- `recommender_features.json`; and
- `recommender_catalog.csv`.

Do not delete the popularity model just because Streamlit no longer loads it.

## Tests

From the repository root:

```powershell
python -m pytest
```

The suite checks artifact schema/alignment, exact Top 3/10/15 results,
self-match and normalized-duplicate exclusion, deterministic output,
regression metric reproducibility, a Streamlit AppTest for Dynamite by BTS,
and the accepted `data/`/`models/` SHA-256 snapshot.

## SQL Server scope

SQL Server reporting is a separate group deliverable under `sql/`; the Python
notebook does not claim that portion is complete.
