"""Executable analysis workflow used by ``spotify_analysis.ipynb``.

Accepted files under ``data/`` and ``models/`` are read-only inputs unless the
notebook's explicit second overwrite confirmation is manually enabled.
"""

from __future__ import annotations

import ast
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
TARGET = "popularity"
RIDGE_ALPHA = 10.0
METRIC_ATOL = 1e-4

DATA_FILES = {
    "tracks": "data_clean.csv",
    "artist_features": "data_by_artist_clean.csv",
    "genre_features": "data_by_genres_clean.csv",
    "year_features": "data_by_year_clean.csv",
    "artist_genres": "data_w_genres_clean.csv",
}

REGRESSION_AUDIO_FEATURES = [
    "danceability",
    "energy",
    "acousticness",
    "valence",
    "tempo",
    "loudness",
    "instrumentalness",
    "liveness",
    "speechiness",
]
REGRESSION_EXTENDED_FEATURES = REGRESSION_AUDIO_FEATURES + [
    "duration_ms",
    "year",
    "explicit",
    "key",
    "mode",
]
RECOMMENDER_FEATURES = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
]
TREND_FEATURES = ["energy", "danceability", "acousticness", "valence"]

CATALOG_COLUMNS = [
    "_model_index",
    "id",
    "name",
    "artists",
    "year",
    TARGET,
    *RECOMMENDER_FEATURES,
]

ACCEPTED_METRICS = pd.DataFrame(
    [
        {
            "feature_set": "Audio Only",
            "model": "Linear Regression",
            "MAE": 13.1118,
            "RMSE": 16.3080,
            "R2": 0.4442,
        },
        {
            "feature_set": "Audio Only",
            "model": "Ridge Regression",
            "MAE": 13.1119,
            "RMSE": 16.3080,
            "R2": 0.4442,
        },
        {
            "feature_set": "Extended",
            "model": "Linear Regression",
            "MAE": 7.9820,
            "RMSE": 10.7308,
            "R2": 0.7594,
        },
        {
            "feature_set": "Extended",
            "model": "Ridge Regression",
            "MAE": 7.9821,
            "RMSE": 10.7309,
            "R2": 0.7594,
        },
    ]
)

TABLE_FILENAMES = [
    "dataset_overview.csv",
    "missing_values.csv",
    "descriptive_statistics.csv",
    "categorical_summary.csv",
    "duplicate_summary.csv",
    "decade_summary.csv",
    "decade_explicit_multiindex.csv",
    "genre_decade_popularity_pivot.csv",
    "correlation_matrix.csv",
    "popularity_correlations.csv",
    "regression_metrics.csv",
    "regression_coefficients.csv",
    "regression_prediction_sample.csv",
    "recommendation_examples.csv",
    "recommendation_validation.csv",
]
VISUAL_FILENAMES = [
    "tracks_by_decade.png",
    "audio_feature_trends_by_year.png",
    "popularity_distribution.png",
    "popularity_by_decade_boxplot.png",
    "correlation_heatmap.png",
    "energy_loudness_scatter.html",
    "energy_loudness_scatter.png",
    "regression_actual_vs_predicted.png",
    "regression_residuals.png",
    "regression_coefficients.png",
]

MODEL_FILENAMES = [
    "best_popularity_model.joblib",
    "recommender_scaler.joblib",
    "nearest_neighbors_recommender.joblib",
    "recommender_features.json",
    "recommender_catalog.csv",
]
FIVE_VALIDATION_SEEDS = [0, 19611, 50000, 100000, 150000]


def normalized_track_artist_pair(row: pd.Series) -> tuple[str, str]:
    """Normalize the identity used to exclude duplicate recommendations."""
    return (
        str(row["name"]).strip().casefold(),
        str(row["artists"]).strip().casefold(),
    )


def _first_artist(value: Any) -> str:
    """Extract the first artist from the track table's serialized artist list."""
    text = str(value).strip()
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return text
    if isinstance(parsed, (list, tuple)) and parsed:
        return str(parsed[0]).strip()
    return str(parsed).strip()


def _prepare_output_directories(
    generated_output_dir: Path,
) -> tuple[Path, Path]:
    """Create clean report directories without touching accepted inputs/models."""
    table_dir = generated_output_dir / "tables"
    figure_dir = generated_output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    for path in table_dir.glob("*.csv"):
        path.unlink()
    for pattern in ("*.png", "*.html"):
        for path in figure_dir.glob(pattern):
            path.unlink()
    summary_path = generated_output_dir / "run_summary.json"
    if summary_path.exists():
        summary_path.unlink()
    return table_dir, figure_dir


def _load_and_validate_datasets(data_dir: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    missing = [filename for filename in DATA_FILES.values() if not (data_dir / filename).is_file()]
    if missing:
        raise FileNotFoundError("Missing cleaned dataset(s): " + ", ".join(missing))

    datasets = {
        name: pd.read_csv(data_dir / filename)
        for name, filename in DATA_FILES.items()
    }
    if any(frame.empty for frame in datasets.values()):
        raise ValueError("One or more cleaned datasets are empty.")

    tracks = datasets["tracks"].copy()
    required_columns = [
        "id",
        "name",
        "artists",
        "year",
        TARGET,
        *REGRESSION_EXTENDED_FEATURES,
        *RECOMMENDER_FEATURES,
    ]
    missing_columns = [column for column in required_columns if column not in tracks.columns]
    if missing_columns:
        raise ValueError("Track data is missing columns: " + ", ".join(missing_columns))

    numeric_columns = sorted(
        set(REGRESSION_EXTENDED_FEATURES + RECOMMENDER_FEATURES + [TARGET])
    )
    for column in numeric_columns:
        tracks[column] = pd.to_numeric(tracks[column], errors="coerce")

    if not tracks["id"].is_unique:
        raise ValueError("Track IDs must be unique.")
    identity_and_features = ["id", "name", "artists", *RECOMMENDER_FEATURES]
    if tracks[identity_and_features].isna().any().any():
        raise ValueError("Track identity or recommender features contain missing values.")
    if not np.isfinite(tracks[RECOMMENDER_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Recommender features contain non-finite values.")
    if tracks[["year", TARGET]].isna().any().any():
        raise ValueError("Track year and popularity must not be missing.")
    if not np.isfinite(tracks[["year", TARGET]].to_numpy(dtype=float)).all():
        raise ValueError("Track year and popularity must be finite.")

    tracks["decade"] = (tracks["year"].astype(int) // 10) * 10
    return datasets, tracks


def _save_analysis_tables(
    datasets: dict[str, pd.DataFrame],
    tracks: pd.DataFrame,
    table_dir: Path,
) -> dict[str, pd.DataFrame]:
    dataset_overview = pd.DataFrame(
        [
            {"dataset": name, "rows": len(frame), "columns": frame.shape[1]}
            for name, frame in datasets.items()
        ]
    )
    dataset_overview.to_csv(table_dir / "dataset_overview.csv", index=False)

    missing_values = (
        tracks.isna()
        .sum()
        .rename("missing_count")
        .to_frame()
        .assign(missing_rate=lambda frame: frame["missing_count"] / len(tracks))
        .sort_values(["missing_count"], ascending=False)
        .reset_index(names="column")
    )
    missing_values.to_csv(table_dir / "missing_values.csv", index=False)

    descriptive_statistics = (
        tracks[REGRESSION_EXTENDED_FEATURES + [TARGET]]
        .describe()
        .T
        .reset_index(names="feature")
    )
    descriptive_statistics.to_csv(
        table_dir / "descriptive_statistics.csv",
        index=False,
    )

    categorical_parts = []
    for column in ["explicit", "key", "mode"]:
        counts = tracks[column].value_counts(dropna=False).sort_index()
        categorical_parts.append(
            pd.DataFrame(
                {
                    "column": column,
                    "value": counts.index.astype(str),
                    "count": counts.to_numpy(),
                    "proportion": counts.to_numpy() / len(tracks),
                }
            )
        )
    categorical_summary = pd.concat(categorical_parts, ignore_index=True)
    categorical_summary.to_csv(table_dir / "categorical_summary.csv", index=False)

    normalized_pairs = pd.DataFrame(
        {
            "name": tracks["name"].astype(str).str.strip().str.casefold(),
            "artists": tracks["artists"].astype(str).str.strip().str.casefold(),
        }
    )
    duplicate_summary = pd.DataFrame(
        [
            {
                "check": "exact_duplicate_rows",
                "duplicate_count": int(tracks.duplicated().sum()),
            },
            {
                "check": "duplicate_track_ids",
                "duplicate_count": int(tracks["id"].duplicated().sum()),
            },
            {
                "check": "normalized_track_artist_pairs",
                "duplicate_count": int(normalized_pairs.duplicated().sum()),
            },
        ]
    )
    duplicate_summary.to_csv(table_dir / "duplicate_summary.csv", index=False)

    decade_summary = (
        tracks.groupby("decade", as_index=False)
        .agg(
            total_tracks=("id", "count"),
            average_popularity=(TARGET, "mean"),
            average_energy=("energy", "mean"),
            average_danceability=("danceability", "mean"),
            average_acousticness=("acousticness", "mean"),
            average_valence=("valence", "mean"),
        )
        .round(6)
    )
    decade_summary.to_csv(table_dir / "decade_summary.csv", index=False)

    decade_explicit_multiindex = (
        tracks.groupby(["decade", "explicit"])
        .agg(
            {
                "id": ["count"],
                TARGET: ["mean", "median"],
            }
        )
        .sort_index()
    )
    decade_explicit_multiindex.to_csv(
        table_dir / "decade_explicit_multiindex.csv"
    )

    genre_map = (
        datasets["artist_genres"]
        .dropna(subset=["artists", "genres_clean"])
        .sort_values(["artists", "count"], ascending=[True, False])
        .drop_duplicates("artists")
        [["artists", "genres_clean"]]
    )
    track_genres = tracks[["artists", "decade", TARGET]].copy()
    track_genres["primary_artist"] = track_genres["artists"].map(_first_artist)
    track_genres = track_genres.merge(
        genre_map,
        left_on="primary_artist",
        right_on="artists",
        how="left",
        suffixes=("_track", "_profile"),
    )
    track_genres["primary_genre"] = (
        track_genres["genres_clean"].astype("string").str.split(";").str[0]
    )
    top_genres = (
        track_genres["primary_genre"].dropna().value_counts().head(12).index
    )
    genre_decade_popularity_pivot = (
        track_genres.loc[track_genres["primary_genre"].isin(top_genres)]
        .pivot_table(
            index="primary_genre",
            columns="decade",
            values=TARGET,
            aggfunc="mean",
        )
        .sort_index()
    )
    genre_decade_popularity_pivot.to_csv(
        table_dir / "genre_decade_popularity_pivot.csv"
    )

    correlation_features = REGRESSION_EXTENDED_FEATURES + [TARGET]
    correlation_matrix = tracks[correlation_features].corr(numeric_only=True)
    correlation_matrix.to_csv(table_dir / "correlation_matrix.csv")

    popularity_correlations = (
        correlation_matrix[TARGET]
        .drop(TARGET)
        .rename("correlation")
        .to_frame()
        .assign(
            absolute_correlation=lambda frame: frame["correlation"].abs()
        )
        .sort_values("absolute_correlation", ascending=False)
        .reset_index(names="feature")
    )
    popularity_correlations.to_csv(
        table_dir / "popularity_correlations.csv",
        index=False,
    )

    return {
        "dataset_overview": dataset_overview,
        "missing_values": missing_values,
        "descriptive_statistics": descriptive_statistics,
        "categorical_summary": categorical_summary,
        "duplicate_summary": duplicate_summary,
        "decade_summary": decade_summary,
        "decade_explicit_multiindex": decade_explicit_multiindex,
        "genre_decade_popularity_pivot": genre_decade_popularity_pivot,
        "correlation_matrix": correlation_matrix,
        "popularity_correlations": popularity_correlations,
    }


def _save_analysis_visuals(
    tracks: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    figure_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid")
    decade_summary = tables["decade_summary"]

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=decade_summary, x="decade", y="total_tracks", ax=ax, color="#2BD576")
    ax.set(title="Tracks by Decade", xlabel="Decade", ylabel="Track count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figure_dir / "tracks_by_decade.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    year_trends = tracks.groupby("year", as_index=False)[TREND_FEATURES].mean()
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for feature in TREND_FEATURES:
        ax.plot(year_trends["year"], year_trends[feature], label=feature)
    ax.set(
        title="Average Audio Features by Year",
        xlabel="Year",
        ylabel="Average value",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        figure_dir / "audio_feature_trends_by_year.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(tracks[TARGET], bins=25, ax=ax, color="#58A6FF")
    ax.set(
        title="Distribution of Track Popularity",
        xlabel="Popularity",
        ylabel="Tracks",
    )
    fig.tight_layout()
    fig.savefig(
        figure_dir / "popularity_distribution.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(
        data=tracks,
        x="decade",
        y=TARGET,
        ax=ax,
        color="#2BD576",
        fliersize=1,
    )
    ax.set(
        title="Popularity by Decade",
        xlabel="Decade",
        ylabel="Popularity",
    )
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(
        figure_dir / "popularity_by_decade_boxplot.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        tables["correlation_matrix"],
        vmin=-1,
        vmax=1,
        center=0,
        cmap="coolwarm",
        annot=False,
        square=False,
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Spotify Features")
    fig.tight_layout()
    fig.savefig(
        figure_dir / "correlation_heatmap.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    scatter_rows = tracks.sample(
        n=min(30_000, len(tracks)),
        random_state=RANDOM_STATE,
    )
    scatter = px.scatter(
        scatter_rows,
        x="energy",
        y="loudness",
        color=TARGET,
        hover_name="name",
        hover_data={
            "artists": True,
            "year": True,
            TARGET: True,
            "danceability": ":.3f",
        },
        render_mode="webgl",
        title="Energy and Loudness Across Spotify Tracks",
        color_continuous_scale="Viridis",
    )
    scatter.write_html(
        figure_dir / "energy_loudness_scatter.html",
        include_plotlyjs="cdn",
        full_html=True,
    )
    try:
        scatter.write_image(
            figure_dir / "energy_loudness_scatter.png",
            width=1200,
            height=700,
            scale=1.5,
        )
    except Exception as error:
        # Kaleido v1 needs a compatible local browser. Keep the report complete
        # in constrained environments by rendering the same sampled data with
        # Matplotlib while retaining Plotly as the interactive source.
        print(f"Plotly PNG export unavailable ({error}); using Matplotlib fallback.")
        fig, ax = plt.subplots(figsize=(12, 7))
        points = ax.scatter(
            scatter_rows["energy"],
            scatter_rows["loudness"],
            c=scatter_rows[TARGET],
            cmap="viridis",
            alpha=0.35,
            s=8,
        )
        fig.colorbar(points, ax=ax, label="Popularity")
        ax.set(
            title="Energy and Loudness Across Spotify Tracks",
            xlabel="Energy",
            ylabel="Loudness",
        )
        fig.tight_layout()
        fig.savefig(
            figure_dir / "energy_loudness_scatter.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(fig)


def fit_regression_experiments(
    tracks: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    dict[tuple[str, str], Pipeline],
    dict[tuple[str, str], tuple[pd.Series, np.ndarray]],
]:
    """Fit all four in-memory pipelines and calculate metrics from predictions."""
    feature_sets = {
        "Audio Only": REGRESSION_AUDIO_FEATURES,
        "Extended": REGRESSION_EXTENDED_FEATURES,
    }
    estimators = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=RIDGE_ALPHA),
    }
    fitted_models: dict[tuple[str, str], Pipeline] = {}
    prediction_sets: dict[tuple[str, str], tuple[pd.Series, np.ndarray]] = {}
    metric_rows = []

    for feature_set_name, features in feature_sets.items():
        model_frame = tracks.dropna(subset=[TARGET, *features])
        X_train, X_test, y_train, y_test = train_test_split(
            model_frame[features],
            model_frame[TARGET],
            test_size=0.2,
            random_state=RANDOM_STATE,
        )
        for model_name, estimator in estimators.items():
            pipeline = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", clone(estimator)),
                ]
            )
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            key = (feature_set_name, model_name)
            fitted_models[key] = pipeline
            prediction_sets[key] = (y_test.copy(), np.asarray(predictions))
            metric_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model": model_name,
                    "MAE": float(mean_absolute_error(y_test, predictions)),
                    "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
                    "R2": float(r2_score(y_test, predictions)),
                }
            )

    regression_metrics = pd.DataFrame(metric_rows)
    calculated = regression_metrics[["MAE", "RMSE", "R2"]].to_numpy()
    accepted = ACCEPTED_METRICS[["MAE", "RMSE", "R2"]].to_numpy()
    if not np.allclose(calculated, accepted, rtol=0, atol=METRIC_ATOL):
        comparison = regression_metrics.merge(
            ACCEPTED_METRICS,
            on=["feature_set", "model"],
            suffixes=("_calculated", "_accepted"),
        )
        raise AssertionError(
            "Calculated regression metrics drifted from accepted values "
            f"(atol={METRIC_ATOL}):\n{comparison.to_string(index=False)}"
        )
    return regression_metrics, fitted_models, prediction_sets


def _save_regression_outputs(
    regression_metrics: pd.DataFrame,
    fitted_models: dict[tuple[str, str], Pipeline],
    prediction_sets: dict[tuple[str, str], tuple[pd.Series, np.ndarray]],
    table_dir: Path,
    figure_dir: Path,
) -> tuple[pd.Series, Pipeline]:
    regression_metrics.to_csv(table_dir / "regression_metrics.csv", index=False)
    best_row = regression_metrics.loc[regression_metrics["R2"].idxmax()].copy()
    best_key = (str(best_row["feature_set"]), str(best_row["model"]))
    best_model = fitted_models[best_key]
    best_features = (
        REGRESSION_AUDIO_FEATURES
        if best_key[0] == "Audio Only"
        else REGRESSION_EXTENDED_FEATURES
    )

    coefficients = np.asarray(best_model.named_steps["model"].coef_, dtype=float)
    regression_coefficients = pd.DataFrame(
        {
            "feature": best_features,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients),
        }
    ).sort_values("absolute_coefficient", ascending=False)
    regression_coefficients.to_csv(
        table_dir / "regression_coefficients.csv",
        index=False,
    )

    y_test, predictions = prediction_sets[best_key]
    prediction_frame = pd.DataFrame(
        {
            "source_index": y_test.index.to_numpy(),
            "actual": y_test.to_numpy(dtype=float),
            "predicted": predictions,
        }
    )
    prediction_frame["residual"] = (
        prediction_frame["actual"] - prediction_frame["predicted"]
    )
    prediction_sample = (
        prediction_frame.sample(
            n=min(100, len(prediction_frame)),
            random_state=RANDOM_STATE,
        )
        .sort_values("source_index")
        .reset_index(drop=True)
    )
    prediction_sample.to_csv(
        table_dir / "regression_prediction_sample.csv",
        index=False,
    )

    plot_rows = prediction_frame.sample(
        n=min(5_000, len(prediction_frame)),
        random_state=RANDOM_STATE,
    )
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(
        plot_rows["actual"],
        plot_rows["predicted"],
        alpha=0.25,
        s=12,
        color="#58A6FF",
    )
    bounds = [
        min(plot_rows["actual"].min(), plot_rows["predicted"].min()),
        max(plot_rows["actual"].max(), plot_rows["predicted"].max()),
    ]
    ax.plot(bounds, bounds, linestyle="--", color="#d62728", linewidth=2)
    ax.set(
        title=f"Actual vs Predicted: {best_key[0]} + {best_key[1]}",
        xlabel="Actual popularity",
        ylabel="Predicted popularity",
    )
    fig.tight_layout()
    fig.savefig(
        figure_dir / "regression_actual_vs_predicted.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(
        plot_rows["predicted"],
        plot_rows["residual"],
        alpha=0.25,
        s=12,
        color="#2BD576",
    )
    ax.axhline(0, linestyle="--", color="#d62728", linewidth=2)
    ax.set(
        title=f"Regression Residuals: {best_key[0]} + {best_key[1]}",
        xlabel="Predicted popularity",
        ylabel="Actual - predicted",
    )
    fig.tight_layout()
    fig.savefig(
        figure_dir / "regression_residuals.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    coefficient_plot = regression_coefficients.sort_values("coefficient")
    colors = np.where(coefficient_plot["coefficient"] >= 0, "#2BD576", "#58A6FF")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(
        coefficient_plot["feature"],
        coefficient_plot["coefficient"],
        color=colors,
    )
    ax.axvline(0, color="#444444", linewidth=1)
    ax.set(
        title=f"Standardized Coefficients: {best_key[0]} + {best_key[1]}",
        xlabel="Pipeline model coefficient",
        ylabel="Feature",
    )
    fig.tight_layout()
    fig.savefig(
        figure_dir / "regression_coefficients.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    return best_row, best_model


def recommend_from_index(
    catalog: pd.DataFrame,
    scaler: StandardScaler,
    neighbors: NearestNeighbors,
    features: list[str],
    *,
    model_index: int,
    top_n: int,
) -> pd.DataFrame:
    """Return exact deterministic Top N neighbors with normalized de-duplication."""
    if isinstance(model_index, bool) or not isinstance(model_index, (int, np.integer)):
        raise ValueError("model_index must be an integer.")
    if int(model_index) < 0 or int(model_index) >= len(catalog):
        raise IndexError("model_index is outside the catalog.")
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)):
        raise ValueError("top_n must be a positive integer.")
    if int(top_n) <= 0:
        raise ValueError("top_n must be a positive integer.")

    model_index = int(model_index)
    top_n = int(top_n)
    query = catalog.iloc[model_index]
    transformed = scaler.transform(catalog.iloc[[model_index]][features])
    fitted_query = neighbors._fit_X[model_index].reshape(1, -1)
    if not np.allclose(transformed, fitted_query, rtol=0, atol=1e-12):
        raise AssertionError("The selected catalog row is not aligned with the model.")

    query_id = str(query["id"])
    query_pair = normalized_track_artist_pair(query)
    total = int(neighbors.n_samples_fit_)
    pool = min(total, max(50, top_n * 8))

    while True:
        distances, indexes = neighbors.kneighbors(
            transformed,
            n_neighbors=pool,
        )
        seen_pairs: set[tuple[str, str]] = set()
        rows: list[dict[str, Any]] = []
        for distance, index_value in zip(distances[0], indexes[0]):
            index = int(index_value)
            neighbor = catalog.iloc[index]
            pair = normalized_track_artist_pair(neighbor)
            if (
                index == model_index
                or str(neighbor["id"]) == query_id
                or pair == query_pair
                or pair in seen_pairs
            ):
                continue

            similarity = 1.0 - float(distance)
            if not np.isfinite(similarity):
                raise ValueError("The model returned a non-finite similarity.")
            seen_pairs.add(pair)
            rows.append(
                {
                    "rank": len(rows) + 1,
                    "recommended_model_index": index,
                    "recommended_id": str(neighbor["id"]),
                    "recommended_name": neighbor["name"],
                    "recommended_artists": neighbor["artists"],
                    "year": neighbor["year"],
                    "popularity": neighbor[TARGET],
                    "cosine_distance": float(distance),
                    "similarity": similarity,
                }
            )
            if len(rows) == top_n:
                return pd.DataFrame(rows)
        if pool >= total:
            raise RuntimeError(
                f"Only {len(rows)} unique recommendations were available."
            )
        pool = min(total, pool * 2)


def _load_or_fit_recommender(
    tracks: pd.DataFrame,
    model_dir: Path,
    *,
    rebuild_models: bool,
) -> tuple[pd.DataFrame, StandardScaler, NearestNeighbors, list[str]]:
    if rebuild_models:
        catalog = tracks.dropna(
            subset=["id", "name", "artists", "year", TARGET, *RECOMMENDER_FEATURES]
        ).reset_index(drop=True)
        catalog.insert(0, "_model_index", np.arange(len(catalog)))
        catalog = catalog[CATALOG_COLUMNS].copy()
        scaler = StandardScaler()
        matrix = scaler.fit_transform(catalog[RECOMMENDER_FEATURES])
        neighbors = NearestNeighbors(metric="cosine")
        neighbors.fit(matrix)
        feature_order = RECOMMENDER_FEATURES.copy()
    else:
        scaler = joblib.load(model_dir / "recommender_scaler.joblib")
        neighbors = joblib.load(model_dir / "nearest_neighbors_recommender.joblib")
        catalog = pd.read_csv(model_dir / "recommender_catalog.csv")
        feature_order = json.loads(
            (model_dir / "recommender_features.json").read_text(encoding="utf-8")
        )
    return catalog, scaler, neighbors, feature_order


def _validate_recommender_contract(
    catalog: pd.DataFrame,
    scaler: StandardScaler,
    neighbors: NearestNeighbors,
    feature_order: list[str],
) -> None:
    if feature_order != RECOMMENDER_FEATURES:
        raise AssertionError("The nine recommender features are out of order.")
    if catalog.columns.tolist() != CATALOG_COLUMNS:
        raise AssertionError("The recommender catalog schema is out of order.")
    if not np.array_equal(
        catalog["_model_index"].to_numpy(),
        np.arange(len(catalog)),
    ):
        raise AssertionError("Catalog indexes are not contiguous and row-aligned.")
    if not catalog["id"].is_unique:
        raise AssertionError("Catalog track IDs must be unique.")
    required = ["id", "name", "artists", "year", TARGET, *feature_order]
    if catalog[required].isna().any().any():
        raise AssertionError("Catalog values required by the recommender are missing.")
    finite_columns = ["year", TARGET, *feature_order]
    if not np.isfinite(catalog[finite_columns].to_numpy(dtype=float)).all():
        raise AssertionError("Catalog display and recommender values must be finite.")
    if int(getattr(scaler, "n_features_in_", -1)) != len(feature_order):
        raise AssertionError("The scaler does not use exactly nine features.")
    if int(getattr(neighbors, "n_features_in_", -1)) != len(feature_order):
        raise AssertionError("The neighbor model does not use exactly nine features.")
    if int(getattr(neighbors, "n_samples_fit_", -1)) != len(catalog):
        raise AssertionError("Catalog rows do not match fitted neighbor rows.")

    aligned_matrix = scaler.transform(catalog[feature_order])
    if not np.allclose(aligned_matrix, neighbors._fit_X, rtol=0, atol=1e-12):
        raise AssertionError("The catalog is not row-aligned with the fitted matrix.")


def _save_recommendation_outputs(
    catalog: pd.DataFrame,
    scaler: StandardScaler,
    neighbors: NearestNeighbors,
    feature_order: list[str],
    table_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    example_parts = []
    validation_rows = []

    for seed_index in FIVE_VALIDATION_SEEDS:
        query = catalog.iloc[seed_index]
        first = recommend_from_index(
            catalog,
            scaler,
            neighbors,
            feature_order,
            model_index=seed_index,
            top_n=10,
        )
        repeated = recommend_from_index(
            catalog,
            scaler,
            neighbors,
            feature_order,
            model_index=seed_index,
            top_n=10,
        )
        output_pairs = [
            (
                str(name).strip().casefold(),
                str(artists).strip().casefold(),
            )
            for name, artists in zip(
                first["recommended_name"],
                first["recommended_artists"],
            )
        ]
        query_pair = normalized_track_artist_pair(query)
        no_self = (
            seed_index not in first["recommended_model_index"].tolist()
            and str(query["id"]) not in first["recommended_id"].astype(str).tolist()
            and query_pair not in output_pairs
        )
        no_normalized_duplicates = len(output_pairs) == len(set(output_pairs))
        exact_top_n = len(first) == 10
        finite_similarity = bool(np.isfinite(first["similarity"]).all())
        consecutive_rank = first["rank"].tolist() == list(range(1, 11))
        deterministic = first.equals(repeated)
        passed = all(
            [
                no_self,
                no_normalized_duplicates,
                exact_top_n,
                finite_similarity,
                consecutive_rank,
                deterministic,
            ]
        )
        validation_rows.append(
            {
                "seed_model_index": seed_index,
                "seed_id": str(query["id"]),
                "seed_name": query["name"],
                "seed_artists": query["artists"],
                "requested_top_n": 10,
                "self_match_free": no_self,
                "normalized_duplicate_free": no_normalized_duplicates,
                "exact_top_n": exact_top_n,
                "finite_similarity": finite_similarity,
                "consecutive_rank": consecutive_rank,
                "deterministic": deterministic,
                "passed": passed,
            }
        )
        examples = first.copy()
        examples.insert(0, "seed_artists", query["artists"])
        examples.insert(0, "seed_name", query["name"])
        examples.insert(0, "seed_id", str(query["id"]))
        examples.insert(0, "seed_model_index", seed_index)
        example_parts.append(examples)

    recommendation_examples = pd.concat(example_parts, ignore_index=True)
    recommendation_validation = pd.DataFrame(validation_rows)
    if len(recommendation_examples) != 50:
        raise AssertionError("Five Top-10 seeds must produce exactly 50 example rows.")
    if len(recommendation_validation) != 5:
        raise AssertionError("Recommendation validation must contain five seed rows.")
    if not recommendation_validation["passed"].all():
        raise AssertionError(
            "One or more five-seed recommendation checks failed:\n"
            + recommendation_validation.to_string(index=False)
        )

    recommendation_examples.to_csv(
        table_dir / "recommendation_examples.csv",
        index=False,
    )
    recommendation_validation.to_csv(
        table_dir / "recommendation_validation.csv",
        index=False,
    )
    return recommendation_examples, recommendation_validation


def _write_model_artifacts(
    output_dir: Path,
    best_model: Pipeline,
    catalog: pd.DataFrame,
    scaler: StandardScaler,
    neighbors: NearestNeighbors,
    feature_order: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, output_dir / "best_popularity_model.joblib")
    joblib.dump(scaler, output_dir / "recommender_scaler.joblib")
    joblib.dump(neighbors, output_dir / "nearest_neighbors_recommender.joblib")
    (output_dir / "recommender_features.json").write_text(
        json.dumps(feature_order, indent=2),
        encoding="utf-8",
    )
    catalog.to_csv(
        output_dir / "recommender_catalog.csv",
        index=False,
        encoding="utf-8-sig",
    )


def _relative_artifacts(root: Path, paths: list[Path]) -> list[str]:
    artifacts = []
    for path in paths:
        try:
            artifacts.append(path.resolve().relative_to(root.resolve()).as_posix())
        except ValueError:
            artifacts.append(str(path.resolve()))
    return artifacts


def run_workflow(
    project_root: Path,
    generated_output_dir: Path,
    *,
    rebuild_models: bool,
    overwrite_accepted_models: bool,
) -> dict[str, Any]:
    """Run the complete notebook analysis and return key in-memory results."""
    started_at = datetime.now(timezone.utc)
    timer_start = perf_counter()
    project_root = Path(project_root).resolve()
    generated_output_dir = Path(generated_output_dir).resolve()
    data_dir = project_root / "data"
    model_dir = project_root / "models"
    table_dir, figure_dir = _prepare_output_directories(generated_output_dir)

    datasets, tracks = _load_and_validate_datasets(data_dir)
    tables = _save_analysis_tables(datasets, tracks, table_dir)
    _save_analysis_visuals(tracks, tables, figure_dir)

    regression_metrics, fitted_models, prediction_sets = (
        fit_regression_experiments(tracks)
    )
    best_row, best_model = _save_regression_outputs(
        regression_metrics,
        fitted_models,
        prediction_sets,
        table_dir,
        figure_dir,
    )

    expected_best = ("Extended", "Linear Regression")
    actual_best = (str(best_row["feature_set"]), str(best_row["model"]))
    if actual_best != expected_best:
        raise AssertionError(f"Unexpected unrounded-R2 best model: {actual_best}")

    if not rebuild_models:
        accepted_best_model = joblib.load(
            model_dir / "best_popularity_model.joblib"
        )
        if int(getattr(accepted_best_model, "n_features_in_", -1)) != len(
            REGRESSION_EXTENDED_FEATURES
        ):
            raise AssertionError(
                "The accepted popularity model does not use 14 extended features."
            )

    catalog, scaler, neighbors, feature_order = _load_or_fit_recommender(
        tracks,
        model_dir,
        rebuild_models=rebuild_models,
    )
    _validate_recommender_contract(catalog, scaler, neighbors, feature_order)
    recommendation_examples, recommendation_validation = (
        _save_recommendation_outputs(
            catalog,
            scaler,
            neighbors,
            feature_order,
            table_dir,
        )
    )

    model_artifact_dir: Path | None = None
    if rebuild_models:
        model_artifact_dir = (
            model_dir
            if overwrite_accepted_models
            else generated_output_dir / "model_artifacts"
        )
        if (
            model_artifact_dir.resolve() == model_dir.resolve()
            and not overwrite_accepted_models
        ):
            raise PermissionError(
                "Writing accepted models requires "
                "OVERWRITE_ACCEPTED_MODELS=True."
            )
        _write_model_artifacts(
            model_artifact_dir,
            best_model,
            catalog,
            scaler,
            neighbors,
            feature_order,
        )

    actual_tables = sorted(path.name for path in table_dir.glob("*.csv"))
    actual_visuals = sorted(
        path.name
        for path in figure_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".html"}
    )
    if actual_tables != sorted(TABLE_FILENAMES):
        raise AssertionError(
            f"Unexpected table inventory. Actual: {actual_tables}"
        )
    if actual_visuals != sorted(VISUAL_FILENAMES):
        raise AssertionError(
            f"Unexpected visual inventory. Actual: {actual_visuals}"
        )

    report_paths = (
        [table_dir / name for name in TABLE_FILENAMES]
        + [figure_dir / name for name in VISUAL_FILENAMES]
        + [generated_output_dir / "run_summary.json"]
    )
    accepted_artifacts_checked = [
        model_dir / name for name in MODEL_FILENAMES
    ] if not rebuild_models else []
    rebuilt_artifacts = (
        [model_artifact_dir / name for name in MODEL_FILENAMES]
        if model_artifact_dir is not None
        else []
    )

    completed_at = datetime.now(timezone.utc)
    summary = {
        "run_started_utc": started_at.isoformat(),
        "run_completed_utc": completed_at.isoformat(),
        "duration_seconds": perf_counter() - timer_start,
        "dataset_dimensions": {
            name: {
                "rows": int(len(frame)),
                "columns": int(frame.shape[1]),
            }
            for name, frame in datasets.items()
        },
        "tables_created": len(actual_tables),
        "visuals_created": len(actual_visuals),
        "regression_metrics": [
            {
                "feature_set": str(row["feature_set"]),
                "model": str(row["model"]),
                "MAE": float(row["MAE"]),
                "RMSE": float(row["RMSE"]),
                "R2": float(row["R2"]),
            }
            for _, row in regression_metrics.iterrows()
        ],
        "best_model": {
            "feature_set": actual_best[0],
            "model": actual_best[1],
            "R2_unrounded": float(best_row["R2"]),
        },
        "feature_order": feature_order,
        "five_seed_validation_status": [
            {
                "seed_model_index": int(row["seed_model_index"]),
                "seed_name": str(row["seed_name"]),
                "passed": bool(row["passed"]),
            }
            for _, row in recommendation_validation.iterrows()
        ],
        "five_seed_validation_passed": bool(
            recommendation_validation["passed"].all()
        ),
        "artifacts": _relative_artifacts(project_root, report_paths),
        "accepted_artifacts_checked": _relative_artifacts(
            project_root,
            accepted_artifacts_checked,
        ),
        "rebuilt_model_artifacts": _relative_artifacts(
            project_root,
            rebuilt_artifacts,
        ),
        "REBUILD_MODELS": bool(rebuild_models),
        "OVERWRITE_ACCEPTED_MODELS": bool(overwrite_accepted_models),
    }
    (generated_output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Loaded and validated {len(datasets)} datasets.")
    print("Calculated all four regression experiments from fit/predict.")
    print(
        "Best model by unrounded R²: "
        f"{actual_best[0]} + {actual_best[1]} "
        f"({float(best_row['R2']):.12f})"
    )
    print("Five-seed Top-10 recommendation validation passed.")
    print(
        f"Created {len(actual_tables)} tables, {len(actual_visuals)} visuals, "
        "and run_summary.json."
    )

    return {
        "datasets": datasets,
        "tracks": tracks,
        "tables": tables,
        "regression_metrics": regression_metrics,
        "fitted_regression_models": fitted_models,
        "regression_predictions": prediction_sets,
        "best_row": best_row,
        "best_model": best_model,
        "recommender_catalog": catalog,
        "recommender_scaler": scaler,
        "recommender_neighbors": neighbors,
        "recommender_feature_order": feature_order,
        "recommendation_examples": recommendation_examples,
        "recommendation_validation": recommendation_validation,
        "run_summary": summary,
    }
