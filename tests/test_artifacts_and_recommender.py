from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from streamlit_app import (
    CATALOG_COLUMNS,
    EXPECTED_CATALOG_ROWS,
    RECOMMENDER_FEATURES,
    RecommenderArtifacts,
    normalized_track_artist_pair,
    recommend_tracks,
    resolve_catalog_track,
)


def test_artifact_schema_and_model_catalog_alignment(artifacts):
    assert [field.name for field in dataclasses.fields(RecommenderArtifacts)] == [
        "scaler",
        "neighbors",
        "features",
        "catalog",
    ]
    assert artifacts.features == RECOMMENDER_FEATURES
    assert artifacts.catalog.columns.tolist() == CATALOG_COLUMNS
    assert len(artifacts.catalog) == EXPECTED_CATALOG_ROWS
    assert np.array_equal(
        artifacts.catalog["_model_index"].to_numpy(),
        np.arange(EXPECTED_CATALOG_ROWS),
    )
    assert artifacts.neighbors.n_samples_fit_ == EXPECTED_CATALOG_ROWS
    assert artifacts.neighbors.n_features_in_ == len(RECOMMENDER_FEATURES)
    assert artifacts.scaler.n_features_in_ == len(RECOMMENDER_FEATURES)


@pytest.mark.parametrize("top_n", [3, 10, 15])
def test_exact_top_n_without_self_or_normalized_duplicates(artifacts, top_n):
    seed_index = 19611
    seed = resolve_catalog_track(artifacts.catalog, model_index=seed_index)
    recommendations = recommend_tracks(
        artifacts,
        model_index=seed_index,
        top_n=top_n,
    )

    assert len(recommendations) == top_n
    assert recommendations["rank"].tolist() == list(range(1, top_n + 1))
    assert seed_index not in recommendations["recommended_model_index"].tolist()
    assert str(seed["id"]) not in recommendations["recommended_id"].tolist()
    assert np.isfinite(recommendations["similarity"]).all()

    seed_pair = normalized_track_artist_pair(seed)
    output_pairs = [
        (
            str(name).strip().casefold(),
            str(artists).strip().casefold(),
        )
        for name, artists in zip(
            recommendations["recommended_name"],
            recommendations["recommended_artists"],
        )
    ]
    assert seed_pair not in output_pairs
    assert len(output_pairs) == len(set(output_pairs))


def test_recommendations_are_deterministic(artifacts):
    first = recommend_tracks(artifacts, model_index=19611, top_n=10)
    second = recommend_tracks(artifacts, model_index=19611, top_n=10)
    assert first.equals(second)
