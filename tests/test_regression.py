from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from python.spotify_workflow import (
    ACCEPTED_METRICS,
    METRIC_ATOL,
    REGRESSION_EXTENDED_FEATURES,
    fit_regression_experiments,
)

from conftest import PROJECT_ROOT


def test_regression_metrics_match_accepted_values_from_real_predictions():
    tracks = pd.read_csv(PROJECT_ROOT / "data" / "data_clean.csv")
    metrics, fitted_models, prediction_sets = fit_regression_experiments(tracks)

    assert metrics[["feature_set", "model"]].to_dict("records") == (
        ACCEPTED_METRICS[["feature_set", "model"]].to_dict("records")
    )
    assert np.allclose(
        metrics[["MAE", "RMSE", "R2"]].to_numpy(),
        ACCEPTED_METRICS[["MAE", "RMSE", "R2"]].to_numpy(),
        rtol=0,
        atol=METRIC_ATOL,
    )
    assert len(fitted_models) == 4
    assert len(prediction_sets) == 4

    for key, pipeline in fitted_models.items():
        assert isinstance(pipeline, Pipeline)
        assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
        if key[1] == "Ridge Regression":
            assert isinstance(pipeline.named_steps["model"], Ridge)
            assert pipeline.named_steps["model"].alpha == 10.0

    best = metrics.loc[metrics["R2"].idxmax()]
    assert (best["feature_set"], best["model"]) == (
        "Extended",
        "Linear Regression",
    )
    assert fitted_models[("Extended", "Linear Regression")].n_features_in_ == len(
        REGRESSION_EXTENDED_FEATURES
    )
