"""Train on real data and compare real versus synthetic test performance."""

from __future__ import annotations

import pandas as pd

from .models import fit_model, make_estimators, prepare_x, score_model


def run_trts(
    real_train: pd.DataFrame,
    real_test: pd.DataFrame,
    synthetic: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    y_synthetic: pd.Series,
    features: list[str],
    numeric_fields: list[str],
    seed: int,
) -> list[dict]:
    n = min(len(real_train), len(synthetic))
    real_sample = real_train.sample(n=n, random_state=seed)
    train_y = y_train.loc[real_sample.index]
    x_train = prepare_x(real_sample, features, numeric_fields)
    x_real_test = prepare_x(real_test, features, numeric_fields)
    x_synthetic = prepare_x(synthetic, features, numeric_fields)
    rows = []
    for model_name in make_estimators(seed):
        model = fit_model(make_estimators(seed)[model_name], x_train, train_y, numeric_fields)
        rows.append({"direction": "TRTS", "model": model_name, "training_source": "size_matched_real_train",
                     "test_source": "real_test", "train_rows": len(train_y), "test_rows": len(y_test),
                     **score_model(model, x_real_test, y_test)})
        rows.append({"direction": "TRTS", "model": model_name, "training_source": "size_matched_real_train",
                     "test_source": "synthetic_test", "train_rows": len(train_y), "test_rows": len(y_synthetic),
                     **score_model(model, x_synthetic, y_synthetic)})
    return rows
