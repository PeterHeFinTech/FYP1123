"""Train on synthetic data and test on real held-out rows."""

from __future__ import annotations

import pandas as pd

from .models import fit_model, make_estimators, prepare_x, score_model


def run_tstr(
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
    real_y_sample = y_train.loc[real_sample.index]
    x_test = prepare_x(real_test, features, numeric_fields)
    rows = []
    for model_name in make_estimators(seed):
        for source, train_frame, train_y in (
            ("synthetic_train", synthetic, y_synthetic),
            ("size_matched_real_train", real_sample, real_y_sample),
        ):
            estimator = make_estimators(seed)[model_name]
            x_train = prepare_x(train_frame, features, numeric_fields)
            model = fit_model(estimator, x_train, train_y, numeric_fields)
            rows.append({"direction": "TSTR", "model": model_name, "training_source": source,
                         "test_source": "real_test", "train_rows": len(train_y), "test_rows": len(y_test),
                         **score_model(model, x_test, y_test)})
    return rows
