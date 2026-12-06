"""Whole-table real-vs-synthetic distinguishability evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


SPECIAL_TOKENS = {"", "NA", "N/A", "NULL", "null", "Exempt", "1111", "9999"}


def _numeric(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().mask(lambda x: x.isin(SPECIAL_TOKENS))
    parsed = pd.to_numeric(values, errors="coerce")
    return parsed.where(np.isfinite(parsed))


def calculate_detector(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    schema: dict[str, Any],
    rows_per_source: int,
    seed: int,
) -> pd.DataFrame:
    """Train classifiers to distinguish real from synthetic rows.

    A size-matched real-vs-real comparison is included when enough reference
    rows are available. The returned table contains both comparisons.
    """
    groups = schema["field_groups"]
    numeric = list(groups["numeric_measurements"])
    categorical = list(dict.fromkeys(groups["categorical_or_ordinal"] + groups["identifiers_and_geography"]))
    identifiers = set(groups.get("identifier_or_high_cardinality", []))
    excluded = identifiers | set(groups.get("exclude_from_default_distribution_figures", []))
    features = [c for c in numeric + categorical if c in real and c in synth and c not in excluded]
    features = [c for c in features if pd.concat([real[c], synth[c]]).nunique(dropna=False) > 1]
    if not features:
        return pd.DataFrame([{"model": "unavailable", "status": "no_usable_features", "auc": math.nan}])

    n = min(rows_per_source, len(real), len(synth))
    r = real.sample(n=n, random_state=seed).reset_index(drop=True)
    s = synth.sample(n=n, random_state=seed).reset_index(drop=True)
    combined = pd.concat([r[features], s[features]], ignore_index=True).astype(str)
    labels = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    groups = pd.util.hash_pandas_object(combined, index=False).to_numpy()
    try:
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.3, random_state=seed).split(combined, labels, groups))
    except ValueError:
        return pd.DataFrame([{"model": name, "status": "insufficient_unique_rows", "auc": math.nan} for name in ("logistic", "random_forest")])
    if len(np.unique(labels[train])) < 2 or len(np.unique(labels[test])) < 2:
        return pd.DataFrame([{"model": name, "status": "insufficient_classes_after_group_split", "auc": math.nan} for name in ("logistic", "random_forest")])

    x = combined
    numeric_columns = [c for c in numeric if c in features]
    categorical_columns = [c for c in features if c not in numeric_columns]
    for column in numeric_columns:
        x[column] = _numeric(x[column])
    estimators = [
        ("logistic", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ("random_forest", RandomForestClassifier(n_estimators=120, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=seed)),
    ]
    results: list[dict[str, Any]] = []

    def fit_and_score(data: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray, comparison: str) -> None:
        for name, estimator in estimators:
            transformers = []
            if numeric_columns:
                transformers.append(("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RobustScaler()), numeric_columns))
            if categorical_columns:
                transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns))
            model = make_pipeline(ColumnTransformer(transformers), estimator)
            model.fit(data.iloc[tr], y[tr])
            score = model.predict_proba(data.iloc[te])[:, 1]
            results.append({
                "model": name,
                "comparison": comparison,
                "auc": float(roc_auc_score(y[te], score)),
                "status": "ok",
                "rows_per_source": n,
                "features": len(features),
                "train_rows": len(tr),
                "test_rows": len(te),
            })

    fit_and_score(x, labels, train, test, "real_vs_synthetic")

    # Calibration baseline: two disjoint real samples with the same feature set.
    if len(real) >= 2 * n:
        rr = real.sample(n=2 * n, random_state=seed).reset_index(drop=True)
        real_combined = pd.concat([rr.iloc[:n][features], rr.iloc[n:][features]], ignore_index=True).astype(str)
        real_labels = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
        real_groups = pd.util.hash_pandas_object(real_combined, index=False).to_numpy()
        try:
            tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.3, random_state=seed).split(real_combined, real_labels, real_groups))
            for column in numeric_columns:
                real_combined[column] = _numeric(real_combined[column])
            fit_and_score(real_combined, real_labels, tr, te, "real_vs_real")
        except ValueError:
            pass

    return pd.DataFrame(results)
