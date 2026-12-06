"""Train-on-synthetic, test-on-real predictive utility evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


SPECIAL_TOKENS = {"", "NA", "N/A", "NULL", "null", "Exempt", "1111", "9999"}


def _numeric(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().mask(lambda x: x.isin(SPECIAL_TOKENS))
    parsed = pd.to_numeric(values, errors="coerce")
    return parsed.where(np.isfinite(parsed))


def _prepare_features(
    frame: pd.DataFrame,
    feature_fields: list[str],
    numeric_fields: set[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    x = frame[feature_fields].copy()
    numeric = [field for field in feature_fields if field in numeric_fields]
    categorical = [field for field in feature_fields if field not in numeric]
    for column in numeric:
        x[column] = _numeric(x[column])
        x[column + "__missing"] = x[column].isna().astype(str)
        categorical.append(column + "__missing")
    for column in categorical:
        x[column] = x[column].astype(str).replace("", "__EMPTY__")
    return x, numeric, categorical


def _configured_features(schema: dict[str, Any]) -> tuple[list[str], set[str]]:
    groups = schema["field_groups"]
    tstr_config = schema["tstr"]
    numeric = list(groups["numeric_measurements"])
    categorical = list(dict.fromkeys(groups["categorical_or_ordinal"] + groups["identifiers_and_geography"]))
    all_predictors = list(dict.fromkeys(numeric + categorical))
    target = tstr_config["target"]
    excluded = set(groups.get("identifier_or_high_cardinality", []))
    excluded.update(tstr_config.get("exclude_features", []))
    excluded.add(target)
    selected = tstr_config.get("features")
    features = [field for field in (selected if selected else all_predictors) if field in all_predictors and field not in excluded]
    return features, set(numeric)


def calculate_tstr(
    real_train: pd.DataFrame,
    synth: pd.DataFrame,
    test: pd.DataFrame,
    schema: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Compare synthetic-trained and real-trained classifiers on one real test set.

    The predictor pool comes from the schema's numeric and categorical field
    groups. Identifiers, the target, and schema-declared leakage fields are
    excluded. Inputs may contain a subset; coverage is recorded in each result.
    """
    config = schema["tstr"]
    target = config["target"]
    mapping = {str(k): int(v) for k, v in config["mapping"].items()}
    configured_features, numeric_fields = _configured_features(schema)
    features = [field for field in configured_features if field in real_train and field in synth and field in test]
    missing_features = [field for field in configured_features if field not in real_train or field not in synth or field not in test]
    if not features:
        raise ValueError("TSTR has no configured predictor columns shared by real train, synthetic, and real test inputs")

    rows: list[dict[str, Any]] = []
    for source_name, source in (("real_train", real_train), ("synthetic_train", synth)):
        if target not in source or target not in test:
            raise ValueError(f"TSTR target field {target!r} is missing")
        train_y = source[target].astype(str).map(mapping)
        test_y = test[target].astype(str).map(mapping)
        train_mask, test_mask = train_y.notna(), test_y.notna()
        train_y = train_y[train_mask].astype(int)
        test_y = test_y[test_mask].astype(int)
        base = {
            "source": source_name,
            "configured_features": len(configured_features),
            "features_used": len(features),
            "feature_coverage": f"{len(features)}/{len(configured_features)}",
            "omitted_feature_count": len(missing_features),
            "features": ";".join(features),
        }
        if train_y.nunique() != 2 or test_y.nunique() != 2:
            rows.append({**base, "status": "both_target_classes_required", "auc": math.nan})
            continue
        x_train, numeric_columns, categorical_columns = _prepare_features(source.loc[train_mask], features, numeric_fields)
        x_test, _, _ = _prepare_features(test.loc[test_mask], features, numeric_fields)
        estimators = [
            ("logistic", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
            ("random_forest", RandomForestClassifier(n_estimators=120, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=seed)),
        ]
        for model_name, estimator in estimators:
            transformers = []
            if numeric_columns:
                transformers.append(("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RobustScaler()), numeric_columns))
            if categorical_columns:
                transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns))
            model = make_pipeline(ColumnTransformer(transformers), estimator)
            model.fit(x_train, train_y)
            scores = model.predict_proba(x_test)[:, 1]
            predictions = (scores >= .5).astype(int)
            rows.append({
                **base,
                "model": model_name,
                "status": "ok",
                "train_rows": len(train_y),
                "test_rows": len(test_y),
                "auc": float(roc_auc_score(test_y, scores)),
                "balanced_accuracy": float(balanced_accuracy_score(test_y, predictions)),
                "approved_recall": float(recall_score(test_y, predictions, pos_label=1, zero_division=0)),
                "denied_recall": float(recall_score(test_y, predictions, pos_label=0, zero_division=0)),
            })
    return pd.DataFrame(rows)
