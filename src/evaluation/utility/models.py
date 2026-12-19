"""Shared feature preparation, classifiers, and scoring for utility evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SPECIAL_VALUES = {"", "NA", "N/A", "NULL", "null", "Exempt"}
DEFAULT_EXCLUSIONS = {
    "lei", "census_tract", "action_taken", "loanapproved", "purchaser_type",
    "denial_reason-1", "denial_reason-2", "denial_reason-3", "denial_reason-4",
}
HMDA_NUMERIC_FIELDS = {
    "activity_year", "loan_amount", "loan_to_value_ratio", "interest_rate", "rate_spread",
    "total_loan_costs", "total_points_and_fees", "origination_charges", "discount_points",
    "lender_credits", "loan_term", "prepayment_penalty_term", "intro_rate_period",
    "property_value", "income", "tract_population", "tract_minority_population_percent",
    "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
    "tract_owner_occupied_units", "tract_one_to_four_family_homes", "tract_median_age_of_housing_units",
}


def _clean_numeric(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().mask(lambda x: x.isin(SPECIAL_VALUES))
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def select_features(
    real_train: pd.DataFrame,
    synthetic: pd.DataFrame,
    real_test: pd.DataFrame,
    target: str,
    *,
    excluded: set[str] | None = None,
    numeric_override: list[str] | None = None,
    categorical_override: list[str] | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Select shared predictors and infer types from real training data.

    Optional type overrides come from a reviewed dataset schema. If omitted,
    mostly numeric fields with more than 20 observed values are numeric; small
    numeric code sets remain categorical.
    """
    excluded_fields = DEFAULT_EXCLUSIONS | (excluded or set()) | {target}
    shared = [c for c in real_train.columns if c in synthetic and c in real_test and c not in excluded_fields]
    numeric: list[str] = []
    categorical: list[str] = []
    for field in shared:
        if numeric_override is not None or categorical_override is not None:
            if numeric_override and field in numeric_override:
                numeric.append(field)
            elif categorical_override is None or field in categorical_override:
                categorical.append(field)
            continue
        if target == "action_taken" and field in HMDA_NUMERIC_FIELDS:
            numeric.append(field)
            continue
        if target == "action_taken":
            categorical.append(field)
            continue
        parsed = _clean_numeric(real_train[field])
        observed = real_train[field].astype(str).str.strip().ne("") & ~real_train[field].astype(str).isin(SPECIAL_VALUES)
        parse_rate = float(parsed[observed].notna().mean()) if observed.any() else 0.0
        cardinality = int(parsed.nunique(dropna=True))
        if parse_rate >= .95 and cardinality > 20:
            numeric.append(field)
        else:
            categorical.append(field)

    # Drop predictors with no usable variation in any of the three inputs.
    kept: list[str] = []
    for field in numeric + categorical:
        combined = pd.concat([real_train[field], synthetic[field], real_test[field]], ignore_index=True).astype(str)
        if combined.nunique(dropna=False) > 1:
            kept.append(field)
    numeric = [c for c in numeric if c in kept]
    categorical = [c for c in categorical if c in kept]
    return kept, numeric, categorical, sorted(excluded_fields)


def prepare_x(frame: pd.DataFrame, features: list[str], numeric_fields: list[str]) -> pd.DataFrame:
    x = frame[features].copy()
    for field in numeric_fields:
        x[field] = _clean_numeric(x[field])
    for field in features:
        if field not in numeric_fields:
            x[field] = x[field].astype(str).replace({"": "__MISSING__", "NA": "__MISSING__", "Exempt": "__MISSING__"})
    return x


def make_estimators(seed: int) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=seed),
        "svm": SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed),
    }


def fit_model(estimator: Any, x: pd.DataFrame, y: pd.Series, numeric_fields: list[str]) -> Any:
    categorical = [c for c in x.columns if c not in numeric_fields]
    transformers = []
    if numeric_fields:
        transformers.append(("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric_fields))
    if categorical:
        transformers.append(("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="__MISSING__"), OneHotEncoder(handle_unknown="ignore", min_frequency=2)), categorical))
    model = make_pipeline(ColumnTransformer(transformers), estimator)
    model.fit(x, y)
    return model


def score_model(model: Any, x: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, recall_score, roc_auc_score

    predictions = model.predict(x)
    scores = model.predict_proba(x)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y, scores)) if y.nunique() == 2 else math.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "accuracy": float(accuracy_score(y, predictions)),
        "denied_recall": float(recall_score(y, predictions, pos_label=0, zero_division=0)),
        "approved_recall": float(recall_score(y, predictions, pos_label=1, zero_division=0)),
        "true_denied": int(tn), "denied_predicted_approved": int(fp),
        "approved_predicted_denied": int(fn), "true_approved": int(tp),
    }
