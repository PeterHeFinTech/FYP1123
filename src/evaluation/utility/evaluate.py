"""Run TSTR and TRTS utility comparisons for real and synthetic tabular data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .models import select_features
from .report import write_report
from .tstr import run_tstr
from .trts import run_trts

PACKAGE = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE.parents[2]
DEFAULT_REAL = PROJECT_ROOT.parent / "temp" / "hmda_2024_delaware.csv"


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty or frame.columns.duplicated().any():
        raise ValueError(f"Input is empty or has duplicate column names: {path}")
    return frame


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _map_target(frame: pd.DataFrame, target: str, positive: set[str], negative: set[str]) -> tuple[pd.DataFrame, pd.Series]:
    if target not in frame:
        raise ValueError(f"Target field {target!r} is absent")
    labels = frame[target].astype(str).str.strip().map({**{value: 1 for value in positive}, **{value: 0 for value in negative}})
    keep = labels.notna()
    return frame.loc[keep].copy(), labels.loc[keep].astype(int)


def evaluate_utility(
    real_path: str | Path,
    synthetic_path: str | Path,
    *,
    output_dir: str | Path,
    target: str = "action_taken",
    positive_values: tuple[str, ...] = ("1", "2"),
    negative_values: tuple[str, ...] = ("3",),
    test_size: float = .2,
    seed: int = 1130,
    exclude_fields: tuple[str, ...] = (),
    numeric_fields: list[str] | None = None,
    categorical_fields: list[str] | None = None,
    reference_description: str = "Original HMDA population; generator exposure must be declared",
) -> Path:
    real_file = Path(real_path).expanduser().resolve()
    synthetic_file = Path(synthetic_path).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    if not 0 < test_size < .5:
        raise ValueError("test_size must be between 0 and 0.5")
    real = _read(real_file)
    synthetic = _read(synthetic_file)
    positive, negative = set(positive_values), set(negative_values)
    if positive & negative:
        raise ValueError("Positive and negative target values must be disjoint")
    real, y = _map_target(real, target, positive, negative)
    synthetic, y_synthetic = _map_target(synthetic, target, positive, negative)
    train_idx, test_idx = train_test_split(
        real.index, test_size=test_size, random_state=seed, stratify=y,
    )
    real_train, real_test = real.loc[train_idx], real.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    if y_train.nunique() != 2 or y_test.nunique() != 2 or y_synthetic.nunique() != 2:
        raise ValueError("Real train, real test, and synthetic data must each contain both mapped target classes")
    features, numeric, categorical, excluded = select_features(
        real_train, synthetic, real_test, target,
        excluded=set(exclude_fields), numeric_override=numeric_fields,
        categorical_override=categorical_fields,
    )
    if not features:
        raise ValueError("No usable predictor fields are shared across the three inputs")

    rows = run_tstr(real_train, real_test, synthetic, y_train, y_test, y_synthetic, features, numeric, seed)
    rows.extend(run_trts(real_train, real_test, synthetic, y_train, y_test, y_synthetic, features, numeric, seed))
    out.mkdir(parents=True)
    coverage = f"{len(features)} of {len(real.columns) - 1} original non-target columns shared and eligible"
    write_report(rows, out, f"{target} ({','.join(sorted(positive))} vs {','.join(sorted(negative))})", len(features), coverage)

    protocol: dict[str, Any] = {
        "target": target, "positive_values": sorted(positive), "negative_values": sorted(negative),
        "test_size": test_size, "split_seed": seed, "split_method": "stratified random split of the supplied original real dataset",
        "real_rows_after_target_mapping": len(real), "real_train_rows": len(real_train), "real_test_rows": len(real_test),
        "synthetic_rows_after_target_mapping": len(synthetic), "training_rows_per_direction": min(len(real_train), len(synthetic)),
        "predictors": features, "numeric_predictors": numeric, "categorical_predictors": categorical,
        "excluded_fields": excluded, "models": ["logistic_regression", "random_forest", "svm"],
        "real_path": str(real_file), "real_sha256": _hash(real_file),
        "synthetic_path": str(synthetic_file), "synthetic_sha256": _hash(synthetic_file),
        "reference_description": reference_description,
        "limitations": [
            "The seed makes the split reproducible; the split is derived anew from the supplied original CSV.",
            "If the synthetic generator saw real rows assigned to the evaluation holdout, TSTR is not an independent generalization estimate.",
            "Automatic numeric/categorical inference is heuristic; provide reviewed field lists for code-heavy schemas.",
            "No hyperparameter tuning is performed; the reported model settings are fixed defaults.",
        ],
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    summary = {
        "direction_model_rows": len(rows), "feature_count": len(features), "feature_coverage": coverage,
        "seed": seed, "test_size": test_size,
        "direction_summaries": pd.DataFrame(rows).groupby(["direction", "model"], as_index=False)[["auc", "balanced_accuracy"]].mean().to_dict("records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, default=DEFAULT_REAL)
    parser.add_argument("--synthetic", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--target", default="action_taken")
    parser.add_argument("--positive-values", default="1,2")
    parser.add_argument("--negative-values", default="3")
    parser.add_argument("--test-size", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=1130)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--numeric-fields", help="Comma-separated reviewed numeric predictor fields")
    parser.add_argument("--categorical-fields", help="Comma-separated reviewed categorical predictor fields")
    parser.add_argument("--reference-description", default="Original HMDA population; generator exposure must be declared")
    args = parser.parse_args()
    if bool(args.numeric_fields) != bool(args.categorical_fields):
        parser.error("--numeric-fields and --categorical-fields must be provided together")
    try:
        out = evaluate_utility(
            args.real, args.synthetic, output_dir=args.out, target=args.target,
            positive_values=tuple(v for v in args.positive_values.split(",") if v),
            negative_values=tuple(v for v in args.negative_values.split(",") if v),
            test_size=args.test_size, seed=args.seed, exclude_fields=tuple(args.exclude),
            numeric_fields=[v for v in args.numeric_fields.split(",") if v] if args.numeric_fields else None,
            categorical_fields=[v for v in args.categorical_fields.split(",") if v] if args.categorical_fields else None,
            reference_description=args.reference_description,
        )
    except (OSError, ValueError, KeyError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Utility report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
