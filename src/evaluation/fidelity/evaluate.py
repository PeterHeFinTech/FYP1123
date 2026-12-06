"""Compare a real HMDA reference with synthetic data and render a fidelity report."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance
from .metrics import calculate_detector, calculate_tstr
from .template_builder import DEFAULT_SCHEMA


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_TEMPLATE = PACKAGE_DIR / "templates" / "hmda_report.md.j2"
DEFAULT_OUT = PACKAGE_DIR.parents[2] / "outputs/evaluation/fidelity"
SPECIAL_TOKENS = {"", "NA", "N/A", "NULL", "null", "Exempt", "1111", "9999"}
ACTION_TO_APPROVAL = {"1": 1, "2": 1, "3": 0}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError(f"CSV has no data rows: {path}")
    if frame.columns.duplicated().any():
        repeated = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate column names in {path}: {repeated}")
    return frame


def _numeric(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip()
    values = values.mask(values.isin(SPECIAL_TOKENS))
    parsed = pd.to_numeric(values, errors="coerce")
    return parsed.where(np.isfinite(parsed))


def _tv(a: pd.Series, b: pd.Series) -> float:
    pa = a.astype(str).value_counts(normalize=True)
    pb = b.astype(str).value_counts(normalize=True)
    keys = pa.index.union(pb.index)
    return float((pa.reindex(keys, fill_value=0) - pb.reindex(keys, fill_value=0)).abs().sum() / 2)


def _approval_rate(actions: pd.Series) -> float:
    mapped = actions.astype(str).map(ACTION_TO_APPROVAL).dropna()
    return float(mapped.mean()) if len(mapped) else math.nan


def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if pd.isna(value):
        return None
    return value


def _schema_fields(schema: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    groups = schema["field_groups"]
    numeric = list(groups["numeric_measurements"])
    categorical = list(dict.fromkeys(
        groups["categorical_or_ordinal"] + groups["identifiers_and_geography"]
    ))
    identifier = list(groups.get("identifier_or_high_cardinality", []))
    return numeric, categorical, identifier


def validate_inputs(real: pd.DataFrame, synth: pd.DataFrame, schema: dict[str, Any]) -> dict[str, Any]:
    graphs = schema["default_report_graphs"]
    required = set(graphs["numeric_marginals"] + graphs["categorical_marginals"])
    required.update(field for pair in graphs["relationship_pairs"] for field in pair)
    required.add("action_taken")
    missing_real = sorted(required - set(real.columns))
    missing_synth = sorted(required - set(synth.columns))
    if missing_real or missing_synth:
        raise ValueError(f"Missing required fields; real={missing_real}; synthetic={missing_synth}")
    numeric, categorical, identifiers = _schema_fields(schema)
    return {
        "real_rows": len(real),
        "synthetic_rows": len(synth),
        "real_columns": len(real.columns),
        "synthetic_columns": len(synth.columns),
        "real_missing_schema_fields": sorted(set(schema_fields(schema)) - set(real.columns)),
        "synthetic_missing_schema_fields": sorted(set(schema_fields(schema)) - set(synth.columns)),
        "real_extra_fields": sorted(set(real.columns) - set(schema_fields(schema))),
        "synthetic_extra_fields": sorted(set(synth.columns) - set(schema_fields(schema))),
        "numeric_fields_evaluated": len(set(numeric) & set(real.columns) & set(synth.columns)),
        "categorical_fields_evaluated": len(set(categorical) & set(real.columns) & set(synth.columns)),
        "identifier_fields": identifiers,
        "required_report_fields": sorted(required),
    }


def schema_fields(schema: dict[str, Any]) -> list[str]:
    groups = schema["field_groups"]
    return list(dict.fromkeys(
        groups["numeric_measurements"]
        + groups["categorical_or_ordinal"]
        + groups["identifiers_and_geography"]
    ))


def calculate_marginals(real: pd.DataFrame, synth: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    numeric, categorical, identifiers = _schema_fields(schema)
    excluded = set(schema["field_groups"].get("exclude_from_default_distribution_figures", []))
    rows: list[dict[str, Any]] = []
    for field in numeric:
        if field not in real or field not in synth:
            continue
        r = _numeric(real[field]).dropna()
        s = _numeric(synth[field]).dropna()
        iqr = float(r.quantile(.75) - r.quantile(.25)) if len(r) else math.nan
        distance = float(wasserstein_distance(r, s)) if len(r) and len(s) else math.nan
        rows.append({
            "field": field,
            "kind": "numeric",
            "ks": float(ks_2samp(r, s).statistic) if len(r) and len(s) else math.nan,
            "wasserstein": distance,
            "wasserstein_over_real_iqr": distance / iqr if iqr > 0 else math.nan,
            "real_missing_rate": 1 - len(r) / len(real),
            "synthetic_missing_rate": 1 - len(s) / len(synth),
            "missing_rate_gap": abs(len(r) / len(real) - len(s) / len(synth)),
            "real_valid_n": len(r),
            "synthetic_valid_n": len(s),
            "diagnostic_score": distance / iqr if iqr > 0 else math.nan,
            "default_graph": field in schema["default_report_graphs"]["numeric_marginals"],
            "excluded_from_default_figures": field in excluded,
        })
    for field in categorical:
        if field not in real or field not in synth:
            continue
        r = real[field].astype(str)
        s = synth[field].astype(str)
        tv = _tv(r, s)
        rows.append({
            "field": field,
            "kind": "categorical",
            "tv": tv,
            "unseen_category_fraction": float((~s.isin(set(r.unique()))).mean()),
            "real_missing_rate": float(r.str.strip().eq("").mean()),
            "synthetic_missing_rate": float(s.str.strip().eq("").mean()),
            "missing_rate_gap": abs(float(r.str.strip().eq("").mean()) - float(s.str.strip().eq("").mean())),
            "real_valid_n": len(r),
            "synthetic_valid_n": len(s),
            "diagnostic_score": tv,
            "default_graph": field in schema["default_report_graphs"]["categorical_marginals"],
            "excluded_from_default_figures": field in excluded,
        })
    return pd.DataFrame(rows)


def calculate_relationships(real: pd.DataFrame, synth: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    numeric, _, _ = _schema_fields(schema)
    rows: list[dict[str, Any]] = []
    for left, right in schema["default_report_graphs"]["relationship_pairs"]:
        if left not in real or right not in real or left not in synth or right not in synth:
            continue
        if left in numeric and right in numeric:
            r = pd.DataFrame({left: _numeric(real[left]), right: _numeric(real[right])}).dropna()
            s = pd.DataFrame({left: _numeric(synth[left]), right: _numeric(synth[right])}).dropna()
            r_corr = float(spearmanr(r[left], r[right]).statistic) if len(r) > 2 else math.nan
            s_corr = float(spearmanr(s[left], s[right]).statistic) if len(s) > 2 else math.nan
            gap = abs(r_corr - s_corr) if math.isfinite(r_corr) and math.isfinite(s_corr) else math.nan
            rows.append({"field1": left, "field2": right, "metric": "spearman_absolute_gap", "real": r_corr,
                         "synthetic": s_corr, "value": gap, "real_n": len(r), "synthetic_n": len(s),
                         "diagnostic_score": gap, "status": "ok" if math.isfinite(gap) else "undefined"})
        else:
            r_joint = pd.Series(list(zip(real[left].astype(str), real[right].astype(str))))
            s_joint = pd.Series(list(zip(synth[left].astype(str), synth[right].astype(str))))
            gap = _tv(r_joint, s_joint)
            rows.append({"field1": left, "field2": right, "metric": "joint_category_tv", "real": None,
                         "synthetic": None, "value": gap, "real_n": len(r_joint), "synthetic_n": len(s_joint),
                         "diagnostic_score": gap, "status": "ok"})
    return pd.DataFrame(rows)


def calculate_conditional(real: pd.DataFrame, synth: pd.DataFrame, schema: dict[str, Any], min_group: int) -> pd.DataFrame:
    numeric, _, _ = _schema_fields(schema)
    core_numeric = [f for f in schema["default_report_graphs"]["numeric_marginals"] if f in numeric]
    rows: list[dict[str, Any]] = []
    if "action_taken" in real and "action_taken" in synth:
        for field in core_numeric:
            for action in sorted(set(real.action_taken.astype(str)) | set(synth.action_taken.astype(str))):
                rv = _numeric(real.loc[real.action_taken.astype(str) == action, field]).dropna()
                sv = _numeric(synth.loc[synth.action_taken.astype(str) == action, field]).dropna()
                eligible = min(len(rv), len(sv)) >= min_group
                gap = float(ks_2samp(rv, sv).statistic) if eligible else math.nan
                rows.append({"view": "numeric_fields_by_action_taken", "field": field, "group": action,
                             "metric": "conditional_ks", "real_value": None, "synthetic_value": None,
                             "gap": gap, "real_n": len(rv), "synthetic_n": len(sv), "eligible": eligible,
                             "diagnostic_score": gap})

    if "income" in real and "income" in synth:
        income_r = _numeric(real.income)
        cuts = sorted(set(float(x) for x in income_r.dropna().quantile([.25, .5, .75]).tolist()))
        edges = [-np.inf, *cuts, np.inf]
        labels = [f"Q{i + 1}" for i in range(len(edges) - 1)]
        real_band = pd.cut(income_r, edges, labels=labels, include_lowest=True).astype("string").fillna("missing")
        synth_band = pd.cut(_numeric(synth.income), edges, labels=labels, include_lowest=True).astype("string").fillna("missing")
        for band in labels + ["missing"]:
            rm = real_band.eq(band)
            sm = synth_band.eq(band)
            rn, sn = int(rm.sum()), int(sm.sum())
            rr = _approval_rate(real.loc[rm, "action_taken"]) if "action_taken" in real else math.nan
            sr = _approval_rate(synth.loc[sm, "action_taken"]) if "action_taken" in synth else math.nan
            eligible = min(rn, sn) >= min_group and math.isfinite(rr) and math.isfinite(sr)
            gap = abs(rr - sr) if eligible else math.nan
            rows.append({"view": "action_taken_by_income_band", "field": "action_taken", "group": band,
                         "metric": "approval_rate_absolute_gap", "real_value": rr, "synthetic_value": sr,
                         "gap": gap, "real_n": rn, "synthetic_n": sn, "eligible": eligible,
                         "diagnostic_score": gap})

    if "loan_purpose" in real and "loan_purpose" in synth:
        for purpose in sorted(set(real.loan_purpose.astype(str)) | set(synth.loan_purpose.astype(str))):
            rm = real.loan_purpose.astype(str).eq(purpose)
            sm = synth.loan_purpose.astype(str).eq(purpose)
            rn, sn = int(rm.sum()), int(sm.sum())
            rr = _approval_rate(real.loc[rm, "action_taken"]) if "action_taken" in real else math.nan
            sr = _approval_rate(synth.loc[sm, "action_taken"]) if "action_taken" in synth else math.nan
            eligible = min(rn, sn) >= min_group and math.isfinite(rr) and math.isfinite(sr)
            gap = abs(rr - sr) if eligible else math.nan
            rows.append({"view": "action_taken_by_loan_purpose", "field": "action_taken", "group": purpose,
                         "metric": "approval_rate_absolute_gap", "real_value": rr, "synthetic_value": sr,
                         "gap": gap, "real_n": rn, "synthetic_n": sn, "eligible": eligible,
                         "diagnostic_score": gap})
    return pd.DataFrame(rows)


def _plot_numeric(real: pd.DataFrame, synth: pd.DataFrame, field: str, path: Path) -> None:
    r, s = _numeric(real[field]).dropna(), _numeric(synth[field]).dropna()
    fig, ax = plt.subplots(figsize=(7, 4))
    if len(r): ax.hist(r, bins=40, density=True, alpha=.5, label="Real", color="#315a7d")
    if len(s): ax.hist(s, bins=40, density=True, alpha=.5, label="Synthetic", color="#d2703d")
    ax.set(title=field, xlabel=field, ylabel="Density")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def _plot_categorical(real: pd.DataFrame, synth: pd.DataFrame, field: str, path: Path) -> None:
    r, s = real[field].astype(str).value_counts(normalize=True), synth[field].astype(str).value_counts(normalize=True)
    keys = list(dict.fromkeys(list(r.index[:10]) + list(s.index[:10])))
    values = sorted(set(keys), key=lambda key: max(r.get(key, 0), s.get(key, 0)), reverse=True)[:12]
    x = np.arange(len(values)); width = .38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x-width/2, [r.get(v, 0) for v in values], width, label="Real", color="#315a7d")
    ax.bar(x+width/2, [s.get(v, 0) for v in values], width, label="Synthetic", color="#d2703d")
    ax.set(title=field, ylabel="Proportion", xticks=x, xticklabels=values); ax.tick_params(axis="x", rotation=35)
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def _plot_relationship(real: pd.DataFrame, synth: pd.DataFrame, left: str, right: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for frame, label, color in ((real, "Real", "#315a7d"), (synth, "Synthetic", "#d2703d")):
        x, y = _numeric(frame[left]), _numeric(frame[right]); mask = x.notna() & y.notna()
        if mask.any(): ax.scatter(x[mask], y[mask], s=8, alpha=.3, label=label, color=color)
    ax.set(xlabel=left, ylabel=right, title=f"{left} vs {right}"); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def _plot_largest_gaps(marginals: pd.DataFrame, relationships: pd.DataFrame, conditional: pd.DataFrame, path: Path, top_k: int) -> list[dict[str, Any]]:
    candidates = []
    for _, row in marginals.iterrows():
        if pd.notna(row.get("diagnostic_score")) and not bool(row.get("excluded_from_default_figures", False)):
            candidates.append({"family": "marginal", "item": row.field, "score": float(row.diagnostic_score), "real_n": int(row.real_valid_n), "synthetic_n": int(row.synthetic_valid_n)})
    for _, row in relationships.iterrows():
        if pd.notna(row.get("diagnostic_score")):
            candidates.append({"family": "relationship", "item": f"{row.field1} × {row.field2}", "score": float(row.diagnostic_score), "real_n": int(row.real_n), "synthetic_n": int(row.synthetic_n)})
    for _, row in conditional.iterrows():
        if bool(row.get("eligible")) and pd.notna(row.get("diagnostic_score")):
            candidates.append({"family": "conditional", "item": f"{row.view}: {row.field} / {row.group}", "score": float(row.diagnostic_score), "real_n": int(row.real_n), "synthetic_n": int(row.synthetic_n)})
    families = ["marginal", "relationship", "conditional"]
    chosen_by_family = {
        family: sorted((item for item in candidates if item["family"] == family), key=lambda item: item["score"], reverse=True)[:top_k]
        for family in families
    }
    chosen = [item for family in families for item in chosen_by_family[family]]
    nonempty = [(family, items) for family, items in chosen_by_family.items() if items]
    if not nonempty:
        return []
    fig, axes = plt.subplots(1, len(nonempty), figsize=(6 * len(nonempty), max(3.2, .38 * max(len(items) for _, items in nonempty))), squeeze=False)
    colors = {"marginal": "#bf6535", "relationship": "#315a7d", "conditional": "#6b8e5a"}
    for ax, (family, items) in zip(axes[0], nonempty):
        labels = [item["item"] for item in items][::-1]
        scores = [item["score"] for item in items][::-1]
        ax.barh(labels, scores, color=colors[family])
        ax.set_title(family.capitalize())
        ax.set_xlabel("Metric-specific discrepancy")
    fig.suptitle("Largest eligible gaps, ranked within each metric family")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
    return chosen


def _render_template(template_path: Path, context: dict[str, Any]) -> str:
    template = template_path.read_text(encoding="utf-8")
    def replace(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        return str(context.get(key, "_Not available in this run._"))
    rendered = re.sub(r"\{\{\s*([^{}]+?)\s*\}\}", replace, template)
    if "{{" in rendered or "}}" in rendered:
        raise ValueError("Report template contains unresolved placeholders")
    return rendered


def evaluate(
    real_path: str | Path,
    synthetic_path: str | Path,
    *,
    output_dir: str | Path,
    schema_path: str | Path = DEFAULT_SCHEMA,
    template_path: str | Path = DEFAULT_TEMPLATE,
    reference_stage: str = "original_population",
    reference_description: str = "Complete original HMDA population",
    min_group: int = 30,
    detector_rows: int = 3000,
    top_gaps: int = 10,
    seed: int = 42,
    tstr_real_train_path: str | Path | None = None,
    tstr_test_path: str | Path | None = None,
) -> Path:
    real_file = Path(real_path).expanduser().resolve()
    synth_file = Path(synthetic_path).expanduser().resolve()
    schema_file = Path(schema_path).expanduser().resolve()
    template_file = Path(template_path).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    if min_group < 1 or detector_rows < 20 or top_gaps < 1:
        raise ValueError("min_group/top_gaps must be positive and detector_rows must be at least 20")
    detector_row_budget = detector_rows
    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    real, synth = _load_csv(real_file), _load_csv(synth_file)
    validation = validate_inputs(real, synth, schema)
    marginals = calculate_marginals(real, synth, schema)
    relationships = calculate_relationships(real, synth, schema)
    conditional = calculate_conditional(real, synth, schema, min_group)
    detector = calculate_detector(real, synth, schema, detector_rows, seed)
    tstr = pd.DataFrame()
    tstr_note = "Not run: provide both --tstr-real-train and --tstr-test to run TSTR."
    if tstr_real_train_path and tstr_test_path:
        tstr = calculate_tstr(_load_csv(Path(tstr_real_train_path)), synth, _load_csv(Path(tstr_test_path)), schema, seed)
        tstr_note = "TSTR ran with the separately supplied real training and held-out test files."

    out.mkdir(parents=True)
    figures = out / "figures"; figures.mkdir()
    graph_context: dict[str, str] = {}
    graph_cfg = schema["default_report_graphs"]
    for field in graph_cfg["numeric_marginals"]:
        filename = f"marginal_{field.replace('-', '_')}.png"
        _plot_numeric(real, synth, field, figures / filename)
        graph_context[f"graph_numeric_{field.replace('-', '_').replace(' ', '_')}"] = f"![{field} real/synthetic distribution](figures/{filename})"
    for field in graph_cfg["categorical_marginals"]:
        filename = f"marginal_{field.replace('-', '_')}.png"
        _plot_categorical(real, synth, field, figures / filename)
        graph_context[f"graph_categorical_{field.replace('-', '_').replace(' ', '_')}"] = f"![{field} category proportions](figures/{filename})"
    for left, right in graph_cfg["relationship_pairs"]:
        filename = f"relationship_{left.replace('-', '_')}__{right.replace('-', '_')}.png"
        _plot_relationship(real, synth, left, right, figures / filename)
        key = f"graph_relationship_{left}__{right}".replace("-", "_").replace(" ", "_")
        graph_context[key] = f"![{left} by {right}](figures/{filename})"
    gaps = _plot_largest_gaps(marginals, relationships, conditional, figures / "largest_gaps.png", top_gaps)
    gap_figure = "![Largest eligible gaps](figures/largest_gaps.png)" if gaps else "_No eligible gaps were available._"
    if not conditional.empty:
        for view in graph_cfg["conditional_views"]:
            subset = conditional[conditional.view == view]
            filename = f"conditional_{view}.png"
            if not subset.empty:
                fig, ax = plt.subplots(figsize=(8, 4))
                if view == "numeric_fields_by_action_taken":
                    labels = [f"{row.field} / action {row.group}" for row in subset.itertuples()]
                    scores = pd.to_numeric(subset.gap, errors="coerce").fillna(0).tolist()
                    x = np.arange(len(labels))
                    ax.bar(x, scores, color="#bf6535")
                    ax.set(title=view, ylabel="Conditional KS gap", xticks=x, xticklabels=labels)
                else:
                    labels = subset.group.astype(str).tolist()
                    x = np.arange(len(labels)); width = .38
                    ax.bar(x-width/2, pd.to_numeric(subset.real_value, errors="coerce"), width, label="Real", color="#315a7d")
                    ax.bar(x+width/2, pd.to_numeric(subset.synthetic_value, errors="coerce"), width, label="Synthetic", color="#d2703d")
                    ax.set(title=view, ylabel="Approval rate", xticks=x, xticklabels=labels)
                    ax.legend()
                ax.tick_params(axis="x", rotation=30)
                fig.tight_layout(); fig.savefig(figures / filename, dpi=140); plt.close(fig)
                graph_context[f"graph_conditional_{view}"] = f"![{view}](figures/{filename})"
            else:
                graph_context[f"graph_conditional_{view}"] = "_No eligible data for this view._"
    else:
        for view in graph_cfg["conditional_views"]:
            graph_context[f"graph_conditional_{view}"] = "_No eligible data for this view._"

    for name, table in (("field_metrics.csv", marginals), ("relationship_metrics.csv", relationships),
                        ("conditional_metrics.csv", conditional), ("detector_metrics.csv", detector),
                        ("tstr_metrics.csv", tstr)):
        table.to_csv(out / name, index=False)

    numeric_marginal = marginals[(marginals.kind == "numeric") & marginals.diagnostic_score.notna()]
    categorical_marginal = marginals[(marginals.kind == "categorical") & marginals.diagnostic_score.notna()]
    relationship_defined = relationships.diagnostic_score.dropna() if not relationships.empty else pd.Series(dtype=float)
    conditional_eligible = conditional[conditional.eligible] if not conditional.empty else conditional
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schema_name": schema.get("schema_name"),
        "schema_version": schema.get("schema_version"),
        "reference_stage": reference_stage,
        "reference_path": str(real_file),
        "synthetic_path": str(synth_file),
        "reference_sha256": _sha256(real_file),
        "synthetic_sha256": _sha256(synth_file),
        "validation": validation,
        "marginal_summary": {
            "numeric": {
                "metric": "Wasserstein distance / real IQR",
                "median": numeric_marginal.diagnostic_score.median() if len(numeric_marginal) else None,
                "p90": numeric_marginal.diagnostic_score.quantile(.9) if len(numeric_marginal) else None,
                "fields": int(len(numeric_marginal)),
            },
            "categorical": {
                "metric": "total variation distance",
                "median": categorical_marginal.diagnostic_score.median() if len(categorical_marginal) else None,
                "p90": categorical_marginal.diagnostic_score.quantile(.9) if len(categorical_marginal) else None,
                "fields": int(len(categorical_marginal)),
            },
        },
        "relationship_summary": {"median_gap": relationship_defined.median() if len(relationship_defined) else None,
                                  "relationships": int(len(relationship_defined))},
        "conditional_summary": {"eligible_groups": int(len(conditional_eligible)),
                                 "median_gap": conditional_eligible.gap.median() if len(conditional_eligible) else None},
        "detector_summary": detector.to_dict("records"),
        "tstr_summary": tstr.to_dict("records"),
        "tstr_note": tstr_note,
        "largest_gaps": gaps,
        "settings": {"seed": seed, "min_group": min_group, "detector_rows_per_source": detector_row_budget, "top_gaps": top_gaps},
    }
    (out / "summary.json").write_text(json.dumps(_clean_json(summary), indent=2, allow_nan=False), encoding="utf-8")
    (out / "protocol.json").write_text(json.dumps({
        "schema_path": str(schema_file), "schema_version": schema.get("schema_version"),
        "template_path": str(template_file), "reference_stage": reference_stage,
        "reference_description": reference_description, "settings": summary["settings"],
        "tstr_real_train_path": str(Path(tstr_real_train_path).resolve()) if tstr_real_train_path else None,
        "tstr_test_path": str(Path(tstr_test_path).resolve()) if tstr_test_path else None,
        "notes": ["Fidelity metrics are not privacy or diversity evaluations.", tstr_note],
    }, indent=2), encoding="utf-8")

    numeric_median = summary["marginal_summary"]["numeric"]["median"]
    categorical_median = summary["marginal_summary"]["categorical"]["median"]
    marginal_text = (
        f"Numeric: median normalized Wasserstein {numeric_median:.4f} across {summary['marginal_summary']['numeric']['fields']} fields; "
        f"categorical: median TV {categorical_median:.4f} across {summary['marginal_summary']['categorical']['fields']} fields."
    )
    relationship_text = f"Median gap {summary['relationship_summary']['median_gap']:.4f}; {summary['relationship_summary']['relationships']} configured relationships contributed." if summary["relationship_summary"]["median_gap"] is not None else "No defined relationship metrics."
    conditional_text = f"{summary['conditional_summary']['eligible_groups']} groups eligible; median gap {summary['conditional_summary']['median_gap']:.4f}." if summary["conditional_summary"]["median_gap"] is not None else "No eligible conditional groups."
    detector_valid_rows = detector[detector.status == "ok"] if not detector.empty and "status" in detector else pd.DataFrame()
    detector_text = "; ".join(f"{row.comparison}/{row.model} AUC {row.auc:.3f}" for row in detector_valid_rows.itertuples()) or "Unavailable."
    tstr_rows = tstr[tstr.status == "ok"] if not tstr.empty and "status" in tstr else pd.DataFrame()
    tstr_text = "; ".join(f"{row.source}/{row.model} AUC {row.auc:.3f}" for row in tstr_rows.itertuples()) or tstr_note
    context = {
        "schema_name": schema.get("schema_name", "Dataset"), "schema_version": schema.get("schema_version", "unknown"),
        "dataset_name": schema.get("schema_name", "Dataset"), "reference_stage": reference_stage,
        "reference_description": reference_description, "real_input_name": real_file.name,
        "real_rows": len(real), "real_sha256": _sha256(real_file), "synthetic_input_name": synth_file.name,
        "synthetic_rows": len(synth), "synthetic_sha256": _sha256(synth_file),
        "filters_and_transformations": "No row filters; field-aware numeric parsing for configured numeric measures.",
        "generator_exposure": "Declare whether the generator trained on these reference rows; this run cannot infer exposure.",
        "settings_summary": f"seed={seed}; minimum group n={min_group}; detector rows/source={detector_row_budget}",
        "executive_summary": f"Compared {len(synth):,} synthetic rows with {len(real):,} real rows at reference stage `{reference_stage}`.",
        "validity_summary": "Inputs loaded; required graph fields present.",
        "validity_coverage": f"{validation['real_columns']} real / {validation['synthetic_columns']} synthetic columns",
        "validity_interpretation": "Full field coverage and schema warnings are in protocol.json and summary.json.",
        "marginal_summary": marginal_text,
        "marginal_coverage": f"{summary['marginal_summary']['numeric']['fields']} numeric; {summary['marginal_summary']['categorical']['fields']} categorical fields",
        "relationship_summary": relationship_text, "relationship_coverage": f"{summary['relationship_summary']['relationships']} defined pairs",
        "conditional_summary": conditional_text, "conditional_coverage": f"{summary['conditional_summary']['eligible_groups']} eligible groups",
        "detector_summary": detector_text, "detector_coverage": f"{len(detector_valid_rows)} valid detector comparisons",
        "tstr_summary": tstr_text, "tstr_coverage": f"{len(tstr_rows)} valid TSTR runs",
        "largest_gap_summary": f"Top {len(gaps)} eligible gaps are listed in summary.json and shown below.",
        "largest_gap_figure": gap_figure,
        "domain_findings": "See configured graph panels and detailed CSV metric tables.",
        "protocol_notes": f"{tstr_note} Reference scope: {reference_description}. Confirm generator exposure and reference-row independence before interpretation.",
        "output_links": "\n".join(f"- `{name}`" for name in ["field_metrics.csv", "relationship_metrics.csv", "conditional_metrics.csv", "detector_metrics.csv", "tstr_metrics.csv", "summary.json", "protocol.json"]),
        **graph_context,
    }
    report = _render_template(template_file, context)
    (out / "report.md").write_text(report, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True, type=Path, help="Real reference CSV")
    parser.add_argument("--synthetic", required=True, type=Path, help="Synthetic CSV")
    parser.add_argument("--out", type=Path, required=True, help="New run output directory")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--reference-stage", default="original_population")
    parser.add_argument("--reference-description", default="Complete original HMDA population")
    parser.add_argument("--min-group", type=int, default=30)
    parser.add_argument("--detector-rows", type=int, default=3000)
    parser.add_argument("--top-gaps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tstr-real-train", type=Path)
    parser.add_argument("--tstr-test", type=Path)
    args = parser.parse_args()
    if bool(args.tstr_real_train) != bool(args.tstr_test):
        parser.error("--tstr-real-train and --tstr-test must be provided together")
    try:
        out = evaluate(
            args.real, args.synthetic, output_dir=args.out, schema_path=args.schema,
            template_path=args.template, reference_stage=args.reference_stage,
            reference_description=args.reference_description, min_group=args.min_group,
            detector_rows=args.detector_rows, top_gaps=args.top_gaps, seed=args.seed,
            tstr_real_train_path=args.tstr_real_train, tstr_test_path=args.tstr_test,
        )
    except (OSError, ValueError, KeyError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Evaluation report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
