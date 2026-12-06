"""Create a descriptive, human-reviewable draft profile for a tabular CSV.

This utility reports what is present in a file. It does not infer domain
semantics, approve missing-value rules, or select evaluation features.
"""

from __future__ import annotations

import argparse
import csv
import math
import hashlib
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

DEFAULT_SPECIAL_TOKENS = ["NA", "N/A", "NULL", "null", "Exempt", "1111", "9999"]
DEFAULT_IDENTIFIER_HINTS = ("id", "lei", "key", "tract", "account", "uuid")
QUANTILES = (0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_header(path: Path, encoding: str, delimiter: str) -> list[str]:
    with path.open("r", encoding=encoding, newline="") as stream:
        try:
            return next(csv.reader(stream, delimiter=delimiter))
        except StopIteration as exc:
            raise ValueError(f"CSV is empty: {path}") from exc


def _is_identifier_candidate(name: str, unique_count: int, row_count: int) -> bool:
    normalized = name.casefold().replace("_", " ").replace("-", " ")
    name_hint = any(hint in normalized.split() for hint in DEFAULT_IDENTIFIER_HINTS)
    high_cardinality = row_count > 0 and unique_count / row_count >= 0.8
    return name_hint or high_cardinality


def _quantile(sorted_values: list[float], probability: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _profile_column(
    name: str,
    values: list[str],
    row_count: int,
    special_tokens: set[str],
    top_k: int,
) -> dict[str, Any]:
    raw = ["" if value is None else str(value) for value in values]
    nonempty = [value for value in raw if value.strip()]
    empty_count = len(raw) - len(nonempty)
    special_counts = {
        token: int(nonempty.count(token))
        for token in sorted(special_tokens)
        if token in nonempty
    }
    parse_candidates = [value for value in nonempty if value not in special_tokens]
    finite: list[float] = []
    for value in parse_candidates:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            finite.append(number)
    parse_rate = float(len(finite) / len(parse_candidates)) if parse_candidates else 0.0
    unique_count = len(set(nonempty))

    if not nonempty:
        inferred_type = "empty"
    elif not parse_candidates:
        inferred_type = "categorical_or_token"
    elif parse_rate >= 0.98:
        # Numeric-looking values with modest support are likely codes, but
        # semantic classification is left to the human-reviewed schema.
        inferred_type = "numeric_candidate"
    else:
        inferred_type = "categorical_or_text"

    frequencies = Counter(nonempty)
    result: dict[str, Any] = {
        "name": name,
        "inferred_type": inferred_type,
        "row_count": row_count,
        "empty_count": empty_count,
        "empty_rate": float(empty_count / row_count) if row_count else None,
        "nonempty_count": len(nonempty),
        "distinct_nonempty_count": unique_count,
        "distinct_rate": float(unique_count / row_count) if row_count else None,
        "numeric_parse_count": len(finite),
        "numeric_parse_rate_among_nonempty_non_special": parse_rate,
        "special_token_counts": special_counts,
        "top_values": [
            {"value": value, "count": count}
            for value, count in frequencies.most_common(top_k)
        ],
        "likely_identifier_candidate": _is_identifier_candidate(name, unique_count, row_count),
    }
    if finite:
        ordered = sorted(finite)
        result["numeric_summary"] = {
            "min": ordered[0],
            "max": ordered[-1],
            "mean": statistics.fmean(finite),
            "std": statistics.stdev(finite) if len(finite) > 1 else 0.0,
            "quantiles": {f"p{int(level * 100):02d}": _quantile(ordered, level) for level in QUANTILES},
        }
    else:
        result["numeric_summary"] = None
    return result


def _markdown(profile: dict[str, Any]) -> str:
    source = profile["source"]
    lines = [
        "# Draft Dataset Schema Profile",
        "",
        "> Descriptive output for human review. Inferred types and identifier flags are heuristics, not approved domain semantics.",
        "",
        f"- **Input:** `{source['path']}`",
        f"- **SHA-256:** `{source['sha256']}`",
        f"- **Rows:** {source['rows']:,}",
        f"- **Columns:** {source['columns']}",
        f"- **Profiled:** {source['profiled_at']}",
        "",
        "## Column overview",
        "",
        "| Column | Inferred type | Empty | Distinct | Numeric parse | Identifier candidate |",
        "|---|---|---:|---:|---:|:---:|",
    ]
    for col in profile["columns"]:
        lines.append(
            f"| `{col['name']}` | {col['inferred_type']} | "
            f"{col['empty_count']:,} ({col['empty_rate']:.1%}) | "
            f"{col['distinct_nonempty_count']:,} | "
            f"{col['numeric_parse_rate_among_nonempty_non_special']:.1%} | "
            f"{'yes' if col['likely_identifier_candidate'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Review checklist",
            "",
            "- Confirm each field's meaning and whether numeric-looking values are measurements, codes, or ordinal categories.",
            "- Review empty and special-token handling field by field; do not apply one global missing-value rule without domain review.",
            "- Confirm identifier candidates and decide whether to include them in each metric family.",
            "- Select domain-relevant fields, relationship pairs, conditional groups, and any prediction target explicitly.",
            "- Save approved decisions in a versioned dataset schema; do not treat this generated profile as an approved schema.",
            "",
            "Detailed counts, top values, and numeric summaries are in the companion JSON file.",
            "",
        ]
    )
    return "\n".join(lines)


def profile_csv(
    csv_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    delimiter: str = ",",
    encoding: str = "utf-8-sig",
    top_k: int = 10,
    special_tokens: Iterable[str] = DEFAULT_SPECIAL_TOKENS,
) -> dict[str, Any]:
    """Profile a CSV and optionally write dataset-named JSON and Markdown reports.

    Strings are preserved on input. Empty cells and configured special tokens
    are counted separately; special tokens are excluded from numeric parsing but
    are never silently converted to missing values.
    """
    path = Path(csv_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    header = _read_header(path, encoding, delimiter)
    duplicates = sorted({name for name in header if header.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate CSV column names are not supported: {duplicates}")
    tokens = {str(token) for token in special_tokens}
    column_values: list[list[str]] = [[] for _ in header]
    with path.open("r", encoding=encoding, newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        next(reader, None)
        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"CSV row {row_number} has {len(row)} fields; expected {len(header)}"
                )
            for index, value in enumerate(row):
                column_values[index].append(value)
    row_count = len(column_values[0]) if column_values else 0
    columns = [
        _profile_column(name, column_values[index], row_count, tokens, top_k)
        for index, name in enumerate(header)
    ]
    profile: dict[str, Any] = {
        "profile_kind": "descriptive_draft_not_approved_schema",
        "profile_version": "1.0",
        "source": {
            "path": str(path),
            "sha256": _sha256(path),
            "rows": row_count,
            "columns": len(header),
            "profiled_at": datetime.now(timezone.utc).isoformat(),
            "delimiter": delimiter,
            "encoding": encoding,
        },
        "settings": {
            "top_k_values_per_column": top_k,
            "special_tokens_excluded_from_numeric_parse": sorted(tokens),
            "identifier_heuristic": "column-name hints or distinct-value ratio >= 0.8; candidate only",
            "numeric_candidate_rule": "at least 98% of non-empty, non-configured-special values parse as finite numbers",
        },
        "warnings": [
            "Inferred types are statistical hints, not semantic data types.",
            "Special tokens are configured defaults and may have field-specific meanings.",
            "Identifier candidates are heuristic and require human review.",
        ],
        "columns": columns,
    }
    if output_dir is not None:
        out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        stem = path.stem
        json_path = out / f"{stem}_profile.json"
        markdown_path = out / f"{stem}_profile.md"
        json_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
        markdown_path.write_text(_markdown(profile), encoding="utf-8")
        profile["outputs"] = {"json": str(json_path), "markdown": str(markdown_path)}
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Input CSV to profile")
    project_root = Path(__file__).resolve().parents[3]
    parser.add_argument(
        "--out",
        type=Path,
        default=project_root / "outputs/evaluation/fidelity/setup",
        help="Output directory (default: <project>/outputs/evaluation/fidelity/setup)",
    )
    parser.add_argument("--delimiter", default=",", help="One-character CSV delimiter (default: comma)")
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    if len(args.delimiter) != 1:
        parser.error("--delimiter must be exactly one character")
    try:
        result = profile_csv(
            args.csv,
            output_dir=args.out,
            delimiter=args.delimiter,
            encoding=args.encoding,
            top_k=args.top_k,
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Profiled {result['source']['rows']:,} rows x {result['source']['columns']} columns")
    print(f"Wrote {result['outputs']['json']}")
    print(f"Wrote {result['outputs']['markdown']}")


if __name__ == "__main__":
    main()
