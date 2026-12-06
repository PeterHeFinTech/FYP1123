"""Generate a dataset-specific report template from a reviewed schema JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[2]
DEFAULT_SCHEMA = PACKAGE_DIR / "schemas" / "hmda.json"
DEFAULT_BASE = PACKAGE_DIR / "templates" / "report_base.md.j2"
DEFAULT_OUTPUT = PACKAGE_DIR / "templates" / "hmda_report.md.j2"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read schema JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("Schema root must be a JSON object")
    return value


def _required_mapping(schema: dict[str, Any], key: str) -> dict[str, Any]:
    value = schema.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Schema is missing object: {key}")
    return value


def _validate_selections(schema: dict[str, Any]) -> dict[str, Any]:
    groups = _required_mapping(schema, "field_groups")
    known_fields = {
        field
        for group_name in ("identifiers_and_geography", "categorical_or_ordinal", "numeric_measurements")
        for field in groups.get(group_name, [])
    }
    if not known_fields:
        raise ValueError("Schema field_groups do not contain any fields")
    graphs = _required_mapping(schema, "default_report_graphs")
    for key in ("numeric_marginals", "categorical_marginals", "relationship_pairs", "conditional_views"):
        if not isinstance(graphs.get(key), list):
            raise ValueError(f"default_report_graphs.{key} must be a list")
    missing: set[str] = set()
    for field in graphs["numeric_marginals"] + graphs["categorical_marginals"]:
        if field not in known_fields:
            missing.add(field)
    for pair in graphs["relationship_pairs"]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"Each relationship pair must contain two fields: {pair!r}")
        missing.update(field for field in pair if field not in known_fields)
    if missing:
        raise ValueError(f"Graph selections reference fields absent from field_groups: {sorted(missing)}")
    return graphs


def _graph_sections(fields: list[str], family: str) -> str:
    if not fields:
        return "_No graphs selected in the reviewed schema._"
    lines: list[str] = []
    for field in fields:
        key = field.replace("-", "_").replace(" ", "_")
        lines.extend(
            [
                f"#### `{field}`",
                "",
                f"{{{{ graph_{family}_{key} }}}}",
                "",
            ]
        )
    return "\n".join(lines).rstrip()


def _relationship_sections(pairs: list[list[str]]) -> str:
    if not pairs:
        return "_No relationships selected in the reviewed schema._"
    lines: list[str] = []
    for left, right in pairs:
        key = f"{left}__{right}".replace("-", "_").replace(" ", "_")
        lines.extend(
            [
                f"#### `{left}` × `{right}`",
                "",
                f"{{{{ graph_relationship_{key} }}}}",
                "",
            ]
        )
    return "\n".join(lines).rstrip()


def _conditional_sections(views: list[str]) -> str:
    if not views:
        return "_No conditional views selected in the reviewed schema._"
    return "\n\n".join(f"#### `{view}`\n\n{{{{ graph_conditional_{view} }}}}" for view in views)


def build_template(
    schema_path: str | Path = DEFAULT_SCHEMA,
    base_template_path: str | Path = DEFAULT_BASE,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> Path:
    """Build the report template and return its output path."""
    schema_file = Path(schema_path).expanduser().resolve()
    base_file = Path(base_template_path).expanduser().resolve()
    output_file = Path(output_path).expanduser().resolve()
    schema = _read_json(schema_file)
    graphs = _validate_selections(schema)
    try:
        template = base_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read base template {base_file}: {exc}") from exc

    replacements = {
        "@@NUMERIC_GRAPH_SECTIONS@@": _graph_sections(graphs["numeric_marginals"], "numeric"),
        "@@CATEGORICAL_GRAPH_SECTIONS@@": _graph_sections(graphs["categorical_marginals"], "categorical"),
        "@@RELATIONSHIP_GRAPH_SECTIONS@@": _relationship_sections(graphs["relationship_pairs"]),
        "@@CONDITIONAL_GRAPH_SECTIONS@@": _conditional_sections(graphs["conditional_views"]),
    }
    for marker, content in replacements.items():
        if marker not in template:
            raise ValueError(f"Base template is missing required marker: {marker}")
        template = template.replace(marker, content)

    unresolved_markers = [marker for marker in replacements if marker in template]
    if unresolved_markers:
        raise ValueError(f"Unresolved graph markers: {unresolved_markers}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(template, encoding="utf-8")
    return output_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        result = build_template(args.schema, args.base, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Generated report template: {result}")


if __name__ == "__main__":
    main()
