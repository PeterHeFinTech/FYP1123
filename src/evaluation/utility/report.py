"""Render utility metrics and compact comparison figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


METRICS = ["auc", "balanced_accuracy", "denied_recall", "approved_recall"]


def write_report(rows: list[dict[str, Any]], out: Path, task: str, feature_count: int, feature_coverage: str) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "utility_metrics.csv", index=False)
    figures = out / "figures"
    figures.mkdir()
    images = []
    for direction, subset in frame.groupby("direction", sort=False):
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for ax, metric in zip(axes.flat, METRICS):
            pivot = subset.pivot(index="model", columns="test_source" if direction == "TRTS" else "training_source", values=metric)
            pivot.plot(kind="bar", ax=ax, rot=15, color=["#315a7d", "#d2703d", "#668b55"])
            ax.set_title(metric.replace("_", " ").title())
            ax.set_ylim(0, 1)
            ax.set_ylabel("Score")
            ax.legend(fontsize=8)
        fig.suptitle(f"{direction}: {task}")
        fig.tight_layout()
        filename = f"{direction.lower()}_comparison.png"
        fig.savefig(figures / filename, dpi=140)
        plt.close(fig)
        images.append(f"### {direction}\n\n![{direction} utility comparison](figures/{filename})")

    summary_rows = []
    for direction, subset in frame.groupby("direction", sort=False):
        for model, models in subset.groupby("model", sort=False):
            if direction == "TSTR":
                base = models[models.training_source == "size_matched_real_train"].iloc[0]
                syn = models[models.training_source == "synthetic_train"].iloc[0]
                summary_rows.append(f"| {direction} | {model} | {syn.auc:.3f} | {base.auc:.3f} | {syn.balanced_accuracy:.3f} | {base.balanced_accuracy:.3f} |")
            else:
                real = models[models.test_source == "real_test"].iloc[0]
                syn = models[models.test_source == "synthetic_test"].iloc[0]
                summary_rows.append(f"| {direction} | {model} | {real.auc:.3f} | {syn.auc:.3f} | {real.balanced_accuracy:.3f} | {syn.balanced_accuracy:.3f} |")
    report = [
        f"# Utility evaluation: {task}",
        "",
        f"Predictors used: {feature_count} ({feature_coverage}). Scores are task-specific and do not summarize general fidelity, diversity, or privacy.",
        "",
        "| Direction | Classifier | Reference AUC | Comparison AUC | Reference balanced accuracy | Comparison balanced accuracy |",
        "|---|---|---:|---:|---:|---:|",
        *summary_rows,
        "",
        *images,
        "",
        "## Interpretation",
        "",
        "TSTR compares synthetic-trained models with size-matched real-trained baselines on the same real holdout. TRTS compares the same real-trained model on real and synthetic test rows. Interpret each classifier separately; differences can reflect the selected task, predictor set, sample size, or synthetic test distribution.",
        "",
        "The metrics and confusion counts are in `utility_metrics.csv`; run inputs and settings are in `protocol.json` and `summary.json`.",
    ]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
