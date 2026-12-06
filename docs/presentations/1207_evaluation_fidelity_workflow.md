# CreditLens Fidelity Evaluation Workflow

## Why we need this module

CreditLens generates synthetic mortgage application records. We need a repeatable way to answer two related questions:

1. **Do generated records resemble the real population they are meant to represent?**
2. **Do they retain useful patterns for a downstream prediction task?**

The fidelity evaluator is a separate analysis module. It reads real and synthetic datasets, compares them, and produces an interpretable report. It does not train the generator. Diversity and privacy evaluation are separate areas of the wider evaluation project and are outside this workflow.

## Overview

```mermaid
flowchart TD
    A[Original HMDA data] --> B[One-time schema profiling]
    B --> C[Domain review and approved HMDA profile]
    C --> D[Create fixed report template]
    D --> E[Repeatable evaluation run]
    F[Synthetic dataset] --> E
    G[Selected real reference population] --> E
    C --> E
    E --> H[Validation and normalization]
    H --> I[Field, relationship, conditional, detector and TSTR evaluation]
    I --> J[Concise report with selected graphs]
    I --> K[Complete metric CSVs and protocol metadata]
```

## Phase 1: Prepare the HMDA evaluation profile

This is a setup activity. Do it once for the initial HMDA dataset, then revise deliberately when the source schema or project questions change.

### 1. Profile the original dataset with reusable code

A generic schema profiler inspects the original HMDA data and produces a descriptive draft with:

- Column names and likely data types.
- Missing values and special reporting tokens.
- Numeric ranges, quantiles, and parse failures.
- Category counts, cardinality, and likely identifiers.

The profiler provides evidence for review; its inferred types and recommendations are not automatically treated as final. It can be reused for other datasets, but cannot reliably infer domain meanings or decide which relationships matter to a project.

### 2. Review and approve the schema

Review each field's meaning and role in the project. The approved profile records field types, special-value handling, known validity rules, identifier treatment, important relationships, useful conditional groups, and TSTR target/features. This keeps domain decisions visible and consistent instead of letting each run infer its own rules.

For CreditLens, candidate topics include financial amounts and loan terms, application outcome, and selected loan characteristics. The project should select fields and relationships based on their meaning and evaluation goals, not simply because they are present in the CSV.

### 3. Generate the HMDA report template

After human review has selected graph fields/pairs/groups in `src/evaluation/fidelity/schemas/hmda.json`, run `src/evaluation/fidelity/template_builder.py`. It combines that configuration with `src/evaluation/fidelity/templates/report_base.md.j2` and writes `src/evaluation/fidelity/templates/hmda_report.md.j2`. The generated template has the generic report structure, HMDA-specific graph slots, and a largest-gap diagnostic slot. Human graph selection is completed in the schema review step; no further per-run selection is needed.

## Phase 2: Compare generated data against real reference populations

The workflow has two main reference stages. Keep their reports/results clearly labelled because they answer different questions.

### Stage 1: Original-population comparison

Compare the synthetic data with the complete original HMDA dataset using consistent filters and field rules. This is the first practical benchmark for developing and checking the evaluator. If the generator trained on records from this source, say so: the result measures similarity to the original population and is not an unseen-data generalization result.

### Stage 2: Federated training-population comparison

Compare generated data with the pooled real records assigned to the federated training clients. This asks whether the generator represents the population available to federated training. In the simulation, client partitions are created from the source data, and the exact training reference may need to be reproduced or exported because worker CSVs can be temporary and may not be present in project outputs.

Do not use the held-out partition as a substitute for this training-population reference. If the pooled training reference cannot be accessed, state which reference was used and the limitation; do not imply that records from real institutions were joined.

### Separate held-out generalization check

When available, compare against real rows excluded from generator training. Label this as a held-out or generalization check. Keep it separate from Stages 1 and 2, and record whether the holdout influenced model or seed selection.

## What each evaluation layer tells us

| Layer | Main question | Example measures | How it is summarized |
|---|---|---|---|
| Input validity | Are the two inputs comparable and well-formed? | Schema coverage, parse failures, missingness, invalid values | Validation status, warnings, counts |
| Single-field fidelity | Do individual fields have similar distributions? | Numeric KS/Wasserstein, categorical total variation, unseen categories, quantile/tail gaps | Summary by field type, coverage, largest eligible gaps |
| Relationship fidelity | Are important fields related similarly? | Numeric correlation gaps, categorical joint-distribution gaps, supported mixed-field measures | Summary and ranked relationship gaps |
| Conditional fidelity | Do patterns hold within meaningful groups? | Conditional numeric distances and group outcome rates | Eligible group summaries with sample counts |
| Whole-table distinguishability | Can tested models tell real and synthetic rows apart? | Real-vs-synthetic classifier ROC-AUC, compared with real-vs-real baseline | AUC and repeat variation; not a proof of equality |
| TSTR utility | Can a model trained on synthetic data predict on real data? | Target-specific metrics such as ROC-AUC, balanced accuracy, class recall | Synthetic-trained performance against a real-trained baseline on the same held-out test set |

TSTR complements distribution comparisons; it is not itself a direct fidelity distance. Its conclusions are limited to the selected target, model, preprocessing, and test population.

## How we keep the report concise

The dataset has around 100 features, so the module can calculate broad metrics without plotting every feature and every pair. The main report uses:

- A compact summary for each evaluation layer, including how many fields/groups/pairs contributed.
- A small, schema-defined set of domain-relevant graphs that stays the same across runs.
- A consistently calculated largest-gap diagnostic figure or table, so unexpected issues can surface without changing the default graph set after seeing a result.
- Full field, pairwise, conditional, detector, and TSTR results in machine-readable CSV files for deeper review.

Candidate default graphs for CreditLens are:

1. **Numeric distributions:** income, loan amount, property value, and loan term; use overlaid distributions or ECDFs with shared axes.
2. **Key categorical distributions:** application outcome, loan type, and loan purpose; use readable frequency comparisons and summarize high-cardinality fields.
3. **Preselected relationships:** a short, reviewed list such as income–loan amount and loan amount–property value.
4. **Meaningful conditional patterns:** financial fields or outcome rates across income bands or loan-purpose groups, with group sizes visible.
5. **TSTR comparison:** synthetic-trained versus real-trained predictive performance on the same held-out real test set.

Additional field, pair, tail, conditional, and detector plots remain available for diagnostics, but do not all need to appear in every default report. Demographic subgroup graphs should be included only when they answer an explicit project question.

## Outputs from each run

Each run gets a unique directory, for example:

```text
outputs/evaluation/fidelity/20261205_capacity_study/
  report.md
  summary.json
  protocol.json
  field_metrics.csv
  relationship_metrics.csv
  conditional_metrics.csv
  detector_metrics.csv
  tstr_metrics.csv
  figures/
```

The report identifies real and synthetic inputs by path or stable identifier, row counts, and SHA-256 hashes. The full datasets remain in their source locations and are not copied into every report folder by default. Protocol metadata records the reference stage, filters, schema/template versions, metric settings, seeds, warnings, and undefined results.

## Interpretation principles

- Stage 1 describes similarity to the original source population; it may include generator training records.
- Stage 2 focuses on the population represented by federated training clients.
- A held-out check measures a different question and stays separately labelled.
- Similar single-field distributions do not guarantee realistic relationships between fields.
- Pairwise metrics do not fully characterize a high-dimensional joint distribution.
- A detector near chance means the tested detector did not readily distinguish the samples; it does not prove equality.
- TSTR performance on one prediction task does not establish fidelity for every field or use.
- These fidelity results do not establish privacy or diversity.

## End-to-end workflow in one view

1. Run `src/evaluation/fidelity/profile.py` on the original HMDA CSV.
2. Retain `outputs/evaluation/fidelity/setup/hmda_2024_delaware_profile.json` and `hmda_2024_delaware_profile.md` as generated profile evidence.
3. Human-review the evidence and update `src/evaluation/fidelity/schemas/hmda.json` with domain meanings/rules and graph selections.
4. Run `src/evaluation/fidelity/template_builder.py` to combine `report_base.md.j2` with reviewed `hmda.json`, producing `hmda_report.md.j2`.
5. Implement comparison/evaluation code only after those setup artifacts are ready; it consumes `hmda.json` and `hmda_report.md.j2`.
6. For each generated dataset, select and label the real reference stage, validate both inputs, and compute fidelity layers/TSTR under the documented protocol.
7. Render the report with configured graphs and largest-gap diagnostics; save figures, full metric tables, and provenance under the unique run directory.
8. Interpret results with their reference scope and limitations in view.
