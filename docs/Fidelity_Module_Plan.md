# Fidelity Evaluation Module: Construction Plan

## 1. Purpose

Build a reusable evaluation module that takes a real reference dataset and one or more synthetic datasets, computes interpretable fidelity and downstream utility results, and writes a compact report with selected figures. The evaluator should be independent of model training: it reads CSV inputs and does not import or run a generator.

The first supported dataset is HMDA as used by CreditLens. Design the input and schema layers so other real/synthetic dataset pairs can be added through configuration, without claiming that every domain-specific metric transfers unchanged.

## 2. Scope and non-goals

### In scope

- Validate and compare real and synthetic tabular datasets.
- Summarize single-field, relationship, conditional, and whole-table fidelity.
- Include TSTR (Train on Synthetic, Test on Real) as a complementary downstream utility evaluation.
- Produce a concise Markdown report, machine-readable summaries, and optional graphs.
- Record enough metadata to reproduce and interpret each run.

### Out of scope for this module

- Diversity as a separate quality objective.
- Privacy guarantees, membership inference, or memorization certification.
- Training or tuning the synthetic data generator.
- Claiming that a single score proves two distributions are equal.

## 3. Two-stage evaluation workflow

Use two stages so development begins with a stable, accessible benchmark and then moves to the federated experiment's actual training population. Keep the stages as separate report sections or runs; their scores answer different questions and must not be pooled into one aggregate.

### Stage 1: Original-data baseline

Compare generated data with the complete original HMDA dataset using the same field definitions and filters. This is the easiest first step because the full source is already the familiar reference and lets us validate schema handling, metrics, summaries, and plots. Label it **original-population comparison**. If the generator trained on part of this source, state that clearly: this stage measures similarity to the source population, not generalization to unseen records.

### Stage 2: Federated training-population evaluation

Compare generated data with the pooled real population assigned to training clients, using the actual federated split and schema/ownership setup for that experiment. This answers whether generated records reflect the population represented by federated training. In the current simulator, the raw public source constructs the partitions; exported client training CSVs may be temporary or absent from checked-in outputs, so reproduce/export the exact training reference or otherwise identify the exact equivalent source rows and filters. Do not substitute the held-out partition for this stage.

Keep a **held-out generalization check** separate when data is available: compare against the real 20% holdout that the generator did not train on. Record whether it was used for seed/model selection. This is a useful extension, but it is not a replacement for either stage above.

Every result must identify its stage/reference scope, row counts, filters, field coverage, and whether the generator trained on any reference rows. Use consistent field normalization and outcome mappings. Do not silently drop rows or fields to improve scores, and do not imply that federated clients' records were actually joined in deployment.

## 4. Proposed module layout

Keep the fidelity work self-contained because `src/evaluation/` may later also contain privacy and other evaluation areas. Keep `evaluate.py` focused on orchestration and report assembly; put the whole-table distinguishability protocol and TSTR predictive utility in separate modules so their preprocessing, model settings, sampling, and result schemas can evolve independently. Reuse/refactor logic from existing `benchmark.py` and `src/evaluation/tstr.py` implementations where suitable instead of maintaining duplicate implementations.

```text
src/evaluation/
  __init__.py
  fidelity/
    __init__.py             # public fidelity API
    profile.py              # generic descriptive schema profiler
    template_builder.py     # generates dataset-specific report template
    config.py               # metric settings and reference-stage metadata
    schema.py               # schema loading, checks, normalization
    validation.py           # input compatibility and data-quality checks
    metrics/
      marginal.py           # per-field distribution metrics
      relationships.py      # pairwise and conditional metrics
      detector.py           # real-vs-synthetic classifier protocol
      tstr.py               # synthetic-trained predictive utility
    summary.py              # interpretable grouped summaries
    report.py               # concise report assembly
    plots.py                # optional figures, callable independently
    schemas/
      hmda.json             # field types, roles, special values, groups
    templates/
      report_base.md.j2     # generic report skeleton
      hmda_report.md.j2     # generated HMDA report template
```

This is the target structure. In particular, `metrics/detector.py` owns real-vs-synthetic classification and its size-matched real-vs-real baseline, while `metrics/tstr.py` owns synthetic-trained and real-trained predictive comparisons on the same real holdout. `evaluate.py` calls these modules and combines their outputs with the other fidelity layers; it should not contain their classifier pipelines. The package can grow incrementally while preserving these boundaries. CLI/entry-point details can be decided after the module API settles.

## 5. Setup phase and repeatable evaluation phase

Treat schema analysis and report-template authoring as **one-time setup for the initial HMDA dataset**, followed by repeatable evaluation runs. Do not make each evaluation run silently redefine the schema or report structure based on the synthetic output.

### Setup phase (do once for the HMDA profile; revise only with a recorded version change)

1. Run `src/evaluation/fidelity/profile.py` on the original dataset. It produces a descriptive profile, not domain meaning or graph-selection decisions.
2. Retain both generated outputs: `outputs/evaluation/fidelity/setup/hmda_2024_delaware_profile.json` and `outputs/evaluation/fidelity/setup/hmda_2024_delaware_profile.md`.
3. Human-review the profile and edit `src/evaluation/fidelity/schemas/hmda.json` to record field meanings/roles, field-specific special-value and validity rules, identifier policy, selected graph fields/pairs/conditional groups, and TSTR target/features. Keep the generated profile outputs as evidence; the reviewed schema is a separate artifact.
4. Run `src/evaluation/fidelity/template_builder.py`. It reads the generic `src/evaluation/fidelity/templates/report_base.md.j2` and the reviewed `hmda.json`, then generates `src/evaluation/fidelity/templates/hmda_report.md.j2`. The generated template includes generic report sections, HMDA-selected figure slots, and a largest-eligible-gap diagnostic slot. Human graph selection is completed in `hmda.json`; no per-run graph selection is required.
5. Record schema, base-template, and generated-template versions/hashes in later evaluation protocols. If the source schema or project priorities change, deliberately repeat profiling and review before regenerating the template.

### Repeatable evaluation phase (run for each synthetic dataset and reference stage)

1. Load the approved `hmda.json`, generated `hmda_report.md.j2`, and selected reference stage (Stage 1 original population, Stage 2 federated training population, or a separately labelled held-out check).
2. Validate and normalize real and synthetic data according to the same approved field rules; report compatibility issues rather than auto-changing the profile.
3. Compute configured metrics, summaries, and selected default/diagnostic plots.
4. Render the fixed template with this run's metadata, figures, and results; save the report and detailed outputs to its unique run directory.

For another dataset, rerun `profile.py`, human-review that dataset's schema, then run `template_builder.py` to generate its report template. The comparison engine remains reusable; HMDA is the initial fixed profile.

## 6. Input and configuration interface

### Suggested command

```bash
python run.py fidelity \
  --real path/to/real.csv \
  --synthetic path/to/generated.csv \
  --schema src/evaluation/schemas/hmda.json \
  --reference-scope heldout \
  --out outputs/fidelity_run
```

Support multiple `--synthetic` files so model variants can be compared against the same real reference and protocol. Create a new output directory per run, or require an explicit overwrite flag.

### Schema configuration

At minimum, schema configuration should define:

- Dataset name and optional target/label column.
- Numeric, categorical, ordinal, identifier, and excluded columns.
- Which values represent missingness, suppression, exemption, or not-applicable states.
- Valid ranges or allowed categories when known.
- Optional domain groupings (for example, HMDA outcome, income band, institution identifier).
- Columns to use for TSTR features and the prediction target.
- Whether a field should be treated as an identifier for marginal metrics, detector metrics, or both.

Identifiers such as LEI can carry useful population information but can also dominate distance or classifier results. Make their inclusion policy explicit and report it.

## 7. Evaluation layers and measures

### Layer 0: Input validity and comparability

Report successful read status, row counts, duplicate column names, required/missing columns, extra columns, compatible types, parse failures, missing rates, and known validity-rule violations. Fail early on unusable inputs; retain warnings for nonfatal issues. Align fields by name, never by CSV order.

### Layer 1: Single-field fidelity

For numeric fields, reuse the current KS statistic and Wasserstein distance normalized by the real-data IQR; compare missingness, key quantiles, and tail rates. For categorical fields, reuse total variation distance and unseen-category frequency; also report category support and the largest category-frequency gaps. Keep raw per-field results in machine-readable output.

Summarize this layer with a **marginal fidelity summary** (for example, median and upper-quartile normalized distance plus the share of fields beyond a configurable flag level). Do not present the summary as a probability or universal pass threshold. Show the fields contributing most to the summary.

### Layer 2: Pairwise relationship fidelity

For numeric-numeric pairs, compare rank correlations (the current benchmark uses Spearman absolute gaps); optionally add a distance-based dependence measure if justified and supported. For categorical-categorical pairs, compare joint distributions (the current benchmark uses joint categorical TV). For mixed pairs, add a method only after selecting a stable, interpretable encoding or statistic; avoid pretending numeric codes are continuous measurements.

Preselect all pairs for small schemas or a documented important-pair list for wide schemas. Report pair coverage and undefined/constant-field cases. Summarize by median and upper-tail discrepancy and list the largest gaps. The summary should include only the pair types actually evaluated.

### Layer 3: Conditional fidelity

Compare distributions within predeclared, interpretable strata such as outcome/action, income bands defined from the real reference, and institution groups where available. Reuse the current conditional numeric KS and approval-rate comparisons where their semantics fit. Report group counts, metric coverage, and sparse groups; do not hide groups that lack enough records. Set minimum counts as configurable protocol settings and keep the threshold in the report.

For HMDA, preserve `action_taken` semantics carefully. The benchmark maps actions 1/2 to approved and 3 to denied; the mapping must be explicit, and other actions must not be silently recoded.

### Layer 4: Whole-table distinguishability

Implement this layer in `metrics/detector.py`, reusing suitable logic from the existing detector evaluation. It owns logistic regression and random forest ROC-AUC, repeated seeds, and size-matched real-vs-real reference comparisons. AUC near 0.5 means these tested classifiers did not readily distinguish the samples; it does not establish equality. Report mean, variation across repeats, sample sizes, warnings, and the real-vs-real baseline. Keep this clearly distinct from TSTR.

### Layer 5: TSTR downstream utility

Implement this layer in `metrics/tstr.py`, reusing and adapting the existing `src/evaluation/tstr.py` logic. Train the selected predictive model(s) using synthetic rows only, then evaluate on a fixed held-out real test set. Compare with a real-training baseline evaluated on that exact test set, using the same feature preparation, target definition, model settings, and row budget. Report target-specific metrics (for HMDA: ROC-AUC, balanced accuracy, and class-specific recall; include confusion counts as supporting details).

TSTR requires a meaningful target label and a test set not used to train the generator, select its seed, or tune the predictive model. Document how the synthetic target is represented and verify both classes exist. Add repeated seeds or resampling where practical. TSTR measures whether selected predictive signal transfers; it is not a direct proof of distributional fidelity and is sensitive to the chosen target, model family, preprocessing, and class balance.

## 8. Summary and score design

Avoid an arbitrary single overall fidelity score in the first version. Produce a small set of named summaries:

- **Marginal fidelity:** aggregate normalized numeric and categorical discrepancies.
- **Relationship fidelity:** aggregate supported pairwise relationship gaps.
- **Conditional fidelity:** aggregate eligible conditional distribution/rate gaps.
- **Distinguishability:** detector AUC alongside real-vs-real baseline.
- **Predictive utility:** TSTR metrics and their difference from the real-training baseline.

For each summary, state the aggregation (median, upper quantile, eligible-field coverage), direction of better performance, number of contributing comparisons, and missing/undefined count. Do not combine detector AUC, distribution distances, and TSTR into one value: their scales and meanings differ. Any later composite score requires a documented rationale, sensitivity analysis for weights, and validation against stakeholder judgments.

## 9. Report and visualization design

The default report should be readable without opening every detailed CSV. It should contain:

1. Run overview: input names/hashes, scope, rows, schema version, date, software and seed settings.
2. Protocol and comparability notes: filters, transformations, exclusions, reference scope, and known limitations.
3. A compact summary panel for the named summaries above, including coverage.
4. A few key graphs selected for interpretive significance (see preliminary priority below), plus a consistently generated largest-gap diagnostic figure/table.
5. A short fixed-text interpretation guide explaining metric direction and limits; dynamic values and top-gap field names are inserted from results.
6. Findings section listing the strongest matches and largest gaps, with sample counts and caveats.

Keep all plotting routines in code and make them independently callable. The report can select a concise default set, while additional plot families/fields remain available for deeper investigation. Plots should use consistent scales, readable labels, and distinguish real, synthetic, and real-vs-real baseline clearly. Command-line switches are deliberately deferred until the implemented architecture is agreed.

### Preliminary graph priorities

Prioritize graphs that reveal consequential mismatches or help interpret an aggregate, rather than plotting every metric.

**Default report (highest priority)**

1. **Fidelity summary by layer** — compact dot/bar or small-multiple view for marginal, relationship, and conditional discrepancy summaries, with real-vs-real variability where available. Include coverage/counts. This is the report's at-a-glance view; do not combine unlike metrics onto an unlabeled scale.
2. **Important numeric distributions** — real/synthetic overlaid histograms or density/ECDF plots for core financial fields (income, loan amount, property value, loan term), with shared axes and missingness noted. Prefer ECDFs when skew or outliers make histograms hard to compare. Flag issues with domain impact, such as invalid fractional loan terms.
3. **Important categorical distributions** — paired frequency bars for key outcome, loan type/purpose, and selected high-impact fields. For high-cardinality identifiers, show top categories plus an “other” bin and unseen-category/support summary rather than unreadable hundreds of bars.
4. **Key conditional patterns** — approval/action rates or selected numeric distributions within outcome and real-defined income bands; show eligible group counts so sparse groups do not look equally reliable.
5. **TSTR against the real-trained baseline** — compare the same predictive metrics on the same held-out real test set, plotting difference from baseline and class-specific measures where relevant.

**Available for diagnostic drill-down (not necessarily in default report)**

- Ranked field-level distance/gap plot to identify which variables drive the marginal summary.
- Ranked pairwise relationship-gap plot, limited to predeclared domain-relevant pairs or the largest supported gaps.
- Detector AUC plot with the real-vs-real baseline and repeat variation.
- Tail/quantile plots for fields where rare extremes matter.
- Additional per-field overlays and conditional plots selected by the user.

The final default figure set should be reviewed with the project supervisor/domain context. “Important” should be justified by domain meaning, validity consequences, and intended use—not only by whichever metric has the largest numeric value.

### Keeping a report readable with many fields

HMDA has about 100 columns, so the module should calculate broad metric coverage but must not try to draw every field and pair in the main report. Roughly 100 fields already imply thousands of pairs, and many have weak domain meaning or sparse support.

- Use one fixed report structure for every run and stage. This makes results across models and stages comparable.
- Review the schema and domain meanings before finalizing the default visual set. Record each field's type, meaning, missing/special-value codes, and relevance to the task.
- Define a small, versioned list of domain-critical fields and relationship pairs in the HMDA schema/configuration. Candidate pairs include income–loan amount and loan amount–property value; confirm their relevance and definitions before adopting them.
- For conditional analysis, predefine meaningful strata and outcomes. Prioritize relationships such as financial fields or action/outcome rates across income bands or loan purpose. Include demographic conditioning only when the project has a stated question that requires it; do not add a subgroup merely because the column exists.
- The default report shows summary/coverage for all evaluated features, graphs for the preselected important set, and a diagnostic figure/table of the largest eligible gaps. Define both as slots in the same report template; they are not separate report-generation steps. Apply the same selection rules to every run and show eligibility/sample counts so sparse categories do not dominate.
- Keep complete per-field, per-pair, and per-group results in CSVs. Provide optional diagnostic plots for selected fields/pairs or largest eligible gaps; never silently substitute these for the fixed default figures.

This combines a priori domain selection with data-driven diagnosis: the fixed set supports meaningful comparison, while a consistent top-gap rule can reveal unexpected problems without cherry-picking after seeing a particular model's results. The template defines where both kinds of figures appear; the schema profile supplies domain selections, and the comparison code supplies measured gaps.

## 10. Output structure

```text
outputs/evaluation/fidelity/<YYYYMMDD>_<dataset>/
  report.md
  summary.json
  protocol.json
  field_metrics.csv
  relationship_metrics.csv
  conditional_metrics.csv
  detector_metrics.csv
  tstr_metrics.csv
  figures/
    marginal_overview.png
    key_relationships.png
    conditional_overview.png
    tstr_comparison.png
```

Use one uniquely named directory per evaluation run; include a time component or run suffix if two runs share the same date and dataset name. The report should identify both real and synthetic inputs by path or stable identifier, row count, and SHA-256 hash. Do not copy the original or synthetic datasets into the report directory by default; retain them at their source locations and record their provenance. Copying inputs should be an explicit option only when a portable archive is required.

Only write files for executed layers and enabled plots. JSON must encode undefined values as `null`, not zero. Include metric definitions, schema/config version, reference stage/scope, transformations, input hashes and paths, row counts, random seeds, package versions, and warnings in the protocol/summary metadata.

### Report template

Keep the fixed report wording and section order in a maintained template under the fidelity package, for example `src/evaluation/fidelity/templates/report.md.j2` (or a plain Markdown template if a templating dependency is not justified). The report generator fills in run metadata, summary values, interpretation snippets, and links to figures/CSV outputs. Store the rendered report in that run's output directory as `report.md`. Template changes should be version-controlled so reports remain consistent and their template/schema version can be recorded in `protocol.json`.

The template should have stable sections: run/reference overview; protocol and caveats; concise layer summaries; prioritized figures; key findings (largest eligible gaps plus preselected domain checks); and links to complete metric tables. Avoid repeating every CSV row in prose.

## 11. Implementation sequence

1. **Inventory and map current work:** map `benchmark.py`, `tstr.py`, `docs/evaluation.md`, and project reports to the proposed layers. Mark each metric reuse/adapt/add/remove.
2. **Implement and run `profile.py`:** generate and retain the named HMDA JSON and Markdown profile outputs.
3. **Review `hmda.json`:** record approved field meanings, special-value rules, identifier policy, default graph selections, and TSTR choices based on the profile and project goals.
4. **Implement and run `template_builder.py`:** combine `report_base.md.j2` with reviewed `hmda.json` to generate `hmda_report.md.j2`, including selected graph slots and the automatic largest-gap diagnostic slot.
3. **Freeze Stage 1 and Stage 2 protocols:** decide exact reference rows/filters, action mapping, identifier handling, and how to reproduce/export the federated training population. Define the separate held-out role for TSTR/generalization.
4. **Create the `src/evaluation/fidelity/` package:** implement reusable schema loading and validation; preserve HMDA tokens until field-specific normalization and provide actionable input errors.
5. **Extract reusable classifier evaluations:** move whole-table distinguishability into `metrics/detector.py` and TSTR into `metrics/tstr.py`; make both callable without CLI coupling or hard-coded paths, retain existing entry points where feasible, and keep their preprocessing and result schemas independent.
6. **Implement an internal orchestration API:** take dataframes/paths plus explicit configuration, run selected layers, and record protocol metadata. Decide CLI integration later.
7. **Build summaries before plots:** define aggregation and coverage semantics, then create the concise report from result objects.
8. **Implement evaluation code after setup:** build schema loading/validation, metrics, summaries, plotting, and report rendering to consume the reviewed schema and generated template. Keep schema-selected graphs fixed across runs and compute largest-gap diagnostics with a consistent eligibility/ranking rule.
9. **Validate on controlled inputs:** identical inputs should show near-zero distances (subject to sampling/protocol); changed category frequencies should affect marginal metrics; shuffled columns should preserve marginals but affect dependence; broken conditional relationships should affect conditional metrics; malformed inputs should fail clearly; TSTR must use the same fixed real baseline/test split.
10. **Run Stage 1, then Stage 2 on representative CreditLens outputs:** review whether summaries and plots reveal known issues (for example, fractional loan terms) without overclaiming. Keep stage outputs distinct.
11. **Document interpretation and reproducibility:** document the API, metric definitions, schema/template setup and versions, stage protocol, output naming/provenance, limitations, and deterministic settings where supported. Final command wiring follows the chosen implementation architecture.

## 12. Acceptance criteria

- A user can run the module with explicit real and synthetic CSV paths and get a report without running a generator.
- HMDA schema and special-value rules are explicit and versioned.
- Data-quality, marginal, relationship, and conditional metrics are separated by meaning; distinguishability and TSTR classifier implementations live in their own modules and return separately interpretable results.
- Every aggregate reports coverage and its calculation; no unexplained universal score or pass/fail result is emitted.
- TSTR uses a fixed held-out real test set and a comparable real-trained baseline.
- A compact default report is produced; detailed metrics and optional plots remain available.
- The same report template and default figure-selection rules are used across runs; complete results remain available in CSVs, and the report folder records input provenance without duplicating datasets.
- `profile.py` produces retained JSON/Markdown draft outputs; `hmda.json` is the separate human-reviewed schema.
- `template_builder.py` consumes `report_base.md.j2` and reviewed `hmda.json` to generate `hmda_report.md.j2`, with selected graph slots and a largest-gap diagnostic slot.
- Evaluation/comparison code is implemented after setup and consumes the approved schema and generated template.
- Input hashes, settings, reference scope, warnings, and undefined results are recorded.
- The evaluator handles at least one non-HMDA schema through configuration without changes to core metric code, while allowing domain-specific rules to remain configurable.

## 13. Interpretation reminders

- Full-original-reference comparison is a population similarity view and may include generator training rows.
- Held-out comparison answers a generalization question and must remain separate.
- Client training partitions reflect the population learned during federated training; pooled evaluation may be constrained by data-sharing realities. State what reference was actually available.
- Similar marginals do not guarantee realistic joint records; pairwise checks do not characterize the entire joint distribution.
- A detector that fails to distinguish samples cannot prove they are equivalent.
- Good TSTR performance on one task does not imply general fidelity across all fields or uses.
- Fidelity metrics do not establish privacy or diversity.
