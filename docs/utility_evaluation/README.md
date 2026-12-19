# Utility Evaluation Module

## Purpose

Build a generator-independent module that measures whether synthetic data can support a downstream prediction task and whether it can serve as a realistic test set for models trained on real data. The module reads prepared CSV inputs, fits only the selected evaluation classifiers, and writes a concise report with figures and detailed result tables. It does not train or change the synthetic data generator.

This module complements the fidelity evaluation package. TSTR and TRTS results describe utility for a specified prediction task; they do not summarize general distributional fidelity, diversity, or privacy.

## Evaluation directions

### TSTR: train on synthetic, test on real

Fit a classifier on synthetic training rows and evaluate it on a fixed real test set. Also fit the same classifier on a size-matched sample of real training rows and evaluate it on that exact real test set. The real-trained result is the reference baseline for each classifier.

This asks whether predictive patterns learned from synthetic training data transfer to real cases.

### TRTS: train on real, test on synthetic

Fit a classifier on the designated real training rows. Evaluate that same fitted classifier on both the fixed real test set and synthetic rows. The real-test score is the reference for the synthetic-test score.

This asks whether synthetic records behave like plausible test cases for a model trained on real data. It is a test-set realism check for the selected task, not a general claim that synthetic data will work as a test set for every model or population.

Use identical target definitions, predictor fields, preprocessing, fitted model, and metrics for the paired test sets. Do not fit or tune the model using the synthetic test rows.

## Inputs and protocol

The evaluation takes the original real CSV and one synthetic CSV. It creates two logical real subsets from the original using a stratified, configurable seed:

- **Real training data:** used for the real-trained baseline and TRTS model.
- **Real held-out test data:** used for TSTR and as the reference score for TRTS.
- **Synthetic data:** used as the training source for TSTR and test source for TRTS.

The split is recreated from the supplied original CSV for each run and recorded with its seed and test fraction. Real training and real test rows are disjoint. The real test rows should not have been used to train the generator or select its checkpoint when results are presented as an independent generalization estimate. Record known overlap or prior use in the report. If the generator was trained on the full original CSV, describe results as exploratory because synthetic training may reflect information from the held-out rows.

The real and synthetic inputs must use the same target and have compatible predictor schemas. Align columns by name, use the same predeclared predictor set in every comparison, and exclude the target plus identifiers or target-derived fields. Report missing or omitted predictors rather than silently changing the feature set. For HMDA, preserve the source `action_taken` values and apply the approved binary approval mapping only for the configured prediction task.

## Models and measures

For the initial HMDA task, `action_taken` values 1 and 2 map to approved (positive), and 3 maps to denied (negative). The module uses the reviewed HMDA numeric field list and treats remaining shared eligible fields as categorical. For another dataset, supply a reviewed type configuration rather than relying on the HMDA field rules.

The initial classifier set is deliberately small:

- Logistic regression.
- Random forest.
- Support vector machine (SVM), with probability scores or decision scores for ROC-AUC.

Use the same fixed model settings in both directions and in each real-data reference baseline. Keep preprocessing inside a pipeline so imputers, scalers, and category encoders are fitted on the training source only. Use the same predictor fields and target mapping across classifiers.

Report ROC-AUC, balanced accuracy, and class-specific recall; include confusion counts as supporting detail. Show TSTR and TRTS separately for each classifier. Do not combine the directions or metrics into one utility score in the first version.

## Report and outputs

Each run should create a new output directory containing:

- `report.md`: task definition, input/reference scope, concise findings, limitations, and selected figures.
- `summary.json`: machine-readable run settings, input paths and hashes, feature coverage, and metric summaries.
- `protocol.json`: target mapping, train/test roles, model settings, seeds, and any known generator exposure to the real test set.
- `utility_metrics.csv`: one row per direction, classifier, and comparison source, including sample counts and measures.
- `figures/`: compact plots comparing TSTR with its real-trained baseline and TRTS synthetic-test scores with real-test scores.

Figures should make the comparison clear for each classifier and metric, use consistent axes, and retain the underlying numerical values in the CSV. The report should identify whether a difference comes from training on synthetic data (TSTR) or testing on synthetic data (TRTS).

## Suggested implementation layout

```text
src/evaluation/utility/
  README.md
  evaluate.py       # input validation, orchestration, output generation
  models.py         # shared preprocessing and classifier definitions
  tstr.py           # train-source comparisons on the fixed real test set
  trts.py           # real-trained models evaluated on real and synthetic test sets
  report.py         # summaries, report rendering, and figures
```

The module exposes a reusable function and a command-line entry point. Reuse existing project preprocessing and TSTR code where it fits, while keeping input paths and task settings explicit. The split comes from the original input and a recorded seed rather than hard-coded evaluation files.

## Implementation sequence

1. Define a task configuration for target, target mapping, predictors, and excluded fields.
2. Validate real-train, real-test, and synthetic schemas and confirm both target classes are present where required.
3. Implement shared preprocessing and the logistic, random forest, and SVM classifiers.
4. Implement TSTR with a size-matched real-training baseline on the fixed real test set.
5. Implement TRTS using the real-trained model, scored on both real-test and synthetic rows.
6. Generate per-model CSV results, compact comparison figures, and a report with protocol and limitations.
7. Review the report on the initial HMDA task, then make task-specific settings configurable for other datasets.

Example from the repository root:

```bash
python -m src.evaluation.utility.evaluate \
  --real ../temp/hmda_2024_delaware.csv \
  --synthetic fidelity_lab/mixed/s44/synthetic.csv \
  --target action_taken --positive-values 1,2 --negative-values 3 \
  --test-size 0.2 --seed 1130 \
  --reference-description "Original HMDA population; generator exposure requires review" \
  --out outputs/evaluation/utility/20261219_mixed_s44
```

## Interpretation limits

- TSTR evaluates transfer from synthetic training data to real test cases for the selected task.
- TRTS evaluates how the selected real-trained models score synthetic test cases relative to real test cases.
- A strong result in either direction does not establish utility for every downstream task, model family, feature set, or population.
- These comparisons do not establish fidelity across all fields and relationships, privacy protection, or diversity.
- A single train/test split and one seed provide an exploratory comparison; report repeated-run variation when available.
