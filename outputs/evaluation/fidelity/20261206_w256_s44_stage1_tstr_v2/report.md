<!-- Generated from the reviewed dataset schema. Do not edit dataset-specific graph sections here. -->
<!-- Schema: HMDA 2024 Delaware public LAR | Version: 0.2.0 -->

# Synthetic Data Fidelity Evaluation: HMDA 2024 Delaware public LAR

## Run overview

- **Evaluation stage/reference:** original_population — Full original HMDA dataset; includes generator training records
- **Real input:** hmda_2024_delaware.csv (33896 rows; SHA-256 `d50b670066605da9041870415d7b63d2eb2d51fe1bd35f2f489d2cc7835a1c4f`)
- **Synthetic input:** synthetic.csv (10000 rows; SHA-256 `c9ab1e2ed267c25e9b007cde4354dc1cb3e26e449d5ab78174d9524aa0c6f391`)
- **Filters and transformations:** No row filters; field-aware numeric parsing for configured numeric measures.
- **Generator exposure to reference:** Declare whether the generator trained on these reference rows; this run cannot infer exposure.
- **Run settings:** seed=42; minimum group n=30; detector rows/source=3000

## Summary

Compared 10,000 synthetic rows with 33,896 real rows at reference stage `original_population`.

| Evaluation area | Summary | Coverage | Interpretation |
|---|---:|---:|---|
| Input validity | Inputs loaded; required graph fields present. | 99 real / 99 synthetic columns | Full field coverage and schema warnings are in protocol.json and summary.json. |
| Marginal fidelity | Numeric: median normalized Wasserstein 0.2515 across 20 fields; categorical: median TV 0.0142 across 77 fields. | 20 numeric; 77 categorical fields | Lower distribution gaps indicate closer field-level distributions. |
| Relationship fidelity | Median gap 0.0843; 2 configured relationships contributed. | 2 defined pairs | Configured relationships only; this does not describe the full joint distribution. |
| Conditional fidelity | 22 groups eligible; median gap 0.0439. | 22 eligible groups | Includes eligible groups under the configured minimum sample rule. |
| Real-vs-synthetic detector | real_vs_synthetic/logistic AUC 0.729; real_vs_synthetic/random_forest AUC 1.000; real_vs_real/logistic AUC 0.510; real_vs_real/random_forest AUC 0.508 | 4 valid detector comparisons | Near-chance means tested detectors did not readily distinguish the samples; it does not prove equality. |
| TSTR utility | real_train/logistic AUC 0.721; real_train/random_forest AUC 0.759; synthetic_train/logistic AUC 0.726; synthetic_train/random_forest AUC 0.713 | 4 valid TSTR runs | Compare with a real-trained baseline on the same held-out test set; this is task-specific utility. |

## Selected dataset graphs

The following figure sections are generated from the reviewed schema configuration.

### Numeric field distributions

#### `income`

![income real/synthetic distribution](figures/marginal_income.png)

#### `loan_amount`

![loan_amount real/synthetic distribution](figures/marginal_loan_amount.png)

#### `property_value`

![property_value real/synthetic distribution](figures/marginal_property_value.png)

#### `loan_term`

![loan_term real/synthetic distribution](figures/marginal_loan_term.png)

### Categorical field distributions

#### `action_taken`

![action_taken category proportions](figures/marginal_action_taken.png)

#### `loan_type`

![loan_type category proportions](figures/marginal_loan_type.png)

#### `loan_purpose`

![loan_purpose category proportions](figures/marginal_loan_purpose.png)

### Selected relationships

#### `income` × `loan_amount`

![income by loan_amount](figures/relationship_income__loan_amount.png)

#### `loan_amount` × `property_value`

![loan_amount by property_value](figures/relationship_loan_amount__property_value.png)

### Selected conditional views

#### `numeric_fields_by_action_taken`

![numeric_fields_by_action_taken](figures/conditional_numeric_fields_by_action_taken.png)

#### `action_taken_by_income_band`

![action_taken_by_income_band](figures/conditional_action_taken_by_income_band.png)

#### `action_taken_by_loan_purpose`

![action_taken_by_loan_purpose](figures/conditional_action_taken_by_loan_purpose.png)

## Largest observed gaps

These diagnostics rank eligible computed gaps using the configured metric-family rules. A large statistical gap is not automatically the most important domain issue.

Top 22 eligible gaps are listed in summary.json and shown below.

![Largest eligible gaps](figures/largest_gaps.png)

## Findings and caveats

### Domain checks

See configured graph panels and detailed CSV metric tables.

TSTR ran with the separately supplied real training and held-out test files. Reference scope: Full original HMDA dataset; includes generator training records. Confirm generator exposure and reference-row independence before interpretation.

- Original-population, federated training-population, and held-out generalization results answer different questions and must be labelled separately.
- Similar marginals do not guarantee realistic relationships between fields; pairwise metrics do not fully characterize the joint distribution.
- Detector results depend on the tested models and features. Failure to distinguish is not evidence of equality.
- TSTR depends on the selected task, model, preprocessing, and test population.
- Fidelity results do not establish privacy or diversity.

## Detailed outputs

- `field_metrics.csv`
- `relationship_metrics.csv`
- `conditional_metrics.csv`
- `detector_metrics.csv`
- `tstr_metrics.csv`
- `summary.json`
- `protocol.json`
