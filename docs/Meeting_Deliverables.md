# Federated Synthetic Mortgage Data — Meeting Deliverables

Prepared on 23 November 2026.

## Objective

Generate realistic and varied mortgage applications through collaboration between institutions holding complementary features for the same applications. Evaluate the generated data through fidelity, diversity, and privacy assessments.

The experiment uses public 2024 Delaware HMDA records. Each row represents a mortgage application. The parties are simulated as independent processes on one computer, with records already aligned.

## Federated learning

### Feature ownership

| Ownership | Feature groups |
|---|---|
| Shared by A and B | Applicant race, ethnicity, sex, age, income, loan amount, and reporting year |
| Party A | Institution identifier, loan characteristics, interest and fees, underwriting information, detailed applicant and co-applicant fields, automated underwriting systems, and denial reasons |
| Party B | Property characteristics and value, geographic identifiers, and census-tract statistics |

Application outcome, `action_taken`, is the conditioning label. The supported outcomes are originated, approved but not accepted, and denied.

The split follows business themes, with loan amount shared as requested. The allocation assigns more fields to A and has not been validated against actual institutions’ data ownership.

### Architecture

A shared generator takes random noise and an application-outcome label. It produces shared fields and each party’s private fields. Each party encodes its real or generated records locally. The coordinator combines both embeddings with the outcome label and uses a joint discriminator to distinguish real from generated records. Gradients return to the workers and generator.

The original local, outcome-specific field-distribution loss also contributes to training. Loan terms use observed training categories, including reporting tokens.

```mermaid
flowchart TD
    Z[Noise and application outcome] --> G[Shared generator]
    G --> A[Shared and A-specific generated fields]
    G --> B[Shared and B-specific generated fields]
    RA[A real records] --> EA[A local encoder]
    A --> EA
    RB[B real records] --> EB[B local encoder]
    B --> EB
    EA --> D[Coordinator joint discriminator]
    EB --> D
    Y[Application outcome] --> D
    D --> GR[Gradients to workers and generator]
```

### Delivered dataset

| Item | Value |
|---|---|
| Model | Original two-party federated conditional GAN |
| Training records | 27,116 |
| Held-out real records | 6,780 |
| Training budget | 2,000 steps, arranged as 20 rounds of 100 steps |
| Training seed | 42 |
| Generated records | 10,000 |
| Execution | Trained locally on CPU, then transferred to Spark |

The delivered file on Spark is `/home/corelabtq/Desktop/FYP/outputs/federated_delivery/synthetic.csv`. Training metadata is in `report.json` in the same directory. The transferred CSV was verified against the local file using SHA-256.

## Fidelity

Fidelity measures agreement with real distributions and relationships. Assessment covers individual fields, relationships within and across parties, and consistency within each application.

### Results for the delivered model

| Check | Delivered synthetic data | Real holdout |
|---|---:|---:|
| Opposite applicant-sex and derived-sex combinations, as a fraction of all rows | 26.20% | 0% |
| Specific denial reason among originated loans | Approximately 0.13% | 0% |
| First denial reason coded 10 among denied applications | Approximately 3.82% | 0% |
| Fractional numerical loan terms | 0% | 0% |
| Median number of distinct regional family-income values per census tract | 32 | 1 |

The sex check counts applicant sex coded male with derived sex female, and applicant sex coded female with derived sex male. Joint-applicant categories are excluded from this conflict definition.

Longer training improved outcome consistency. In the earlier 600-step original model, specific denial reasons appeared in 20.14% of originated applications, and reason code 10 appeared in 54.70% of denied applications. After 2,000 steps, these fell to approximately 0.13% and 3.82%.

Categorical loan-term encoding eliminated fractional numerical months. Correct term frequencies and relationships involving loan term still require assessment.

### Broad field-pair assessment

| Outcome | Synthetic versus real error | Equal-sized real versus real error |
|---|---:|---:|
| Originated | 0.0992 | 0.0310 |
| Approved, not accepted | 0.1615 | 0.1383 |
| Denied | 0.0938 | 0.0445 |

These are mean total-variation distances between field-pair joint frequencies. Numerical fields are placed into real-reference quartile bands. Samples have equal sizes within each outcome. Field pairs constant in the reference sample are excluded. Lower values indicate closer agreement. Real-to-real differences provide a finite-sample baseline.

Persistent sex conflicts and unstable regional attributes show that aggregate agreement can coexist with serious row-level inconsistencies.

The final CSV still needs the complete single-field and cross-party audit, plus a downstream utility comparison. For utility, train classifiers on synthetic data and test them on the same real holdout used for the real-trained baseline. Historical classifier results describe earlier generated datasets.

## Diversity

Diversity measures whether generated applications represent the range and combinations observed in real data.

The earlier audit examined duplicates, category coverage, lender–tract combinations, numerical spread, and extreme values. It found incomplete combination coverage and distorted financial spread. Those historical figures describe the earlier published model.

The final 2,000-step CSV needs the following checks.

- Exact duplicates and category support, separately by outcome.
- Equal-sample real-to-real and real-to-synthetic combination coverage.
- Numerical IQR, quantiles, variance, and tail behaviour.
- Coverage of uncommon categories and combinations.

The latest field-pair assessment and consistency checks are complete. The full diversity audit has not yet been rerun for the delivered CSV.

## Privacy

Each worker processes real records locally. The workflow exchanges alignment information, outcome labels, batch indices, embeddings, gradients, and generated values.

Embeddings and gradients can expose information. The implementation uses public data, assumes record alignment, and simulates both parties on one computer. Formal privacy protection has not been established. Differential privacy and cryptographic protection are not implemented.

Privacy evaluation should compare synthetic proximity to training and held-out records, examine unusually close matches, and assess membership or attribute-inference risks under an explicit attacker model. These assessments remain pending for the final dataset. Exact-match checks alone cannot establish privacy.

## Deliverable status

| Deliverable | Status |
|---|---|
| Two-party feature allocation and training workflow | Implemented |
| Original federated generator with categorical loan terms | Implemented and functionally tested |
| Final 10,000-row CSV and metadata on Spark | Delivered |
| Outcome-consistency and field-pair results | Completed for one seed |
| Complete fidelity and diversity audit of final CSV | Pending |
| Downstream utility evaluation of final CSV | Pending |
| Privacy attack evaluation | Pending |
| Multi-seed and out-of-market validation | Pending |

Results currently cover one state, one year, and one training seed. The holdout has informed previous development decisions. Independent data is needed to assess generalization.

## Suggested meeting statement

> We implemented a two-party vertical federated conditional GAN and delivered 10,000 synthetic mortgage applications on Spark. The generator takes application outcome as a condition and now produces integer numerical loan terms. Extending original training to 2,000 steps substantially reduced inconsistencies between outcomes and denial reasons. Sex-field conflicts and geographically fixed attributes remain problematic. We have initial field-pair fidelity results, while the final dataset still needs the complete diversity, utility, and privacy evaluations.
