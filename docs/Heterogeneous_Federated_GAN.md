# Federated generation with different bank schemas

## What changed

The horizontal FedAvg model required every client to hold all 99 HMDA columns. This experiment removes that requirement: each party holds a different subset of fields and its own application records. A global label-conditioned generator still emits the union: 98 predictor fields plus `action_taken`.

Each party keeps a complete generator copy and a discriminator sized to its own observed fields. It projects generated records onto those fields before comparing them with real local records. A structurally absent field is **not** converted into a missing-value token and is not imputed. Ordinary missing values within an observed field retain their existing encoding.

Only generator weights are aggregated. Discriminators, their optimizer states, records, per-record activations and per-record gradients stay local. Generator trunk parameters use sample-weighted FedAvg. Each output coordinate is averaged only over owners of its field, with weights renormalized among those owners. This avoids diluting updates with banks that cannot train that field. Sharing the trunk still allows interference between local objectives.

```mermaid
flowchart TB
    S[Server: global full-schema generator]
    S --> GA[Bank A: local full generator]
    S --> GB[Bank B: local full generator]
    S --> GC[Bank C: local full generator]
    GA --> PA[Select A's observed fields]
    GB --> PB[Select B's observed fields]
    GC --> PC[Select C's observed fields]
    PA --> DA[Local discriminator A]
    PB --> DB[Local discriminator B]
    PC --> DC[Local discriminator C]
    RA[Real local A records] --> DA
    RB[Real local B records] --> DB
    RC[Real local C records] --> DC
    DA -. Local training feedback .-> GA
    DB -. Local training feedback .-> GB
    DC -. Local training feedback .-> GC
    GA --> W[Aggregate generator weights by ownership]
    GB --> W
    GC --> W
    W --> S
    S --> O[Noise + outcome → all 99 columns]
```

This is federated parameter aggregation with local adversarial objectives, not a joint server discriminator or split-learning backpropagation protocol. It remains a simulation of clients as separate processes on Spark, not an isolated multi-bank deployment.

## Simulated schemas and records

The main experiment has three complementary schemas:

| Party | Common fields | Additional feature groups |
|---|---|---|
| A | Year, loan amount, income, loan type, loan purpose | Applicant + loan/institution/action details |
| B | Same five fields | Loan/institution/action details + property/geography |
| C | Same five fields | Applicant + property/geography |

These are 79 / 61 / 61 predictor columns respectively, plus the outcome. The sparse split has 42 / 42 / 24 predictors.

Every party also observes `action_taken`, the conditioning label. Applicant fields include applicant/co-applicant demographics and credit-score **types**, not actual credit scores. Property includes location, building information and census-tract statistics. Loan/institution/action details contain the remaining fields, including LEI, pricing, terms, AUS and denial reasons. Full ownership lists are saved in each run's `report.json`.

No party has all features. Every feature pair is observed together somewhere in this particular overlapping design; three-group relationships need not be. This overlap is a favorable experimental assumption, not a claim about real banks' schemas.

A sparse-schema stress test assigns just one private group to each party, retaining the same common fields. Its cross-group private pairs are never observed together. A full-schema control uses the same new algorithm, local discriminators and training budget, but gives all fields to all parties. This separates the effects of schema removal from the change in discriminator aggregation.

The existing 80/20 stratified split is retained: 27,116 training applications and 6,780 held-out applications. Training institutions are assigned by deterministic SHA-256(LEI) modulo 3, giving 10,736 / 10,105 / 6,275 records. The clients have different rows and outcome frequencies. These are groups of institutions, not three actual named banks. An HMDA row is an application, not a unique person. This experiment requires neither shared customers nor row matching.

## What the model can and cannot learn

Each local discriminator constrains a projection of the generated joint distribution. Overlapping fields connect these objectives, but do not determine an arbitrary full joint distribution. Even knowing every pairwise distribution does not uniquely specify all higher-order dependencies.

For example, observing income and loan amount at one bank, and income and property value at another, does not by itself determine the loan-amount/property-value relationship at fixed income. Shared noise does not supply the missing evidence. The model chooses one completion through its architecture and optimization; that completion is not guaranteed to match the real population.

Client populations also differ. A field observed only by some clients may have a biased vocabulary or distribution relative to the pooled population. Owner-only aggregation cannot recover values absent from every owner's training data, nor distinguish population shift from missing-schema effects. Adding a bank with suitable overlapping fields can provide more evidence; cryptographic machinery alone cannot create information no party observes.

## Assumptions and privacy limits

- Banks map corresponding fields to consistent names, units, category meanings and outcome definitions. The code assumes this semantic mapping is already done.
- Each output field must have at least one owner; each party has outcome labels. Coverage within each outcome also matters.
- Owners' observed data must be relevant to the population the generator is intended to represent. This is especially uncertain under institution-level non-IID splits.
- Clients participate synchronously. The server receives training-only vocabularies, numeric moments, record counts, outcome counts and generator parameters.
- There is no differential privacy, secure aggregation or formal privacy guarantee. Model updates and summaries can disclose information; keeping records and discriminators local alone is insufficient to establish privacy.
- The simulation harness initially reads a public complete table to construct partitions and a complete evaluation reference. Training workers receive only their assigned CSV columns. In deployment, `--party-csvs` bypasses that harness, but the current processes still share one machine/filesystem.

## Training and evaluation

All new runs use 100 rounds, 20 local updates per round, batch size 256, a 64-dimensional noise vector, two 256-unit generator hidden layers, local spectral-normalized discriminators, and the existing general marginal-matching penalty of 2.5. Generator Adam state resets after aggregation; discriminator weights and Adam state persist locally. No feature-specific relationship correction is added. Existing numeric decoding/formatting is reused; `loan_term` stays categorical.

Metrics compare each outcome separately using the existing evaluator. The mean pairwise total-variation distance uses all nonconstant field pairs after numeric quartile binning; lower is better. Numeric KS measures continuous marginal mismatch. Pairwise metrics are also separated into pairs co-observed by at least one bank versus never co-observed. `real_repeat` compares two disjoint real subsets to show sampling noise. These scores do not measure all higher-order relationships or prove privacy.

This held-out set has been inspected in prior development. Results are exploratory validation, not a fresh independent generalization test. No downstream classifier utility or privacy attack evaluation is rerun here.

## Results on Spark

All four runs completed 100 rounds on CPU and generated 10,000 rows with 99 columns. The main run took 237 seconds, its repeat 240 seconds, the sparse split 195 seconds, and the full-schema control 283 seconds. Runs overlapped in wall time, so these are not isolated hardware benchmarks. Six targeted unit tests passed, along with an end-to-end test using two different input CSV schemas.

Mean pairwise distribution error (lower is better):

| Run | Originated (1) | Approved, not accepted (2) | Denied (3) |
|---|---:|---:|---:|
| Real vs real sampling reference | 0.0474 | 0.1394 | 0.0452 |
| Previous full-schema FedAvg | 0.1039 | 0.1688 | 0.0946 |
| New algorithm, full-schema control | 0.1028 | 0.1736 | 0.0926 |
| Different overlapping schemas, seed 42 | 0.0963 | 0.1623 | 0.0935 |
| Different overlapping schemas, seed 43 | 0.1007 | 0.1778 | 0.0968 |
| Sparse-schema stress test | 0.1310 | 0.2049 | 0.1116 |

The overlapping design retains similar average pairwise fidelity despite removing fields from each client. Small differences do not establish superiority: only two overlapping-schema seeds were run, no confidence intervals were calculated, and the rare outcome uses only 99 records per comparison. The main run was designated seed 42 before evaluating; it was not chosen by ranking these results.

In the sparse design, 2,775 of 4,753 predictor pairs have no joint owner. After excluding pairs constant in the outcome-specific reference, the unobserved-pair errors are 0.1363 / 0.2064 / 0.1174. The corresponding real-vs-real distances are 0.0506 / 0.1435 / 0.0472. This is evidence of poorer fidelity in this stress test, not proof that missing joint observations alone caused the difference; client populations and learned category support change too.

**Important CSV interpretation:** `observed_pair_*` and `unobserved_pair_*` use the sparse split's ownership map for *every* source in this comparison. They are common subsets for comparison; a full-schema control does observe the pairs labeled “unobserved” under that sparse map. Counts vary by outcome because constant pairs are excluded.

### Remaining quality problems

- **Logical consistency is poor.** The main overlapping run has contradictory applicant-sex/derived-sex values in 25.19% / 26.07% / 29.58% of outcomes 1/2/3, versus zero in the real reference. Its repeat reaches 32.20% for denied records. These related fields are co-observed in this design, so this is not solely an absent-schema problem.
- **Continuous distributions still differ.** Mean numeric KS for the main run is 0.2202 / 0.2116 / 0.3078, versus real-vs-real 0.0498 / 0.0999 / 0.0333.
- **Outcome-dependent fields remain inconsistent.** The main run gives a specific denial reason to 11.79% of approved-but-not-accepted applications. Real data has none for that outcome. No hard-coded correction was applied.
- **Category support is restricted to owners.** The overlapping codec has 1,197 encoded coordinates, compared with the full-schema control's larger vocabulary. A generated field can be present while values observed only at non-owners remain unavailable to training; LEI is one example. All 99 output column names does not mean all population values or relationships have been recovered.
- All new runs have zero exact synthetic duplicates and zero fractional loan terms. This is a limited diagnostic, not proof of diversity, realism or privacy.

The architectural requirement is met; the data should remain experimental. In particular, do not interpret the small average pairwise distance as a clean bill of health for individual records.

![Fidelity and consistency comparison](heterogeneous_results.png)

Recommended artifact for inspecting the new architecture: `outputs/heterogeneous_overlap/synthetic.csv`. Its schema and assumptions are in `report.json`; exact coverage counts are in `schema_audit.json`. The second seed and stress test are retained separately. The full metrics are in `outputs/heterogeneous_evaluation.csv`.

## Running on Spark

```bash
cd /home/corelabtq/Desktop/FYP
PY=/home/corelabtq/Desktop/FYP-backup-20261121-221820/hmda/.venv-ctgan/bin/python
RAW=/home/corelabtq/Desktop/FYP-backup-20261121-221820/hmda/data/raw/hmda_2024_delaware.csv

# Use a new output folder for each run.
"$PY" heterogeneous_fedgan.py --raw "$RAW" \
  --out outputs/heterogeneous_new --schema-mode overlap --rounds 100

# A custom simulation schema: JSON array of field-name arrays, excluding action_taken.
# The union must cover all predictor columns in the supplied raw data.
"$PY" heterogeneous_fedgan.py --raw "$RAW" --schema-json schemas.json \
  --out outputs/heterogeneous_custom

# Existing bank CSVs can have different columns; all need action_taken.
"$PY" heterogeneous_fedgan.py --party-csvs bank_a.csv bank_b.csv bank_c.csv \
  --out outputs/heterogeneous_banks

"$PY" tools/evaluate_fedavg.py \
  --reference outputs/heterogeneous_overlap/heldout.csv \
  --runs outputs/fedavg_sn_long outputs/heterogeneous_full_control \
         outputs/heterogeneous_overlap outputs/heterogeneous_overlap_s43 outputs/heterogeneous_sparse \
  --schema-report outputs/heterogeneous_sparse/report.json \
  --out outputs/heterogeneous_evaluation.csv
```

Outputs include `synthetic.csv`, `report.json`, `loss.csv`, a global generator checkpoint, and local discriminator checkpoints. Simulation training CSVs, held-out data and checkpoints remain gitignored. Custom bank input CSVs must also be kept outside version control.
