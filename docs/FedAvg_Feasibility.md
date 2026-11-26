# FedAvg GAN implementation and assumptions

Prepared on 26 November 2026.

## Architecture

Each client owns a complete conditional generator and discriminator. Every round starts with identical server weights. Clients train both networks locally, return parameters, and receive the sample-weighted average of each network.

This implements a horizontal federated baseline. It changes the feature-ownership setting from the earlier complementary-column experiment. Generation across different private columns remains unresolved by this method.

```mermaid
flowchart TB
    S[Server global G and D] --> A[Client A local GAN]
    S --> B[Client B local GAN]
    S --> C[Client C local GAN]
    A --> W[Sample-weighted parameter aggregation]
    B --> W
    C --> W
    W --> S
```

## Assumptions

| Assumption | Consequence |
|---|---|
| Same complete schema and field meanings at each client | Corresponding model parameters describe the same features. Complementary private columns require additional methodology. |
| Local outcome labels available | Each client can train independently. |
| Categorical vocabularies, counts and log-value moments shared | Encoding is aligned from training-only summaries. These summaries can leak information. |
| Trusted coordinator receives individual model updates | Secure aggregation and differential privacy remain unimplemented. |
| Synchronous participation each round | Dropout recovery and malicious participants are outside this prototype. |
| Institutions grouped by deterministic LEI hashing | Each client represents a group of banks, rather than a single bank. |
| Independent processes on one Spark server | Distributed network latency and deployment security are untested. |

Shared customers, row alignment, identical category availability, equal dataset sizes, identical label proportions and synchronized real/fake minibatches are unnecessary. HMDA lacks person-level identifiers, so customer overlap is not measured.

The simulation driver partitions public raw data before training. The coordinator subsequently uses summaries and parameter updates. Private production deployment would require client-side ingestion and an explicit privacy mechanism.

## Experiment

The original split uses seed 42, with 27,116 training and 6,780 heldout applications. Only training records contribute to encoding. Client sizes are 10,736, 10,105 and 6,275, covering 176, 148 and 157 institutions. Aggregation weights are approximately 0.396, 0.373 and 0.231.

The generator has layers 67 → 256 → 256 → 1,392. The discriminator has layers 1,395 → 256 → 128 → 1. Training uses a conditional adversarial objective. Loan term is categorical. There are no business-rule penalties.

Each federated run uses 30 rounds with 20 local steps per client, totaling 600 updates per client and 1,800 client updates overall. Each step samples 256 rows with replacement. Adam states reset after receiving global weights. Training seeds are 42 and 43.

The pooled reference uses one client, 30 rounds and 60 steps per round, matching total training examples processed. It uses seed 42. Each run generates 10,000 rows. Runs execute on Spark CPU.

## Usage

```sh
python fedavg_gan.py --raw data/raw/hmda_2024_delaware.csv --out outputs/fedavg_new --clients 3 --rounds 30 --local-steps 20 --seed 42
```

Choose a new output directory. Checkpoints include weights, codec and labels. Local training partitions and heldout records are ignored by Git. The `fedavg` command is also available through `run.py`.

The existing `federated_hmda.py` implements vertical split learning. The new `fedavg_gan.py` implements model averaging.

## Evaluation scope

Use equal sample sizes within each outcome. Measure binned field-pair total variation, numeric KS distances, duplicates, fractional terms and diagnostic consistency rates. Real-versus-real comparisons establish finite-sample discrepancies. These statistics do not assess all higher-order dependencies.

The holdout has informed earlier development, so this experiment cannot establish independent generalization. Privacy attacks and downstream classifier utility are still pending.

## Results

|Run|Originated pair TV|Approved, not accepted pair TV|Denied pair TV|
|---|---:|---:|---:|
|fedavg_pooled_reference|0.4376|0.4641|0.4571|
|fedavg_three_clients|0.3437|0.4364|0.4610|
|fedavg_three_clients_seed43|0.4106|0.3700|0.3073|
|real_repeat|0.0474|0.1394|0.0452|

![Equal-sample field-pair errors](fedavg_results.png)

No exact duplicate rows or fractional numerical loan terms were found in these outputs. However, numeric KS errors are large. Among denied applications, reason code 10 appears in 99.68% for seed 42 and 27.58% for seed 43, versus 0% in real holdout. This exposes unstable conditional learning. Sex-conflict rates are also high. The pooled standard-GAN reference is poor, so it cannot establish whether aggregation itself caused the problems. The plain adversarial objective and optimizer schedule differ from the earlier split-learning model.

These results establish that local copies and aggregation execute, but do not establish acceptable synthetic quality. The delivered split-learning dataset remains the existing project deliverable. The new outputs are experimental. The implementation uses no targeted consistency rules.

Tests passed for sample-weighted parameter averaging, disjoint categorical vocabularies, missing numeric values and pooled preprocessing moments. Three full training runs completed on Spark. Detailed results are in outputs/fedavg_evaluation.csv.
