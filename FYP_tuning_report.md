# Federated synthetic mortgage data
## Model tuning and potential applications

We generated 10,000 mortgage applications with 99 fields per run using 2024 Delaware HMDA data. Three simulated banks held different records and overlapping fields. Each bank kept its discriminator local. The server averaged generator updates, using only participating banks that held a given field to update its output weights.

### How we tuned the model

1. **Improved the training loss.** We fine-tuned the 256-unit GAN for 30 additional rounds, with 10 local steps per round and a learning rate of 0.00005. For each application outcome, we added Wasserstein losses to match numerical distributions and relationships among income, loan amount, loan type and purpose.
2. **Tested alternatives.** Discriminator feature matching and auxiliary classifiers lowered validation balanced accuracy. FedProx reduced client drift by 36.6% but slightly lowered mean validation AUC. We retained the Wasserstein model.
3. **Improved how related fields are generated.** We froze the GAN and trained conditional output layers for 40 federated rounds. We selected related fields and numerical intervals manually. Banks learned the probabilities locally, including which geographic attributes belong together and which fees appear together. County–tract mismatches fell from 58.6% to 0.04% among records with valid-length tract codes.

### Results

We trained random forests on 10,000 real or synthetic applications and tested each on the same 6,780 real applications. Results average three seeds. The synthetic rows below report train-on-synthetic, test-on-real (TSTR) performance.

| Training data | 91 features · AUC | 91 features · Balanced accuracy | 74 features · AUC | 74 features · Balanced accuracy |
|---|---:|---:|---:|---:|
| Real baseline | 0.9998 | 0.9973 | 0.8743 | 0.7879 |
| Wasserstein GAN | 0.9991 | 0.9828 | 0.8194 | 0.7301 |
| GAN with conditional layers | 0.9994 | 0.9888 | 0.8281 | 0.7384 |

**The 91-feature benchmark has target leakage.** All 8,600 denied applications lacked a numerical interest rate. The classifier can use missing pricing information to infer the decision, inflating scores even for the real baseline.

**The 74-feature benchmark** removes 17 potential sources of leakage. Conditional layers improved AUC and balanced accuracy, though both remained about five percentage points below the real baseline. Some remaining fields may also be unavailable at application time.

**Fidelity.** Random forest detection AUC fell from 0.9993 to 0.9342, compared with 0.4847 for two real samples. Synthetic records remain readily distinguishable. A full privacy evaluation is pending.

### Proposed additional use cases

The mortgage benchmark can use the current HMDA data. The other applications would require retraining on relevant records with known outcomes.

| Sector | Use case | How to test synthetic data utility |
|---|---|---|
| Finance | Cross-bank mortgage benchmarking | Compare approval prediction across banks’ feature sets on the same real applications. |
| Finance | Credit card default prediction | Measure how many defaults a model detects at a fixed false-positive rate on real repayment records. |
| Finance | Transaction fraud detection | Compare the share of confirmed fraud cases caught within a fixed daily review budget. |
| Healthcare | Hospital readmission prediction | Compare 30-day readmission recall across hospitals on held-out patient records. |
| Manufacturing | Predictive maintenance | Measure how many equipment failures a model flags a week in advance at a fixed false-alarm rate. |
| Education | Student support planning | Compare how many students who later withdraw are identified within a fixed outreach capacity. |

[Dataset and checkpoints](https://github.com/PeterHeFinTech/FYP1123/blob/main/CURRENT_DELIVERABLE.md) · [Detailed evaluation](https://github.com/PeterHeFinTech/FYP1123/blob/main/fidelity_lab/REPORT.md)
