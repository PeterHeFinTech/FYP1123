# Which fields reveal synthetic financial records?

**Bank marketing is the strongest candidate.** The card and mortgage files remain easy to detect. Keep the original files alongside these candidates. All mean TSTR AUC and balanced accuracy changes stayed within the project's 0.02 tolerance. Some individual metrics declined.

## Held-out evaluation

Lower detector ROC AUC is better down to 0.5. Each comparison uses the previous final synthetic file as baseline, not the original untuned GAN.

| Dataset | Detector AUC before → after | Detector runs before → after |
|---|---|---|
| HMDA | .9342 → .9267 | .9403 → .9247, .9387 → .9447, .9236 → .9106 |
| Taiwan credit | .9851 → .9184 | .9826 → .9204, .9875 → .9234, .9851 → .9114 |
| Bank marketing | .8359 → .6625 | .8367 → .6806, .8409 → .6432, .8302 → .6636 |

HMDA uses three synthetic seeds (44–46) with detector seeds 144–146. The two transfer datasets use one synthetic seed (44) with three detector splits (42–44). Their previous single-split results differed slightly because the revised duplicate grouping excludes the outcome. The random forest sees up to 3,000 rows per source and a grouped 70/30 split. Grouping depends on row content, so changing values can change detector fold assignments. The small HMDA improvement is tentative.

The historical HMDA detector includes action_taken and purchaser_type. Its field list differs from the 91-predictor TSTR list and it drops constants. Removing action_taken gave .9323 → .9271. This sensitivity check suggests the outcome alone does not explain detection. The other detectors exclude their outcome.

## Which fields mattered?

Validation permutation importance measures the drop in detector AUC after independently shuffling one entire field across detector test records, averaged over three permutations. The diagnostic uses seed 44 and a separate forest with one-hot encoding and median numerical imputation. The drops are neither additive nor proof of causation.

| Dataset | Leading baseline fields and AUC drop | Leading remaining fields |
|---|---|---|
| HMDA | property_value .029, loan_amount .022, aus-1 .012 | property_value, loan_to_value_ratio, open-end_line_of_credit |
| Taiwan credit | BILL_AMT6 .030, BILL_AMT4 .030, BILL_AMT5 .019 | PAY_AMT5, BILL_AMT6, PAY_AMT4 |
| Bank marketing | month .143, balance .100, contact .076, housing .058 | housing, month, age |

### Changes and validation checks

The global generator, local discriminators, client partitions and GAN aggregation were frozen. I trained additional conditional output heads on the original client training partitions, then sampled replacement fields from these heads using the existing synthetic rows as input. This is a second decoding stage, not GAN retraining. Only clients holding all required columns contribute to a head. Local softmax updates are averaged by client size over 40 rounds. Sparse contexts fall back to less specific heads or the original output. Numeric encodings and conditioning fields are dataset-specific. This is a single-process simulation with separate party tables, no secure aggregation or formal privacy guarantee.

- **HMDA v2** models loan amount using purpose, outcome, lien, income band and loan type. Property value uses amount and LTV bands, lien, purpose and outcome. The underwriting code depends on credit line type, loan type, outcome and purpose. For seed 44 the median absolute gap between 100 × loan amount / property value and reported LTV fell from 34.90 to 11.54 points versus 1.38 in validation. This is a diagnostic, not an accounting identity. Missing property values worsened from 5.11% to 3.73% versus 5.29% real.
- **Taiwan v5** models repayment status, successive bills and payments with signed log bins for amounts. Zero sixth-month bills rose from 1.46% to 12.79% versus 13.22% real. However, the rank correlation between months five and six deteriorated from .745 to .703 versus .901 real. One duplicate row appeared among 10,000. Payment relationships still need work.
- **Bank v3** models balance, marital status, month, day and campaign count using related context. Zero balances rose from 2.42% to 7.53% versus 7.77% real. Among May contacts, unknown contact type rose from 34.24% to 54.68% versus 57.25% real.

## TSTR on the same held-out real rows

Each classifier trains on 10,000 synthetic rows. Recall means denial for HMDA, default for credit and subscription for marketing. The 91-feature HMDA benchmark includes outcome proxies such as interest rate. Use the 74-field numbers for the more conservative comparison.

| Dataset | Classifier | AUC before → after | Balanced accuracy | Recall |
|---|---|---|---|---|
| HMDA 74 | Logistic | .8309 → .8287 | .7524 → .7518 | .7233 → .7209 |
| HMDA 74 | RF | .8281 → .8336 | .7384 → .7464 | .6545 → .6643 |
| HMDA 91 | Logistic | .9960 → .9963 | .9880 → .9876 | .9994 → .9990 |
| HMDA 91 | RF | .9994 → .9996 | .9888 → .9885 | 1.000 → 1.000 |
| Credit | Logistic | .7631 → .7659 | .6944 → .7027 | .5649 → .5649 |
| Credit | RF | .7748 → .7718 | .7040 → .7050 | .5347 → .5339 |
| Marketing | Logistic | .7496 → .7691 | .6813 → .7043 | .6815 → .6664 |
| Marketing | RF | .7494 → .7862 | .6837 → .7127 | .5085 → .5397 |

These are exploratory comparisons. Variants were screened using validation, with held-out comparisons for the chosen variants only. The same real test partitions were used in older project experiments. The results do not establish statistical non-inferiority or generalization to other banks.

## Files and reproduction

Run from this folder using the existing transfer files and the repository root. The default candidate files are hmda_v2.csv, bank_v3.csv and card_v5.csv. HMDA seeds 45 and 46 are hmda_v245.csv and hmda_v246.csv. All originals are preserved. The *_importance.csv files contain full rankings. The *_test.csv files contain individual results.

```bash
python3 diag.py
python3 v2.py hmda
python3 v3.py bank
python3 v5.py
python3 checks.py
python3 fast.py test base,v2 hmda
python3 fast.py test base,v3 bank
python3 fast.py test base,v5 card
```

The fast runner omits unused real-training and auxiliary detector fits. score.py provides the full runner with the same arguments. Replace test with val to evaluate validation records.
