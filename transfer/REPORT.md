# Federated GAN transfer to two financial datasets

The Taiwan default experiment met the ±0.02 tolerance for both AUC and balanced accuracy. The Portuguese subscription experiment missed it. Both generated datasets remain distinguishable from real records.

## Train on synthetic, test on real

Each class-balanced classifier trained on 10,000 real training rows or 10,000 synthetic rows and used the same untouched real test rows for scoring. All retained predictors were included. Values show real training → final synthetic training. Positive recall uses a 0.5 threshold.

| Task | Classifier | ROC AUC | Balanced accuracy | Positive recall |
|---|---|---|---|---|
| Default | Logistic | .7738 → .7631 | .6994 → .6944 | .5656 → .5649 |
| Default | Random forest | .7816 → .7748 | .7066 → .7040 | .5317 → .5347 |
| Subscription | Logistic | .7706 → .7496 | .7049 → .6813 | .6503 → .6815 |
| Subscription | Random forest | .7887 → .7494 | .7099 → .6837 | .5151 → .5085 |

## Fidelity

A separate random forest distinguished real from synthetic predictors, excluding the target. It used a 70/30 grouped split with up to 3,000 rows per source. Chance AUC is .50. The real control compares two random subsets of held-out records.

| Task | Real control | Initial GAN | Fine-tuned GAN | Final decoded | Final median numeric KS |
|---|---|---|---|---|---|
| Default | .4852 | .9928 | .9932 | .9825 | .0380 |
| Subscription | .4900 | .9994 | .9997 | .8451 | .0085 |

The final decoder improved detectability scores in both runs. Individual distributions can look close while combinations remain unrealistic. For example, the largest generated first-month bill exceeded 23 million versus under 1 million in training. Generated bank balances reached 473,530 versus 102,127 in training. These extremes were retained. Neither final file contained exact duplicate rows or exact training matches, which does not establish privacy.

## Data and split

- [UCI Taiwan credit card clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). Predict next-month default (1). Removed ID. 23 predictors. Train 19,477, validation 4,494, test 5,994. Shared age, credit limit, most recent payment status and bill. Groups A, B and C contain demographics and older repayment statuses, older bills, and payments respectively.
- [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing). Predict term-deposit subscription (yes) using bank-full.csv. Removed call duration because it is unavailable before the call ends. 15 predictors. Train 29,376, validation 6,779, test 9,040. Shared age, balance, housing loan and personal loan. Groups cover customer profile, current campaign and prior campaign history respectively.

Removed exact duplicate records after dropping excluded fields. Stratified 65/15/20 by outcome with seed 1130. Validation was reserved. Three simulated clients received disjoint, approximately equal stratified training rows and overlapping columns AB, BC and CA plus shared fields and outcome. See each schema.json. Neither dataset identifies separate banks. This tests schema differences within one population. Repeated bank customers may cross splits. It does not test future campaigns or unseen institutions.

## Implementation and reproduction

Retrained from scratch with seed 44. One global label-conditioned generator, width 256, local spectral-normalized discriminators and feature-owner aggregation. Initial 100 rounds × 20 local steps, then 30 × 10 with Wasserstein and sliced Wasserstein terms. Adapted the conditional output heads to each schema, including campaign history or repayment patterns, with 40 federated rounds and integer decoding. The final CSV includes this decoding. An initial evaluation exposed a shared random stream between label and age sampling. Decoding now uses independent seed 728451. Results are exploratory, with one training seed and test metrics seen during debugging.

From transfer/ with the downloaded archives, installed xlrd and Python environment containing torch, pandas, numpy, scipy and scikit-learn, run in a fresh copy to preserve existing outputs.

```bash
python3 prepare.py
for d in card bank; do
  bash run.sh "$d" && (cd "$d" && python3 ../decoder.py && python3 ../evaluate.py)
done
```

Each directory contains synthetic.csv, tstr.csv and audit.csv. The initial and tuned subdirectories retain intermediate samples and checkpoints.
