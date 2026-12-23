# Cross-dataset fidelity study

[Latest results, methodology and limitations](study/REPORT.md) · [Initial transfer experiments](REPORT.md)

| Dataset | Selected synthetic candidate | Evaluation |
|---|---|---|
| HMDA | [Seed 44](study/hmda_v2.csv), [45](study/hmda_v245.csv), [46](study/hmda_v246.csv) | [Test results](study/hmda_v2_test.csv) |
| Taiwan credit card | [10,000 records](study/card_v5.csv) | [Test results](study/card_v5_test.csv) |
| Portuguese bank marketing | [10,000 records](study/bank_v3.csv) | [Test results](study/bank_v3_test.csv) |

The candidates are experimental. The existing HMDA deliverable is unchanged. Baseline synthetic data for the two transfer tasks are in card/ and bank/. The study folder includes validation comparisons for earlier variants. Raw and client-level training files are excluded.

## Recreate the transfer splits

Install pandas, numpy, scipy, scikit-learn, torch and xlrd. From this directory, download the original UCI archives and run the preparation script before following the study report. The script recreates train, validation, test and simulated client files locally.

```bash
curl -fL https://archive.ics.uci.edu/static/public/222/bank+marketing.zip -o bank.zip
curl -fL https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip -o card.zip
python3 prepare.py
```

Data sources under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) include [Bank Marketing by Moro, Rita and Cortez](https://archive.ics.uci.edu/dataset/222/bank+marketing) and [Default of Credit Card Clients by Yeh](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). Synthetic outputs were generated from transformed data as described in the reports.
