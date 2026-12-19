# Utility evaluation: action_taken (1,2 vs 3)

Predictors used: 85 (85 of 98 original non-target columns shared and eligible). Scores are task-specific and do not summarize general fidelity, diversity, or privacy.

| Direction | Classifier | Reference AUC | Comparison AUC | Reference balanced accuracy | Comparison balanced accuracy |
|---|---|---:|---:|---:|---:|
| TSTR | logistic_regression | 0.971 | 0.990 | 0.919 | 0.962 |
| TSTR | random_forest | 0.999 | 1.000 | 0.974 | 0.991 |
| TSTR | svm | 0.978 | 0.991 | 0.937 | 0.963 |
| TRTS | logistic_regression | 0.990 | 0.969 | 0.962 | 0.921 |
| TRTS | random_forest | 1.000 | 1.000 | 0.991 | 0.992 |
| TRTS | svm | 0.991 | 0.980 | 0.963 | 0.936 |

### TSTR

![TSTR utility comparison](figures/tstr_comparison.png)
### TRTS

![TRTS utility comparison](figures/trts_comparison.png)

## Interpretation

TSTR compares synthetic-trained models with size-matched real-trained baselines on the same real holdout. TRTS compares the same real-trained model on real and synthetic test rows. Interpret each classifier separately; differences can reflect the selected task, predictor set, sample size, or synthetic test distribution.

The metrics and confusion counts are in `utility_metrics.csv`; run inputs and settings are in `protocol.json` and `summary.json`.
