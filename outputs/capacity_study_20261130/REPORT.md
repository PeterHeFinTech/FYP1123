# Federated capacity comparison

Selected width: 256, fixed using validation only.

Three seeds per width; 100 rounds each; identical different-schema parties. Sex fields excluded from fidelity/selection, retained in generated records. No feature-specific rules added.

Validation scores (lower better):
width
256    0.185898
512    0.189973

Test metrics, mean and standard deviation across three seeds:
             mean_pair_tv           mean_numeric_ks           duplicate_fraction     
                     mean       std            mean       std               mean  std
width action                                                                         
256   1          0.107558  0.003329        0.256045  0.013608                0.0  0.0
      2          0.186332  0.007235        0.265784  0.012080                0.0  0.0
      3          0.103645  0.001095        0.255602  0.012302                0.0  0.0
512   1          0.113867  0.005764        0.260704  0.024011                0.0  0.0
      2          0.176645  0.009479        0.238258  0.050274                0.0  0.0
      3          0.105277  0.001143        0.266105  0.010190                0.0  0.0

All six datasets and logs are retained. No best seed is selected. This is a controlled capacity test, not proof of generalization: historical data have been used before. Full tail/rare-combination/privacy audits remain necessary.

## Decision

Retain width 256. Width 512 worsened the predeclared validation score by approximately 2.2%. Test results are mixed, so extra complexity is not supported by this experiment. This does not establish that width 256 is optimal or that overfitting is absent. No further tuning was performed after seeing this test.

| Width | Originated pair TV | Approved/not accepted pair TV | Denied pair TV |
|---|---:|---:|---:|
| 256 | 0.1076 | 0.1863 | 0.1036 |
| 512 | 0.1139 | 0.1766 | 0.1053 |

Values are means across three seeds; lower is better. No best seed was chosen. The train/validation/test split differs from earlier experiments and all sex-related columns are excluded from these fidelity scores, so do not compare them directly with earlier report scores.

## Additional diversity audit

Per-field details are in diversity_by_field.csv. Summary medians across seeds, outcomes and applicable fields:

```text
       coverage  rare_coverage  iqr_ratio  tail_fraction
width                                                   
256         1.0       0.666667   1.086045       0.058207
512         1.0       0.500000   1.076087       0.054054
```

Coverage measures the fraction of reference categories appearing in an equally sized synthetic sample. Rare categories occur in at most 1% of that reference sample. IQR ratio is synthetic/reference (1 is ideal); tail fraction is synthetic mass outside reference 1st–99th percentiles. These descriptive checks have sampling uncertainty, especially in rare outcomes, and no real-to-real calibration here. Medians can hide bad fields; use the detailed CSV.

All six runs produced 10,000 rows and no exact within-synthetic duplicates. This does not establish privacy or absence of memorization. A new year or market is needed for external validation.
