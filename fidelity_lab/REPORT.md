# HMDA fidelity and predictive utility

## Evaluation

The 2024 Delaware split uses 22,032 training, 5,084 validation and 6,780 test applications. The existing stratified seed 1130 split was reconstructed and verified against both saved real evaluation files. Each arm trained on 10,000 rows per seed. The complete real training rows are used only in the public simulation benchmark. No bank gains additional columns in training. Actions 1 and 2 count as approved and 3 as denied. The discriminator used in training is separate from the independent random forest detector. The detector scores distinguishability, where chance is 0.5.

The initial TSTR benchmark uses the repository's 91 predictors. Excluded fields are action_taken, lei, census_tract, purchaser_type and four denial reasons. A second 74-field sensitivity check removes pricing, fees, HOEPA status, introductory and penalty terms, underwriting system codes and credit score types. Both include every eligible column in their respective protocols. Neither is a verified application-time feature set. The 91-field task has important outcome proxies. No denied application has a numeric interest rate in the raw data.

## Mean TSTR on the real holdout

The previous model is gan_trial. The candidate is mixed. The rows below average seeds 44, 45 and 46. The same two classifier configurations and same test rows were used for each comparison.

| Fields | Classifier | Training source | AUC | Balanced accuracy | Denied recall | Approved recall |
|---|---|---|---:|---:|---:|---:|
| 91 | logistic | Real | 0.99916 | 0.99814 | 0.99806 | 0.99822 |
| 91 | logistic | gan_trial | 0.98088 | 0.97278 | 0.99496 | 0.95059 |
| 91 | logistic | mixed | 0.99602 | 0.98795 | 0.99942 | 0.97648 |
| 91 | random_forest | Real | 0.99985 | 0.99731 | 0.99574 | 0.99888 |
| 91 | random_forest | gan_trial | 0.99914 | 0.98284 | 1.00000 | 0.96568 |
| 91 | random_forest | mixed | 0.99936 | 0.98877 | 1.00000 | 0.97754 |
| 74 | logistic | Real | 0.86617 | 0.77900 | 0.73198 | 0.82602 |
| 74 | logistic | gan_trial | 0.81951 | 0.73937 | 0.72597 | 0.75277 |
| 74 | logistic | mixed | 0.83086 | 0.75241 | 0.72326 | 0.78155 |
| 74 | random_forest | Real | 0.87428 | 0.78792 | 0.70950 | 0.86634 |
| 74 | random_forest | gan_trial | 0.81944 | 0.73014 | 0.64031 | 0.81996 |
| 74 | random_forest | mixed | 0.82814 | 0.73836 | 0.65446 | 0.82227 |

## Detector

The earlier report samples 3,000 rows per source from the full population and each synthetic dataset. That population includes training records. Confirmation instead uses a real reference drawn only from the test partition and changes the detector split seeds to 144–146. Scores below average three runs.

| Real reference | Old RF AUC | New RF AUC | Real vs real |
|---|---:|---:|---:|
| Full population | 0.99962 | 0.91173 | 0.50754 |
| Held-out real | 0.99931 | 0.93418 | 0.48468 |

## Model and limitations

The original three-client architecture, base generator weights, private discriminators and owner-weighted aggregation are preserved. A second training phase fits additional conditional categorical output heads for the sampling decoder. These are separate from adversarial training. Each participating client fits local softmax updates for fields it owns. The coordinator averages those parameters by client size across owners over 40 rounds. The decoder uses generated parent fields to sample related outputs, including tract attributes, demographic combinations, reporting patterns and discretized prices. The application decision conditions some heads. Parent sets and bins were chosen manually. No test rows are used to fit these parameters. The additional heads require per-field vocabularies and model updates, which can leak information about uncommon categories. This simulation has no formal privacy guarantee.

Validation screened three variants. The first left fees unchanged. The next used coarse price bins, which created unrealistic value grids. The final version distinguishes common point values from fractional values. The full-population detector was inspected during development, and the historical test split has been used in previous work. Results are exploratory. Some auxiliary logistic detectors reached their iteration limit. The random forest comparisons do not depend on their convergence. No exact training copies or duplicate complete synthetic rows were found after normalizing numeric strings. That check does not replace a privacy audit.

## Sampling

Keep the sibling gan_trial directory with its code, reports and checkpoints. From fidelity_lab run the following command with a new output filename.

```bash
python3 sample.py --model 44 --draw 2027 --rows 10000 --out new_samples.csv
```

The final decoder weights are mixed/heads.pt. The original GAN checkpoint alone does not produce the improved data. The sample command has reproduced the seed 44 dataset byte for byte. Training uses extended.py and pricing.py. Run full.py with the dataset directory and split name to repeat TSTR, and use confirm.py to repeat the detector confirmation. Those evaluation scripts expect the local FYP1123 repository in ~/Documents.
