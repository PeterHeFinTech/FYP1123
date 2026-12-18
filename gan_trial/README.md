# Federated GAN fine-tuning experiment

Run from this folder with the existing trusted FYP1123 checkpoints and original party files. Use a clean output directory for retraining. The included checkpoints already contain the trained weights.

```bash
bash train.sh
python3 evaluate.py ~/Documents/FYP1123 validation
python3 evaluate.py ~/Documents/FYP1123 heldout
OMP_NUM_THREADS=1 python3 robustness.py ~/Documents/FYP1123 heldout
python3 review.py
```

The original three clients resume their respective private discriminators and the matching global generator for seeds 44–46. Each run adds 30 rounds of ten local steps at learning rate 0.00005 with fresh Adam state. The generator still uses the original optimizer reset each round. Parameter arrays travel over local pipes. No new statistics leave clients. This remains a single-machine simulation. The coordinator still performs owner-normalized generator aggregation. No generated CSV is calibrated.

For each decision present in a batch, add to the adversarial generator loss 2.5 times the sum of the original marginal term, 1.5 times a numeric Wasserstein term and 3 times a sliced Wasserstein term. Average over decisions. Each numeric channel is masked by its VALUE indicator and softly bounded during loss calculation. The sliced term compares sorted projections on 64 random unit vectors across the four shared, varying predictors. This emphasizes the common TSTR task and cannot ensure arbitrary downstream utility.

Compare 10,000 records per arm with action_taken 1/2 vs 3. Validation has 5,084 rows and heldout has 6,780. Both come from the historical Delaware split. The 13-field control is evaluated centrally using the public simulation data. Logistic regression and random forest use the repository evaluator with classifier seed 42. The fresh-draw check uses histogram gradient boosting with two independent sampling seeds matched between generators. The membership check uses a nearest-neighbor proxy over four predictors and decision only. Exact matches normalize numeric strings. No formal privacy guarantee. Additional training and optimizer changes are confounded with the new losses.
