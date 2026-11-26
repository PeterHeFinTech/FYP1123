# CreditLens
CreditLens generates synthetic mortgage applications conditioned on the reported application outcome. The two experiments use public Delaware HMDA records aligned across two simulated parties.

Place the 2024 Delaware CSV at `data/raw/hmda_2024_delaware.csv`. Install PyTorch and the packages in `requirements/base.txt`. From the repository root, train the label-conditioned GAN to create the aligned partitions, then train the federated version:

```sh
python run.py conditioned --full-schema --epochs 6 --seed 42 --out outputs/conditioned_new
python run.py federated --source outputs/conditioned_new --epochs 6 --steps 100 --rows 10000 --out outputs/federated_new
```

Each command requires a fresh output directory. Both generate loan terms from observed categories. The original continuous-term federated experiment can be reproduced with `--no-categorical-loan-term`.

[Historical quality audit](docs/CreditLens_Progress_Walkthrough.md)

[New FedAvg GAN implementation, assumptions and results](docs/FedAvg_Feasibility.md)
