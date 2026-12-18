**[Current deliverable and download links](CURRENT_DELIVERABLE.md)**

# CreditLens
CreditLens generates synthetic mortgage applications conditioned on the reported application outcome. Experiments use public Delaware HMDA records. The latest heterogeneous-schema model uses three clients with different columns and institution groups; earlier aligned split-learning and identical-schema FedAvg models remain as baselines.

Place the 2024 Delaware CSV at `data/raw/hmda_2024_delaware.csv`. Install PyTorch and the packages in `requirements/base.txt`. From the repository root, train the label-conditioned GAN to create the aligned partitions, then train the federated version:

```sh
python run.py conditioned --full-schema --epochs 6 --seed 42 --out outputs/conditioned_new
python run.py federated --source outputs/conditioned_new --epochs 6 --steps 100 --rows 10000 --out outputs/federated_new
```

Each command requires a fresh output directory. Both generate loan terms from observed categories. The original continuous-term federated experiment can be reproduced with `--no-categorical-loan-term`.

[Historical quality audit](docs/CreditLens_Progress_Walkthrough.md)

[New FedAvg GAN implementation, assumptions and results](docs/FedAvg_Feasibility.md)

## Different feature schemas across banks

`heterogeneous_fedgan.py` trains a full-schema generator using banks with different observed columns. Each bank keeps its own discriminator; only generator parameters are aggregated, with output updates normalized over field owners. See [architecture, assumptions and experiments](docs/Heterogeneous_Federated_GAN.md). The generator produces all 99 HMDA columns, but unobserved joint relationships are not guaranteed to be recoverable.

Use `python run.py heterogeneous --help` for simulated or existing bank CSV inputs. The earlier `fedavg` command remains the identical-schema baseline.
