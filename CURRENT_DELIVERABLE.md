# Current deliverable

Use [seed 44](fidelity_lab/mixed/s44/synthetic.csv) as the default 10,000-row, 99-field synthetic HMDA dataset. Seeds [45](fidelity_lab/mixed/s45/synthetic.csv) and [46](fidelity_lab/mixed/s46/synthetic.csv) support reproducibility checks. Seed 44 is the default for consistency with the sampling command.

The deliverable combines the federated Wasserstein GAN checkpoints under `gan_trial` with the learned conditional output heads in `fidelity_lab/mixed/heads.pt`. See the [experiment report](fidelity_lab/REPORT.md) for sampling and evaluation.

On held-out real applications, random-forest detection AUC decreased from 0.9993 to 0.9342. The real-vs-real detector scored 0.4847. The 91-field real-trained TSTR baseline is close to 1.000 because reporting fields such as interest rate strongly reveal outcomes. The stricter 74-field benchmark gives substantially lower scores. The full privacy suite remains pending.
