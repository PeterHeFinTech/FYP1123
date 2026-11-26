# FedAvg GAN tuning results

Experiments completed on Spark CPU. Each run generates 10,000 rows. Three clients independently train complete generators and discriminators, followed by sample-weighted aggregation.

## Changes

Spectral normalization constrains discriminator linear layers. Local per-field distribution loss compares outcome-specific encoded means, category frequencies and numeric standard deviations, weighted by 2.5. It applies uniformly across fields. Larger models use width 512 in the generator and first discriminator layer. No targeted business-rule penalties were introduced. Spectral power-iteration vectors are retained from one client rather than averaged, and updated by subsequent power iterations. Learned weights are averaged.

## Comparison

All runs use 20 local steps per round. Most use 30 rounds, totaling 1,800 client updates. The longer run uses 100 rounds and 6,000 client updates. It therefore has a larger training budget. Seed is 42 unless indicated.

|Configuration|Originated TV|Approved, not accepted TV|Denied TV|
|---|---:|---:|---:|
|Original|0.3437|0.4364|0.4610|
|Spectral norm|0.2619|0.3217|0.2913|
|SN + marginal|0.1257|0.2149|0.1703|
|SN + marginal, 512|0.1137|0.1968|0.1225|
|SN + marginal, 100 rounds|0.1039|0.1688|0.0946|
|SN + marginal, seed 43|0.1223|0.2163|0.1650|
|512, seed 43|0.1094|0.1822|0.1142|
|Real vs real|0.0474|0.1394|0.0452|

![Field-pair errors](fedavg_tuning.png)

## Interpretation

Spectral normalization improves average pairwise errors relative to the original run. Adding the field-distribution loss improves them further. Increasing width improves these errors in both tested seeds. The 100-round, width-256 run has the lowest pairwise errors among trained candidates.

For the longer run, specific denial reasons occur in 0.03% of originated applications and reason code 10 occurs in 2.29% of denied applications. Sex-conflict rates remain 24.45%, 23.93%, and 28.26% by outcome. Fractional numerical loan terms and exact duplicate rows are zero. Numeric KS errors remain substantial. Larger models do not improve every consistency measure.

The 100-round run is an experimental candidate at outputs/fedavg_sn_long/synthetic.csv. It has only one tested seed. The 30-round combined and larger configurations each have two seeds. The reused holdout has informed configuration selection, so results need independent confirmation. Classifier utility, out-of-market generalization and privacy attacks remain untested.

## Assumptions

This remains horizontal FedAvg with common complete schemas, local labels, shared preprocessing summaries, a trusted coordinator and synchronous participation. Clients are groups of institutions. Complementary private-column generation remains a separate unresolved setting.

## Reproduce

Run from the Spark project root, supplying the local raw-data path and a new output directory.

    python fedavg_gan.py --raw data/raw/hmda_2024_delaware.csv --out outputs/new_sn_long --spectral --marginal-weight 2.5 --rounds 100

Three tests passed for aggregation, codec alignment, and spectral-state aggregation/backpropagation. Full metrics are in outputs/fedavg_tuning_results.csv.
