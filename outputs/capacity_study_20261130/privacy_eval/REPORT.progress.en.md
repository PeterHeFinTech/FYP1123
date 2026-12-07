# Privacy Evaluation of the Synthetic HMDA Data - Progress Report

**Model:** `capacity_study_20261130`, width 256 (final selected configuration)
**Data:** three generated sets, seeds 44 / 45 / 46, 10,000 rows x 99 columns each
**Reference:** 22,032 real training rows (seen by the model) and 6,780 held-out rows (never seen)
**Date:** 2026-12-07

---

## At a glance

| Abbrev. | Full name | Asks |
|---|---|---|
| **EMR** | Exact Match Rate | Does any generated row copy a training row verbatim? |
| **NNDR** | Nearest Neighbor Distance Ratio | Is a generated row anchored to one specific individual? |
| **DCR** | Distance to Closest Record | Is generated data closer to real data than real data is to itself? |
| **AIA** | Attribute Inference Attack | Does generated data make sensitive attributes easier to guess? |

| # | Benchmark | Result | Verdict |
|---|---|---|---|
| 1 | **EMR** - Exact Match Rate | 0.00% in all seeds | No verbatim copying |
| 2 | **NNDR** - Nearest Neighbor Distance Ratio | 0.985 (structureless baseline 0.988) | No anchoring detected; weak metric |
| 3 | **DCR** - Distance to Closest Record | 1.56x further away | No pasting evidence |
| 4 | **AIA** - Attribute Inference Attack | -0.40 to -0.22 vs real | Much harder, i.e. information lost |

**One-line summary.** None of the four checks found measurable leakage. But the same checks show *why*: the generated data has lost the joint structure of the real data. The favourable privacy numbers come from the model being under-fitted, not from any privacy mechanism. Membership inference is **not** part of this round - see the last section.

---

## Benchmark 1 - EMR (Exact Match Rate): is any training row copied verbatim?

**What it measures.** The simplest leakage test there is. Take every generated row and ask whether an identical row exists in the data the model was trained on. A generator that outputs training records verbatim has memorised them; nothing else is needed to call that a leak.

**How it was run.** Numbers were normalised first, because `94000`, `94000.0` and `94000.00` are different strings but the same value. The comparison used the training split only; matching a held-out row is not leakage, since the model never saw it. A real-versus-real comparison is reported as a floor, because two halves of real data also overlap by chance.

**Results**

| | Seed 44 | Seed 45 | Seed 46 | Mean |
|---|---:|---:|---:|---:|
| Exact copies | 0.00% | 0.00% | 0.00% | 0.00% |
| Real-versus-real floor | - | - | - | 0.04% |

**Reading.** Zero in every seed, and the floor shows the real data barely repeats itself either. So the zero is the expected value rather than an achievement: it rules out literal memorisation and says nothing more. This benchmark is a gate, not a result.

*No figure: all three seeds are exactly zero, so there is nothing to plot.*

---

## Benchmark 2 - NNDR (Nearest Neighbor Distance Ratio): is a row anchored to one real person?

**What it measures.** A more sensitive form of copying. For each generated row we find the closest and the second-closest real record. If the closest one is far nearer than everything else, the generated row is effectively a portrait of that individual. If the two distances are similar, the row sits in a populated region and is not tied to anybody in particular.

**How it was run.** Two corrections were necessary and both matter for interpretation.

First, dimensionality. Expanding categorical fields into one-hot columns pushes 98 fields into the thousands of dimensions, and in that regime all distances look alike - every row would score close to 1 regardless of what the data contains. This version therefore compares rows with **exact Gower distance (each field compared on its own: numeric scaled by range, categorical by equality, then averaged over fields)**.

Second, a baseline. We build a deliberately structureless dataset (each column shuffled independently, so every marginal survives but all relationships are destroyed) and score it the same way. If the generated data scores like that null, the metric is telling us nothing.

**Results**

| | Seed 44 | Seed 45 | Seed 46 | Mean +/- SD |
|---|---:|---:|---:|---:|
| Generated data | 0.9849 | 0.9846 | 0.9843 | 0.9846 ± 0.0003 |
| Structureless baseline | 0.9883 | 0.9883 | 0.9883 | 0.9883 ± 0.0000 |
| Real data | 0.9476 | 0.9476 | 0.9476 | 0.9476 ± 0.0000 |

**Reading.** The generated data scores 0.985, the structureless baseline 0.988 - a gap of 0.004. **No anchoring was detected.** But the same numbers show the benchmark is close to blind here: it cannot separate generated data from random noise, so it can neither clear nor condemn the model. Meanwhile real data scores 0.948, well below both, which tells us the real data contains strong local clustering (many near-identical applications) that the generated data does not reproduce.

![NNDR distributions](figures/fig1_nndr.png)

*Generated rows (blue) track the structureless baseline (grey) almost exactly. Real data (red) sits far lower.*

---

## Benchmark 3 - DCR (Distance to Closest Record): is generated data closer to real data than real data is to itself?

**What it measures.** A distance test with a built-in yardstick. For every generated row we measure the distance to the nearest real record; for every real record we measure the distance to the nearest *other* real record. If generated rows sit noticeably closer to real data than real rows sit to each other, the generator is pressing onto the training set.

**How it was run.** A row is always excluded from being its own neighbour, so duplicated real rows do not corrupt the baseline. The structureless null is reported again, to show whether the generated data is closer to real data than random noise would be.

**Results**

| | Seed 44 | Seed 45 | Seed 46 | Mean +/- SD |
|---|---:|---:|---:|---:|
| Generated distance / real distance | 1.56x | 1.56x | 1.56x | 1.5585 ± 0.0020 |
| Generated distance / null distance | 0.796x | 0.794x | 0.794x | 0.7947 ± 0.0010 |

**Reading.** Generated rows are about **56% further** from real data than real rows are from each other, so there is no evidence of pasting. At the same time they are only 79% as far as the structureless null, so some real structure does survive. Both numbers are needed: the first says "not copied", the second says "not noise either". What neither says is whether the model is *private* - a large gap here is equally consistent with the generator having flattened the data.

![Distance to nearest real record](figures/fig2_dcr.png)

*Generated rows (blue) sit between real data (red, closest) and the structureless null (grey, furthest).*

---

## Benchmark 4 - AIA (Attribute Inference Attack): does generated data make sensitive attributes easier to guess?

**What it measures.** Whether the generated data teaches an attacker something about race, sex or age that the real data does not already reveal. This is the benchmark that matters most in a banking context, because those are the attributes regulators care about.

**How it was run.** Three models are trained with identical settings, differing only in the training data: one on generated data, one on real data, one on half the generated data (to test whether any signal exists *inside* the generated set at all). All three are scored on the same held-out real rows. The reported figure is balanced accuracy minus the real-data baseline, so a positive number means the generated data makes the attribute easier to guess than reality does. Direct identifiers of the target are excluded, otherwise the task measures copying rather than inference.

**Results**

| Attribute | s44 | s45 | s46 | Real | Generated to generated | Chance | Advantage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Race | 0.178 | 0.184 | 0.193 | 0.410 | 0.161 | 0.11 | -0.2255 ± 0.0072 |
| Sex | 0.170 | 0.211 | 0.225 | 0.603 | 0.228 | 0.20 | -0.4009 ± 0.0286 |
| Age | 0.246 | 0.163 | 0.140 | 0.399 | 0.153 | 0.12 | -0.2159 ± 0.0560 |

**Reading.** Every attribute is strongly negative: generated data makes race, sex and age **harder** to guess than real data does, in some cases barely above chance (sex: 0.202 against a chance level of 0.200). The decisive evidence is the "generated to generated" column at 0.15-0.23 - **the association is absent even inside the generated data**, so this is not an artefact of changing data source. By definition a negative value is *information loss, not protection*: it measures a fidelity failure, not a privacy success.

![Attribute inference](figures/fig4_attribute.png)

*Generated-trained models (blue) fall far below real-trained models (red) and sit near the chance level (black bars).*

---

## Stability across seeds

![Seed stability](figures/fig5_seeds.png)

All four benchmarks were run on three independently trained models. Variation is negligible for every metric, so the conclusions are not a single-run artefact.

---

## What this means

1. **No measurable leakage in any of the four checks.** No verbatim copying, no anchoring to an individual, no pasting onto the training set, no attribute amplification.
2. **The checks are not independent evidence.** They share one explanation - the generated data has lost the joint structure of the real data - so they should be reported as one coherent finding, not as five separate passes.
3. **The privacy result is a by-product of under-fitting.** There is no differential privacy, no noise injection, no aggregation protection in this pipeline. The data looks safe because it is smoothed, and it will stop looking safe as soon as fidelity improves.
4. **Permitted claim:** obvious copying and obvious attribute amplification are ruled out. **Not permitted:** "the model is private" or "the data is safe to release".

## Not evaluated this round: membership inference

Membership inference (MIA) is deliberately **absent** from the results above. A distance-only screening version was run - members = the 22,032 training rows, non-members = the 6,780 held-out rows, score = distance to the nearest generated row - and it produced AUC 0.4925 / 0.4917 / 0.4929 across the three seeds, against 0.4911 for the real-data reference.

That screening is not reported as a finding: it uses one dimension, trains no attack model, and its small offset below 0.5 was not explained. A proper test needs shadow models, which is listed as the next step below.

## Caveats worth raising in the meeting

- **MIA is not done.** Everything above concerns copying and attribute inference only; the membership question is open.
- The threat model only grants the attacker the generated data. It says nothing about someone holding model parameters, model updates, or multiple published releases.
- NNDR has little discriminating power on this dataset: generated data and random noise score almost identically.
- The three seeds share one architecture, one dataset and one year. External validity is untested.
- Cross-party association leakage (the federated-specific risk) was not evaluated in this round.

## Suggested next steps

1. Re-run the same four benchmarks on the two baseline architectures (FedAvg, split learning) to check whether the pattern is architecture-independent - an initial comparison on `fedavg_sn_long` shows the same shape.
2. Repeat the suite after any fidelity improvement, so that the privacy-versus-fidelity trade-off becomes a measured curve rather than a single point.
3. **Run a real MIA**: train shadow generators on data subsets and use their behaviour (likelihood, loss, distance) to train an attack classifier, replacing the single-distance screening.
4. Add a record-linkage attack (an attacker holding part of a real customer list), the most realistic bank-side threat.
5. Add cross-party association leakage using the sparse-schema partition.
6. Repeat attribute inference with gradient boosting, to rule out "the classifier was too weak".
