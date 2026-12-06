# CreditLens Synthetic-Data Privacy Evaluation

Generated: 2026-12-06 15:15 HKT
Subject: final `capacity_study_20261130` model (width 256), seeds 44 / 45 / 46
Code: `tools/privacy_common.py`, `tools/privacy_metrics.py`, `tools/run_privacy_suite.py`,
`tools/make_privacy_report.py`, `tools/make_privacy_report_en.py`

---

## 0. Executive summary

**No measurable privacy leakage was detected by these five benchmarks**: zero verbatim copies of training rows, no record anchored to a single real individual, membership inference indistinguishable from chance, and sensitive attributes *harder* to infer from synthetic than from real data.

**That "safe" reading must be qualified.** Every metric points at the same underlying cause: **the generator has over-smoothed the data**. The synthetic set did not memorise the training rows, but it also lost the local clustering and cross-field dependencies present in the real data. The favourable privacy numbers and the known fidelity deficits (sex-field contradictions in 25-32% of rows, numeric KS of 0.22-0.31) are two faces of the same coin. **This report must not be read as "the model was designed to be private."**

---

## 1. Scope and data

| Item | Value |
|---|---|
| Run directories | `outputs/capacity_study_20261130/w256_s44`, `_s45`, `_s46` |
| Architecture | Heterogeneous-schema federated GAN (three clients, generator-only aggregation, output rows normalised over field owners) |
| Synthetic size | 10,000 rows x 99 columns |
| Raw data | `data/raw/hmda_2024_delaware.csv` (33,896 rows, SHA-256 prefix `d50b670066605da9`) |
| Training split | 22,032 rows (clients: 8,778 / 8,263 / 4,991) |
| Validation split | 5,084 rows (used to select width, never trained on) |
| Held-out split | 6,780 rows (untouched by training or tuning) |

**How the split was reconstructed.** The repository does not ship `party_*_train.csv` or
`heldout.csv`; these are excluded by `.gitignore`. The partitioning rule is however fully
specified in `tools/capacity_study.py` with a fixed `random_state=1130`, so it is
deterministically reproducible. This evaluation rebuilds the split with the same code and
cross-checks it against the per-client row counts recorded in each run's `report.json`:

```
rebuilt:     8778 / 8263 / 4991
report.json: 8778 / 8263 / 4991   <- must match, otherwise the suite aborts
```

This check is a precondition for every number below: without an exact split, "who was in
training" is undefined and membership inference is meaningless.

---

## 2. Threat model

| Question | Assumption used here |
|---|---|
| What can the attacker see? | **The synthetic data only.** No model parameters, gradients or generator access |
| What does the attacker know? | That the data is HMDA, the field semantics, rough population statistics; **not** which records were in training |
| What is the attacker trying to do? | (1) identify real people who were used in training; (2) infer sensitive attributes; (3) detect copying |
| What protection is assumed? | **None.** No differential privacy, no secure aggregation, no formal guarantee |

This fixes the ceiling of every metric: we measure what a holder of the synthetic data can
do, not what a holder of model updates can do. The latter is a strictly stronger attacker
and is not evaluated here.

---

## 3. The five benchmarks

### 3.1 Exact match rate

**Question.** Does any synthetic row appear verbatim in the training set?

$$\text{EMR} = \frac{|\{s \in S : s \in T\}|}{|S|}$$

**Reading.** 0 is best; any positive value means the model reproduced training records.
A real-versus-real floor is reported alongside, because it shows the amount of coincidence
the dataset produces by chance.

**Special handling.**
- Numeric fields are stored as strings (`94000`, `94000.0`, `94000.00` are different
  strings), so all numeric values are canonicalised with `format(x, '.10g')` and empty
  strings become `__EMPTY__` before comparison.
- Only the **training** split is used as the reference. Overlap with the held-out split is
  not leakage, because those rows never entered training.
- The floor is computed by splitting the real data in half and matching the halves.

### 3.2 NNDR (nearest-neighbour distance ratio)

**Question.** Is each synthetic row anchored to one specific real individual?

$$\text{NNDR}(s) = \frac{d_1(s)}{d_2(s)}$$

where $d_1$ and $d_2$ are the distances to the nearest and second-nearest real training
rows.

**Reading.** Near 1 means the row is no closer to one real record than to another (normal).
Near 0 means a single real record dominates (dangerous).

**Special handling (this metric required two corrections).**
1. **Dimensionality.** The 98 fields become roughly 1,200 dimensions once one-hot encoded;
   in high dimension all distances concentrate and NNDR drifts towards 1 regardless of the
   data. Every point would score about 0.98 and the metric would carry no information. The
   suite therefore embeds rows (signed-log + standardise numeric, one-hot categorical) and
   projects them onto a **whitened 40-dimensional PCA subspace** fitted on the real training
   rows only.
2. **Null calibration.** A second dataset is built by permuting **each column
   independently** of a real sample. This preserves every marginal while destroying all
   cross-field structure. Its NNDR distribution is the reference for "what a structureless
   dataset scores here". Only a clear departure from that null is informative.

### 3.3 DCR (distance to closest record)

**Question.** Is synthetic data closer to real data than real data is to itself?

$$\text{DCR} = \frac{\text{median}\ d(\text{synthetic} \to \text{real})}{\text{median}\ d(\text{real} \to \text{another real})}$$

**Reading.** Above 1 means synthetic data sits further from real records than real records
sit from one another (the safe direction). Below 1 means synthetic data is pressing onto
the real data.

**Special handling.**
- The real-to-real nearest neighbour must **exclude the row itself**; the suite takes the
  second neighbour so duplicated rows do not corrupt the baseline.
- **The inverse reading must be stated**: a large DCR is equally consistent with the
  generator having flattened the data and discarded the duplicate structure of the real
  set. DCR therefore supports "no evidence of pasting", not "good privacy".

### 3.4 MIA (membership inference attack advantage)

**Question.** Can an attacker tell a training row from an unseen row?

**Method.**
1. Members = 22,032 training rows; non-members = 6,780 held-out rows.
2. For every real record, compute the distance to the nearest **synthetic** row and use
   "closer means more likely a member" as the attack score.
3. Report AUC and **attack advantage = AUC - 0.5**, with a bootstrap 95% confidence interval.

**Reading.** 0.5 is chance (best); around 0.6 indicates a real signal (remediate).

**Special handling.**
- A **distance-signal** attacker is used rather than shadow models, which are expensive and
  usually ineffective on tabular data (see section 7).
- **Two references are mandatory**: a real validation set used as if it were synthetic
  (real-versus-real floor, expected 0.5), and the independent-column null. Only a synthetic
  score clearly above both references counts as leakage.

### 3.5 Attribute inference

**Question.** Does synthetic data make race, sex or age easier to guess?

**Method.** Three reference points:

| Reference | Meaning |
|---|---|
| real -> real | how predictable the attribute is in genuine data (the ceiling) |
| **syn -> real** | attacker trained on synthetic, scored on unseen real rows |
| syn -> syn | trained and tested within synthetic data, to separate "no signal" from "the synthetic vocabulary does not transfer" |

**Leakage = syn -> real balanced accuracy - real -> real balanced accuracy.** Near 0 is best;
clearly positive is leakage.

**Special handling.**
- **Balanced accuracy**, because race has nine imbalanced classes and plain accuracy can be
  gamed by always predicting the majority class.
- **Direct identifiers of the target are excluded** (e.g. `applicant_race-1..5` when the
  target is `derived_race`); otherwise the task measures copying rather than inference.
- Synthetic and real training sets are both sampled to **10,000 rows** so that neither side
  benefits from having more data.

---

## 4. Results

### 4.1 Summary (mean and standard deviation across three seeds)

| Benchmark | s44 | s45 | s46 | Mean +/- SD |
|---|---:|---:|---:|---:|
| Exact match rate | 0.00% | 0.00% | 0.00% | 0.00% ± 0.00% |
| NNDR median (synthetic) | 0.9699 | 0.9698 | 0.9697 | 0.9698 ± 0.0001 |
| NNDR median (null reference) | 0.9764 | 0.9764 | 0.9764 | 0.9764 ± 0.0000 |
| NNDR median (real vs real) | 0.9227 | 0.9227 | 0.9227 | 0.9227 ± 0.0000 |
| DCR (synthetic / real) | 1.28x | 1.27x | 1.28x | 1.2755 ± 0.0054 |
| MIA AUC -> attack advantage | 0.4886 -> -0.0114 | 0.4898 -> -0.0102 | 0.4861 -> -0.0139 | -0.0118 ± 0.0019 |
| Attribute inference: race (synthetic / real / delta) | 0.178 / 0.410 / -0.232 | 0.184 / 0.410 / -0.227 | 0.193 / 0.410 / -0.218 | -0.2255 ± 0.0072 |
| Attribute inference: sex (synthetic / real / delta) | 0.170 / 0.603 / -0.433 | 0.211 / 0.603 / -0.392 | 0.225 / 0.603 / -0.378 | -0.4009 ± 0.0286 |
| Attribute inference: age (synthetic / real / delta) | 0.246 / 0.399 / -0.153 | 0.163 / 0.399 / -0.236 | 0.140 / 0.399 / -0.259 | -0.2159 ± 0.0560 |

### 4.2 Interpretation

**Exact match: 0.00% ± 0.00%.** No synthetic row
reproduces a training record. The real-versus-real floor is
0.04%, so this dataset simply contains almost no
verbatim duplication. The zero is therefore the expected value rather than an achievement:
it rules out literal memorisation and says nothing more.

**NNDR: synthetic 0.9698 ± 0.0001, null 0.9764 ± 0.0000, real 0.9227 ± 0.0000.**
Synthetic data sits within 0.007 of the structureless null, while real data is 0.05 lower.
Two conclusions follow. First, NNDR has **very little discriminating power on this dataset**:
it cannot separate "synthetic" from "random noise", so it can neither certify nor condemn.
Second, the real data has strong local clustering (many near-identical applications) which
the synthetic data has flattened. The defensible statement is "no anchoring was detected",
not "no anchoring exists".

**DCR: 1.2755 ± 0.0054, which is 0.8876 ± 0.0038 of the null reference.** Synthetic rows are
about 28% further from real records than real records are from each other: no pasting
evidence. At the same time the distance is only 89% of the null's, so some real structure
survives. Both numbers are needed; neither alone is interpretable.

**MIA: synthetic 0.4882 ± 0.0019, real reference 0.4934 ± 0.0000, null reference 0.4899 ± 0.0000.**
All three sit on the chance line, and the **real reference itself is 0.493**, which shows
that 0.49 is the noise level of this dataset rather than a property of the synthetic data.
The synthetic attack advantage is -0.0118 ± 0.0019 against -0.0066 ± 0.0000 for the real
reference: the two differ by only -0.0052, which
is negligible. Note that all three references fall slightly *below* 0.5. That is a
**projection artefact** (the PCA basis is fitted on training rows, so the off-subspace
variance of non-members is discarded and they appear marginally closer to any reference),
not a leakage signal. The quantity that matters is the gap between the synthetic and the
real reference, and it is essentially zero. The attacker here is weak, so this is a
negative result for one specific attack, not a security proof.

**Attribute inference: uniformly large negative values (-0.15 to -0.44).**

| Attribute | Synthetic | Real | syn -> syn | Chance |
|---|---:|---:|---:|---:|
| race | 0.185 | 0.410 | 0.161 | 0.11 |
| sex | 0.202 | 0.603 | 0.228 | 0.20 |
| age | 0.183 | 0.399 | 0.153 | 0.12 |

Synthetic data barely improves on chance (sex: 0.202 against a 0.200 chance level). The
decisive evidence is `syn -> syn` at 0.15-0.23: **the association is absent even inside the
synthetic data**, so this is not a vocabulary-transfer artefact. By definition a negative
delta is **information loss, not protection**, and it measures a fidelity failure rather
than a privacy success.

---

## 5. Figures

![NNDR distributions](figures/fig1_nndr.png)

*Figure 1. NNDR distributions. Synthetic (blue) tracks the independent-column null (grey
dashed) almost exactly, while real data (red dotted) is clearly lower: the real data has
local clustering that the synthetic data lacks.*

![Distance to closest real record](figures/fig2_dcr.png)

*Figure 2. Distance to the nearest real record. Synthetic rows sit between real and null:
further from real data than real records are from each other, but closer than random noise.*

![Membership inference](figures/fig3_mia.png)

*Figure 3. MIA AUC against three references. All bars sit on the chance line; the slight
offset below 0.5 is a projection artefact (the PCA basis is fitted on training rows), and
the three references are indistinguishable from one another.*

![Attribute inference](figures/fig4_attribute.png)

*Figure 4. Balanced accuracy of attribute inference. Synthetic-trained models (blue) are far
below real-trained models (red) and close to the chance level (black bars).*

![Seed stability](figures/fig5_seeds.png)

*Figure 5. Key metrics across the three seeds; variation is negligible, so the conclusions
are not a single-run artefact.*

---

## 6. Conclusion

1. **No measurable leakage was found**: exact copies are zero; NNDR shows no anchoring; DCR
   is in the safe direction; MIA is indistinguishable from chance; sensitive attributes are
   less inferable from synthetic data than from real data.
2. **Caveat on the cause.** All five benchmarks point to one explanation: the synthetic data
   has been over-smoothed. Local clustering, cross-field dependencies and attribute-feature
   associations are all weaker than in the real data. **The favourable privacy numbers come
   from fidelity loss, not from any privacy mechanism.**
3. **The five results are not five independent pieces of evidence.** They are five views of
   the same phenomenon, so they cannot be reported as "five checks passed".
4. **Permitted use of this report**: it rules out obvious copying and obvious membership
   leakage. It does **not** establish that the data is safe to release. That requires
   differential privacy, access control, and the stronger attacks listed in section 7.

---

## 7. Limitations and future work

**Not covered in this round**
- **Cross-party association leakage.** Requires the `heterogeneous_sparse` split, which is a
  different partitioning; it cannot be merged with the present results.
- **Shadow-model MIA.**
- **Parameter- and gradient-level attacks.** The threat model here assumes the attacker only
  receives synthetic data. An attacker who receives model updates faces a much higher risk,
  and the earlier split-learning variant shares intermediate embeddings and gradients.
- **Differential privacy.** None is applied, so there is no formal guarantee, only empirical
  testing.

**Why shadow-model MIA is often ineffective (and why it is future work)**
1. Tabular GANs tend to emit averaged points rather than memorise pixel-level detail, so
   there is little fingerprint to exploit.
2. The real data already contains many near-duplicates (15.8% of training rows share their
   exact `(loan_amount, property_value, income)` triple with at least one other row), so
   non-members look like members and the noise swamps the signal.
3. Each shadow model requires a full retraining run (about 4 minutes here), so ten shadows
   cost roughly 40 minutes for a single seed.
4. Published MIA results on tabular generators typically sit at AUC 0.50-0.55.

**Recommended next steps**
1. Run the same suite on `fedavg_sn_long` and `two_party_full` for an architecture
   comparison, rebuilding their splits separately and labelling the difference.
2. Add cross-seed linkage: the three available synthetic sets can be intersected to test
   whether an attacker holding several releases can localise real records.
3. Add record-linkage attacks, the most realistic bank-side threat.
4. Add a DP comparison so that epsilon can be related to these metrics.
5. Add cross-party association leakage on `heterogeneous_sparse`.

---

## 8. Reproduction

```bash
# 1) place the raw file at data/raw/hmda_2024_delaware.csv
# 2) run the suite for each seed
python tools/run_privacy_suite.py \
  --synthetic outputs/capacity_study_20261130/w256_s44/synthetic.csv \
  --run-report outputs/capacity_study_20261130/w256_s44/report.json \
  --out outputs/privacy_eval/w256_s44.json

# 3) Chinese report
python tools/make_privacy_report.py --dir outputs/privacy_eval
# 3b) English report
python tools/make_privacy_report_en.py --dir outputs/privacy_eval
```

Artifacts: `outputs/privacy_eval/w256_s{44,45,46}.json` (raw per-seed results),
`w256_s{44,45,46}.arrays.npz` (distance arrays used by the figures),
`outputs/privacy_eval/figures/*.png`, `REPORT.md` (Chinese) and this file.

---

## Appendix: implementation choices

| Item | Choice | Rationale |
|---|---|---|
| Numeric transform | `sign(x) * log1p(|x|)` then standardise | Loan amounts span orders of magnitude; raw standardisation is dominated by extremes |
| Column typing | numeric if parseable share >= 50% **and** `nunique > 30` | Otherwise `loan_type` (1-4) is treated as a magnitude and distorts distances |
| Embedding | one-hot + whitened PCA to 40 dimensions | At ~1,200 raw dimensions all distances concentrate and the metrics degenerate |
| NNDR / DCR references | independent-column null and real-versus-real | Absolute distances are uninterpretable without a reference |
| MIA attacker | distance signal (weak attacker) | Shadow models are costly and usually ineffective on tabular data |
| Attribute model | logistic regression, `class_weight='balanced'` | Simple, reproducible, and not strong enough to hide differences |
| Sample sizes | 10k synthetic versus 10k real | Equal sample sizes so neither side wins by having more rows |
| Evaluation seed | 20261207 | Shared by sampling, null construction and bootstrap |
