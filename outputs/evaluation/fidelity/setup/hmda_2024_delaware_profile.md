# Draft Dataset Schema Profile

> Descriptive output for human review. Inferred types and identifier flags are heuristics, not approved domain semantics.

- **Input:** `/mnt/c/Users/33508/Desktop/credit_lens/temp/hmda_2024_delaware.csv`
- **SHA-256:** `d50b670066605da9041870415d7b63d2eb2d51fe1bd35f2f489d2cc7835a1c4f`
- **Rows:** 33,896
- **Columns:** 99
- **Profiled:** 2026-12-05T15:22:28.946073+00:00

## Column overview

| Column | Inferred type | Empty | Distinct | Numeric parse | Identifier candidate |
|---|---|---:|---:|---:|:---:|
| `activity_year` | numeric_candidate | 0 (0.0%) | 1 | 100.0% | no |
| `lei` | categorical_or_text | 0 (0.0%) | 507 | 0.0% | yes |
| `derived_msa-md` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `state_code` | categorical_or_text | 0 (0.0%) | 1 | 0.0% | no |
| `county_code` | numeric_candidate | 0 (0.0%) | 4 | 100.0% | no |
| `census_tract` | numeric_candidate | 0 (0.0%) | 256 | 100.0% | yes |
| `conforming_loan_limit` | categorical_or_text | 0 (0.0%) | 3 | 0.0% | no |
| `derived_loan_product_type` | categorical_or_text | 0 (0.0%) | 8 | 0.0% | no |
| `derived_dwelling_category` | categorical_or_text | 0 (0.0%) | 4 | 0.0% | no |
| `derived_ethnicity` | categorical_or_text | 0 (0.0%) | 5 | 0.0% | no |
| `derived_race` | categorical_or_text | 0 (0.0%) | 9 | 0.0% | no |
| `derived_sex` | categorical_or_text | 0 (0.0%) | 4 | 0.0% | no |
| `action_taken` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `purchaser_type` | numeric_candidate | 0 (0.0%) | 11 | 100.0% | no |
| `preapproval` | numeric_candidate | 0 (0.0%) | 2 | 100.0% | no |
| `loan_type` | numeric_candidate | 0 (0.0%) | 4 | 100.0% | no |
| `loan_purpose` | numeric_candidate | 0 (0.0%) | 6 | 100.0% | no |
| `lien_status` | numeric_candidate | 0 (0.0%) | 2 | 100.0% | no |
| `reverse_mortgage` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `open-end_line_of_credit` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `business_or_commercial_purpose` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `loan_amount` | numeric_candidate | 0 (0.0%) | 221 | 100.0% | no |
| `loan_to_value_ratio` | numeric_candidate | 0 (0.0%) | 15,567 | 100.0% | no |
| `interest_rate` | numeric_candidate | 0 (0.0%) | 1,156 | 100.0% | no |
| `rate_spread` | numeric_candidate | 0 (0.0%) | 5,750 | 100.0% | no |
| `hoepa_status` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `total_loan_costs` | numeric_candidate | 0 (0.0%) | 15,965 | 100.0% | no |
| `total_points_and_fees` | numeric_candidate | 0 (0.0%) | 295 | 100.0% | no |
| `origination_charges` | numeric_candidate | 0 (0.0%) | 11,250 | 100.0% | no |
| `discount_points` | numeric_candidate | 7,071 (20.9%) | 8,919 | 100.0% | no |
| `lender_credits` | numeric_candidate | 11,191 (33.0%) | 3,774 | 100.0% | no |
| `loan_term` | numeric_candidate | 0 (0.0%) | 154 | 100.0% | no |
| `prepayment_penalty_term` | numeric_candidate | 0 (0.0%) | 8 | 100.0% | no |
| `intro_rate_period` | numeric_candidate | 0 (0.0%) | 31 | 100.0% | no |
| `negative_amortization` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `interest_only_payment` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `balloon_payment` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `other_nonamortizing_features` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `property_value` | numeric_candidate | 0 (0.0%) | 302 | 100.0% | no |
| `construction_method` | numeric_candidate | 0 (0.0%) | 2 | 100.0% | no |
| `occupancy_type` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `manufactured_home_secured_property_type` | numeric_candidate | 0 (0.0%) | 4 | 100.0% | no |
| `manufactured_home_land_property_interest` | numeric_candidate | 0 (0.0%) | 6 | 100.0% | no |
| `total_units` | numeric_candidate | 0 (0.0%) | 9 | 99.8% | no |
| `multifamily_affordable_units` | numeric_candidate | 0 (0.0%) | 5 | 100.0% | no |
| `income` | numeric_candidate | 0 (0.0%) | 899 | 100.0% | no |
| `debt_to_income_ratio` | categorical_or_text | 0 (0.0%) | 21 | 47.4% | no |
| `applicant_credit_score_type` | numeric_candidate | 0 (0.0%) | 14 | 100.0% | no |
| `co-applicant_credit_score_type` | numeric_candidate | 0 (0.0%) | 14 | 100.0% | no |
| `applicant_ethnicity-1` | numeric_candidate | 19 (0.1%) | 8 | 100.0% | no |
| `applicant_ethnicity-2` | numeric_candidate | 32,615 (96.2%) | 6 | 100.0% | no |
| `applicant_ethnicity-3` | numeric_candidate | 33,860 (99.9%) | 5 | 100.0% | no |
| `applicant_ethnicity-4` | numeric_candidate | 33,894 (100.0%) | 2 | 100.0% | no |
| `applicant_ethnicity-5` | empty | 33,896 (100.0%) | 0 | 0.0% | no |
| `co-applicant_ethnicity-1` | numeric_candidate | 8 (0.0%) | 9 | 100.0% | no |
| `co-applicant_ethnicity-2` | numeric_candidate | 33,468 (98.7%) | 6 | 100.0% | no |
| `co-applicant_ethnicity-3` | numeric_candidate | 33,886 (100.0%) | 4 | 100.0% | no |
| `co-applicant_ethnicity-4` | empty | 33,896 (100.0%) | 0 | 0.0% | no |
| `co-applicant_ethnicity-5` | empty | 33,896 (100.0%) | 0 | 0.0% | no |
| `applicant_ethnicity_observed` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `co-applicant_ethnicity_observed` | numeric_candidate | 0 (0.0%) | 4 | 100.0% | no |
| `applicant_race-1` | numeric_candidate | 12 (0.0%) | 16 | 100.0% | no |
| `applicant_race-2` | numeric_candidate | 32,246 (95.1%) | 16 | 100.0% | no |
| `applicant_race-3` | numeric_candidate | 33,777 (99.6%) | 14 | 100.0% | no |
| `applicant_race-4` | numeric_candidate | 33,876 (99.9%) | 8 | 100.0% | no |
| `applicant_race-5` | numeric_candidate | 33,891 (100.0%) | 4 | 100.0% | no |
| `co-applicant_race-1` | numeric_candidate | 2 (0.0%) | 16 | 100.0% | no |
| `co-applicant_race-2` | numeric_candidate | 33,375 (98.5%) | 14 | 100.0% | no |
| `co-applicant_race-3` | numeric_candidate | 33,869 (99.9%) | 11 | 100.0% | no |
| `co-applicant_race-4` | numeric_candidate | 33,895 (100.0%) | 1 | 100.0% | no |
| `co-applicant_race-5` | empty | 33,896 (100.0%) | 0 | 0.0% | no |
| `applicant_race_observed` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `co-applicant_race_observed` | numeric_candidate | 0 (0.0%) | 4 | 100.0% | no |
| `applicant_sex` | numeric_candidate | 0 (0.0%) | 5 | 100.0% | no |
| `co-applicant_sex` | numeric_candidate | 0 (0.0%) | 6 | 100.0% | no |
| `applicant_sex_observed` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `co-applicant_sex_observed` | numeric_candidate | 0 (0.0%) | 4 | 100.0% | no |
| `applicant_age` | categorical_or_text | 0 (0.0%) | 8 | 2.0% | no |
| `co-applicant_age` | categorical_or_text | 0 (0.0%) | 9 | 1.2% | no |
| `applicant_age_above_62` | categorical_or_text | 0 (0.0%) | 3 | 0.0% | no |
| `co-applicant_age_above_62` | categorical_or_text | 0 (0.0%) | 3 | 0.0% | no |
| `submission_of_application` | numeric_candidate | 0 (0.0%) | 3 | 100.0% | no |
| `initially_payable_to_institution` | numeric_candidate | 0 (0.0%) | 4 | 100.0% | no |
| `aus-1` | numeric_candidate | 0 (0.0%) | 8 | 100.0% | no |
| `aus-2` | numeric_candidate | 31,799 (93.8%) | 5 | 100.0% | no |
| `aus-3` | numeric_candidate | 33,211 (98.0%) | 5 | 100.0% | no |
| `aus-4` | numeric_candidate | 33,483 (98.8%) | 3 | 100.0% | no |
| `aus-5` | numeric_candidate | 33,503 (98.8%) | 3 | 100.0% | no |
| `denial_reason-1` | numeric_candidate | 0 (0.0%) | 11 | 100.0% | no |
| `denial_reason-2` | numeric_candidate | 31,941 (94.2%) | 8 | 100.0% | no |
| `denial_reason-3` | numeric_candidate | 33,609 (99.2%) | 8 | 100.0% | no |
| `denial_reason-4` | numeric_candidate | 33,861 (99.9%) | 4 | 100.0% | no |
| `tract_population` | numeric_candidate | 0 (0.0%) | 254 | 100.0% | yes |
| `tract_minority_population_percent` | numeric_candidate | 0 (0.0%) | 253 | 100.0% | yes |
| `ffiec_msa_md_median_family_income` | numeric_candidate | 0 (0.0%) | 4 | 100.0% | no |
| `tract_to_msa_income_percentage` | numeric_candidate | 0 (0.0%) | 117 | 100.0% | yes |
| `tract_owner_occupied_units` | numeric_candidate | 0 (0.0%) | 238 | 100.0% | yes |
| `tract_one_to_four_family_homes` | numeric_candidate | 0 (0.0%) | 243 | 100.0% | yes |
| `tract_median_age_of_housing_units` | numeric_candidate | 0 (0.0%) | 62 | 100.0% | yes |

## Review checklist

- Confirm each field's meaning and whether numeric-looking values are measurements, codes, or ordinal categories.
- Review empty and special-token handling field by field; do not apply one global missing-value rule without domain review.
- Confirm identifier candidates and decide whether to include them in each metric family.
- Select domain-relevant fields, relationship pairs, conditional groups, and any prediction target explicitly.
- Save approved decisions in a versioned dataset schema; do not treat this generated profile as an approved schema.

Detailed counts, top values, and numeric summaries are in the companion JSON file.
