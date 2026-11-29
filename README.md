# Target Trial Emulation on OMOP: Early Anticoagulation in the ICU

## At a glance

| | |
|---|---|
| **Question** | Does starting anticoagulation within 24 hours of ICU admission change 28-day mortality? (target trial emulation) |
| **Data** | MIMIC-IV Demo in the OMOP Common Data Model v0.9 (PhysioNet): 67 eligible new users, 36 treated. |
| **Methods** | Target trial emulation (synchronised time zero, new-user design), propensity scores, stabilised IPTW, AIPW with bootstrap CIs, overlap weights, weighted Kaplan-Meier and Cox, E-values. |
| **Key result** | No detectable effect: risk difference **+0.8 points** (95% CI −7.9 to +10.2), hazard ratio 1.26 (0.29–5.49), with only 8 deaths. This is a methods demonstration, not clinical evidence. |
| **Engineering** | 15 tests (immortal-time bias, weights, end-to-end estimates), Docker. |

![Covariate balance (Love plot)](reports/love_plot_smd.png)

A reproducible, CPU-only **real-world evidence** pipeline. It emulates a randomised trial of **starting anticoagulation within the first 24 hours of ICU admission** versus not starting it, using the public **MIMIC-IV Demo in the OMOP Common Data Model** (PhysioNet, v0.9). The pipeline:

1. downloads the OMOP CDM tables and verifies them against PhysioNet's published SHA-256 sums;
2. builds a new-user cohort with a **synchronised time zero**, which prevents immortal-time bias, and **confounders measured strictly before treatment**;
3. estimates effects with **stabilised IPTW**, **doubly robust AIPW** with 2,000-resample bootstrap confidence intervals, **weighted Kaplan–Meier** curves and a **weighted Cox** model;
4. checks positivity and covariate balance (SMD / Love plot) and quantifies robustness to unmeasured confounding with **E-values**.

Every number and chart below comes from a real end-to-end run on the downloaded data, reproduced in a clean Docker build.

> **Read this first: sample size.** The demo contains 100 patients. After the eligibility rules, **67 patients** remain, with **8 deaths within 28 days** (4 per arm). Every effect estimate is therefore extremely imprecise; for example, the weighted Cox hazard-ratio interval runs from 0.29 to 5.49. This repository demonstrates a **correct, fully audited TTE workflow** that is ready to point at the full MIMIC-IV OMOP database. **It is not evidence for or against early anticoagulation.**

---

## 1. Target trial protocol (TARGET framework)

| Protocol element | Target trial (ideal RCT) | Emulation in MIMIC-IV Demo OMOP |
|---|---|---|
| **Eligibility criteria** | Adults admitted to an ICU, alive and hospitalised 24 h after ICU admission, not already receiving anticoagulation | First ICU stay per patient (`visit_detail` at an ICU `care_site`). Age ≥ 18. Alive (`death`) and not discharged (`visit_occurrence`) at ICU admission + 24 h. **New user:** no systemic anticoagulant in the index hospitalisation before ICU admission + 1 h |
| **Treatment strategies** | (1) Start a systemic anticoagulant within the first 24 h of ICU care; (0) do not start one in that window | (1) First systemic anticoagulant (`drug_exposure`: heparin SC/IV, enoxaparin and other LMWH, fondaparinux, DOAC, warfarin, argatroban, bivalirudin) between **1 h and 24 h** after ICU admission; (0) none in that window. Heparin line flushes, catheter locks and dialysis-circuit heparin are excluded |
| **Assignment procedures** | Randomisation | Assignment emulated as random conditional on 16 baseline confounders. Analysed with stabilised IPTW, AIPW and overlap weights |
| **Follow-up period** | From randomisation for 28 days | **Time zero = ICU admission + 24 h**, when eligibility is confirmed and treatment status is fully determined, for both arms. Follow-up runs to death or day 28 |
| **Outcome** | 28-day all-cause mortality | **Primary:** death from any cause within 28 days of t0 (`death`, which includes out-of-hospital deaths linked from state records). **Secondary:** not discharged alive by day 7 after t0 |
| **Causal contrast** | Intention-to-treat effect | Observational analogue of the intention-to-treat effect of *initiating* anticoagulation in the window (no adherence adjustment after t0). Estimands: ATE (risk difference, risk ratio, hazard ratio) and, secondarily, ATO (overlap population) |
| **Analysis plan** | Compare 28-day risks between arms | L2-penalised logistic propensity score → stabilised IPTW truncated at the 1st/99th percentiles → balance (\|SMD\| < 0.10 target) → IPTW and AIPW risk differences and ratios with 2,000-resample percentile bootstrap CIs → sIPTW-weighted Kaplan–Meier curves and weighted Cox with robust SEs → E-values |

### Why this design has no immortal time
Treatment can start at any time up to hour 24. If follow-up began at ICU admission, treated patients would be guaranteed to survive until their first dose, and that "immortal" time would make treatment look protective. Here **eligibility, assignment and the start of follow-up all coincide at t0 = hour 24**:
* both arms must be alive and in hospital at t0;
* treatment status is fully known by t0;
* deaths are counted only after t0.

### Why confounders cannot be affected by treatment
Confounders come from the window **[ICU admission − 24 h, ICU admission + 1 h)**, and treatment can begin only at hour 1 or later. So every confounder precedes every first dose, and therefore t0. The tests verify this record by record using the audit file `baseline_audit.parquet`. Comorbidities are counted from **prior** hospitalisations only, because diagnosis codes of the index stay are assigned at discharge and would leak post-baseline information.

**Baseline confounders (16):**
* demographics and history: age, sex, prior comorbidity count, prior hospital admissions;
* care setting: surgical/cardiac vs medical ICU;
* last baseline vitals: heart rate, mean arterial pressure, respiratory rate, SpO₂;
* last baseline labs: creatinine, platelets, hemoglobin, WBC, lactate;
* missing-data indicators: no baseline vitals; no baseline labs.

Before imputation, 22% of patients lack baseline vitals and 27–39% lack baseline labs. Missing values are median-imputed, and the two missingness indicators enter the propensity model.

## 2. Data engineering notes

* **Source:** PhysioNet *MIMIC-IV demo data in the OMOP CDM* v0.9 (open access, ODbL). Ten CSV tables, each verified against PhysioNet's `SHA256SUMS.txt`. A tracked `reports/data_manifest.json` pins all files, and `--accept-new-version` re-pins them after an upstream update.
* **Vocabulary gap:** the demo ships only MIMIC *source* concepts (`2b_concept.csv`). The standard OMOP vocabularies are not redistributed, because of the Athena licence. 84% of `drug_exposure` rows identify the product only by NDC, so all **1,232 NDCs are resolved to RxNorm names with the public NLM RxNav API**. The cached lookup is SHA-256 pinned as well.
* **Lab values** are identified by the MIMIC-IV `labevents` item IDs carried in `measurement_source_value` (for example 50912 = creatinine, 51265 = platelets). **Vitals** are identified by their MIMIC source-concept names.
* **`person.birth_datetime` is empty** in this extract, so age uses `year/month/day_of_birth`, falling back to mid-year when month and day are missing.
* **Heparin 10 and 100 units/mL prefilled syringes are line flushes** (127 rows), not anticoagulation, and are excluded along with named flush/lock products and dialysis or dwell routes.

**Cohort flow** (`reports/cohort_summary.json`):

| Step | Patients |
|---|---:|
| First ICU stay in the demo | 100 |
| Age ≥ 18 | 100 |
| Alive and hospitalised at t0 (ICU admission + 24 h) | 98 |
| New users (no anticoagulant before ICU admission + 1 h) | **67** |
| → anticoagulation started in hours 1–24 | **36 (54%)**; 31 SC heparin 5,000 units, 5 IV heparin; median first dose at 3.6 h |
| → not started | **31 (46%)** |

Both arms make up 46–54% of the cohort, comfortably above the 20–30% needed for a stable propensity model. Across all first ICU stays, systemic anticoagulants were the 3rd most common drug class started in the first 24 h (55% of patients), after opioids (69%) and antibacterials (60%).

## 3. Results (real run; source: [`reports/causal_results.json`](reports/causal_results.json))

### Positivity and weights
* Propensity scores lie strictly within (0, 1): **0.002–0.994**. Treated patients range 0.25–0.99 (median 0.68) and controls 0.002–0.80 (median 0.33).
* The common support region is **0.25–0.80**, and **22 of 67 patients fall outside it**. This is a real **positivity problem**: controls with many prior admissions and low platelets have almost no treated counterparts, and vice versa.
* **Stabilised weights** have a mean of **0.90**, range 0.48–2.20 after truncation (untruncated maximum 2.37). Effective sample sizes are **30.7 treated and 24.8 control**.

![Propensity overlap](reports/propensity_overlap.png)

### Covariate balance

| Confounder | SMD unweighted | SMD sIPTW (primary) | SMD overlap weights |
|---|---:|---:|---:|
| Baseline vitals missing | −0.593 | −0.116 | −0.042 |
| Platelets | 0.533 | **0.283** | 0.050 |
| Prior comorbidity count | −0.477 | **−0.256** | −0.075 |
| Respiratory rate | 0.443 | 0.184 | 0.038 |
| Mean arterial pressure | 0.391 | 0.188 | 0.027 |
| Hemoglobin | 0.391 | 0.105 | 0.038 |
| Surgical / cardiac ICU | −0.257 | −0.028 | −0.015 |
| WBC | 0.245 | 0.116 | 0.015 |
| Male sex | −0.215 | −0.043 | −0.023 |
| Prior admissions | −0.210 | −0.082 | 0.019 |
| Creatinine | 0.195 | 0.149 | 0.038 |
| SpO₂ | −0.145 | −0.121 | 0.003 |
| Age | 0.091 | 0.014 | 0.021 |
| Heart rate | 0.085 | 0.020 | −0.008 |
| Lactate | −0.065 | −0.014 | −0.008 |
| Baseline labs missing | −0.054 | −0.083 | −0.024 |
| **Max \|SMD\|** | **0.593** | **0.283** (7/16 < 0.10) | **0.075** (16/16 < 0.10) |

The data show confounding by indication. Patients with **low platelets and many prior comorbidities were less often anticoagulated**, which is clinically sensible given bleeding risk. sIPTW removes most of the imbalance but **does not reach |SMD| < 0.10** for 9 confounders. Changing the propensity model's penalty didn't help (max |SMD| stayed at 0.28–0.30 for C = 0.3 to 1,000), which confirms limited overlap rather than model misspecification. **Overlap weights**, added as a secondary analysis after this diagnostic, balance all 16 confounders but change the estimand to the overlap population (ATO). They were chosen on balance alone, never on outcomes.

![Love plot](reports/love_plot_smd.png)

### Treatment effects
All CIs are 95% percentile intervals from 2,000 bootstrap resamples. Each resample refits the propensity model, the weights and the outcome model.

**Primary: 28-day mortality** (4/36 treated vs 4/31 control)

| Estimator | Risk treated | Risk control | Risk difference (95% CI) | Risk ratio (95% CI) |
|---|---:|---:|---:|---:|
| Crude | 0.111 | 0.129 | −0.018 (−0.176, 0.132) | |
| sIPTW (Hajek) | 0.101 | 0.081 | +0.020 (−0.108, 0.130) | 1.25 (0.16, 6.42) |
| **AIPW (doubly robust)** | **0.120** | **0.112** | **+0.008 (−0.079, 0.102)** | **1.07 (0.49, 2.76)** |
| Overlap weights (ATO) | | | +0.018 (−0.088, 0.142) | 1.30 (0.01, 19.4) |
| **Weighted Cox (sIPTW, robust SE)** | | | | **HR 1.26 (0.29, 5.49)**, p = 0.76 |

The weighted Kaplan–Meier 28-day survival is **0.899 for the treated arm and 0.919 for the control arm**. The Schoenfeld test shows no evidence against proportional hazards (p = 0.96), though it has almost no power with 8 events.

**Secondary: not discharged alive by day 7** (16/36 vs 14/31)

| Estimator | Risk difference (95% CI) | Risk ratio (95% CI) |
|---|---:|---:|
| Crude | −0.007 (−0.243, 0.235) | |
| sIPTW | −0.071 (−0.315, 0.203) | 0.85 (0.47, 1.67) |
| **AIPW** | **−0.104 (−0.380, 0.191)** | **0.80 (0.42, 1.58)** |
| Overlap weights (ATO) | −0.092 (−0.390, 0.204) | 0.80 (0.37, 1.75) |

![Weighted survival](reports/weighted_survival_curve.png)

### E-values (VanderWeele & Ding)

| Estimate | E-value (point) | E-value (CI limit nearest 1) |
|---|---:|---:|
| 28-day mortality, AIPW RR 1.07 | 1.34 | 1.00 |
| 28-day mortality, weighted Cox HR 1.26 | 1.82 | 1.00 |
| Not discharged alive by day 7, AIPW RR 0.80 | 1.83 | 1.00 |

An unmeasured confounder associated with both treatment and outcome by a risk ratio of only **1.3–1.8** could fully explain the point estimates. Every confidence interval already includes the null, so the E-value for the CI is 1.

### Interpretation
* **There's no detectable effect** of early anticoagulation on 28-day mortality or on early discharge. Every estimator agrees, but the intervals are compatible with anything from substantial benefit to substantial harm. With 8 deaths, the study is **severely underpowered**.
* **The design works as intended.** Immortal time is removed, confounders precede treatment, both arms are well populated, and the diagnostics expose the main threat honestly: **limited overlap**. In the full MIMIC-IV OMOP database, with tens of thousands of ICU stays, the same code would give informative estimates.
* **Effect-measure caveats:** the Cox HR applies an E-value formula meant for risk ratios, which is reasonable here because the outcome is rare (12%). Weighted KM curves are shown without pointwise bands, because naive variance under propensity weights is biased. That's why the Cox model uses robust sandwich SEs and the risk contrasts use the bootstrap.

## 4. Causal assumptions

| Assumption | How it is addressed | Residual concern |
|---|---|---|
| **Exchangeability** (no unmeasured confounding) | 16 pre-treatment confounders covering demographics, history, ICU type, vitals and labs | Bleeding risk, recent surgery, contraindications and clinician judgement are only partly captured. The E-values show results are fragile |
| **Positivity** | Overlap plot, common support, truncation, overlap weights | 22/67 patients are outside common support |
| **Consistency** | One clearly defined strategy: start any systemic anticoagulant in hours 1–24 | Prophylactic SC and therapeutic IV heparin are pooled. Dose and type vary |
| **No interference** | Each patient's outcome depends only on their own treatment | Plausible |
| **Correct model specification** | AIPW is consistent if either the propensity or the outcome model is correct | Both are penalised logistic models with linear terms, fitted on 67 patients |
| **Outcome ascertainment** | MIMIC-IV links state death records, so out-of-hospital deaths within 28 days are captured | Linkage completeness is assumed, with no censoring before day 28 |

## 5. Repository layout

```
.
├── Dockerfile                    # download → cohort → causal estimation → pytest (CPU only)
├── requirements.txt              # pinned versions
├── pytest.ini                    # filters two documented library warnings
├── README.md
├── src/
│   ├── download_data.py          # PhysioNet OMOP CSVs (SHA-256 vs published sums) + RxNav NDC lookup
│   ├── cohort_emulation.py       # eligibility, t0 alignment, new-user design, outcomes, confounders, audit
│   └── causal_estimation.py      # PS, overlap, sIPTW, SMD, AIPW + bootstrap, KM, Cox, E-values, plots
├── tests/
│   └── test_tte.py               # 15 tests: immortal time, weights, end-to-end estimates
├── reports/                      # tracked outputs of the real run
│   ├── causal_results.json
│   ├── cohort_summary.json
│   ├── data_manifest.json
│   ├── love_plot_smd.png
│   ├── propensity_overlap.png
│   └── weighted_survival_curve.png
└── data/                         # git-ignored; recreated by the scripts
    ├── raw/                      # 10 OMOP CSVs + ndc_rxnav.json
    └── processed/                # tte_cohort.parquet, baseline_audit.parquet
```

## 6. Running it

### Locally (Python 3.13, CPU)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python src/download_data.py
```

```bash
python src/cohort_emulation.py
```

```bash
python src/causal_estimation.py
```

```bash
python -m pytest -v
```

The causal step takes about 45 seconds, almost all of it the 2,000 bootstrap resamples; `--bootstrap 200` gives a faster run. If PhysioNet or RxNav data have changed since the manifest was pinned, `download_data.py` stops and names the changed files. To accept the new versions, run:

```bash
python src/download_data.py --accept-new-version
```

### Docker

```bash
docker build -t omop-target-trial-emulation .
```

```bash
docker run --rm -v "$PWD/reports:/app/reports" omop-target-trial-emulation
```

The container downloads and verifies the data, builds the cohort, runs the causal analysis, then runs the tests, and exits non-zero on any failure. If Docker Hub rate-limits the base image, add `--build-arg BASE_IMAGE=mirror.gcr.io/library/python:3.13-slim`.

## 7. Tests

`pytest` runs 15 tests. All of them pass, both locally and in Docker.

1. **No immortal-time bias:**
   * t0 = ICU admission + 24 h for every patient, and follow-up starts exactly at t0 in both arms;
   * nobody dies or is discharged before t0;
   * each death's follow-up time ends exactly at its death date;
   * first doses fall only within [hour 1, t0), and controls have none;
   * **every audited baseline measurement precedes the end of the baseline window, t0, and the patient's first dose**;
   * flushes and locks aren't counted as treatment;
   * birth dates are computed correctly.
2. **Propensity scores and weights:**
   * propensity scores lie strictly within (0, 1);
   * on simulated data, stabilised weights average 1 ± 0.05, truncation respects the 1st/99th percentiles, and weighting reduces SMD below 0.10;
   * overlap weights balance means;
   * real-cohort weights average 0.8–1.2;
   * the E-value formula matches its closed form, and the CI E-value is 1 when the interval crosses 1.
3. **End to end:**
   * the full analysis (200 bootstrap resamples) writes all outputs;
   * risks lie in [0, 1], and bootstrap CIs contain their point estimates;
   * E-values are ≥ 1, and SMDs are finite and improved by weighting;
   * overlap-weighted max |SMD| is below 0.10, and the Cox HR lies inside its CI.

## 8. Limitations

* **There are 67 patients and 8 deaths**, so the estimates are imprecise and sensitive to single patients. This is a methods demonstration.
* **Positivity is limited**, and sIPTW leaves residual imbalance. The overlap-weight analysis targets a different population.
* **Unmeasured confounding** (bleeding risk, procedures, contraindications) is likely. The E-values are small.
* **The treatment definition is heterogeneous**, pooling prophylactic and therapeutic dosing and different drug classes.
* **The drug vocabulary depends on RxNav**, because the demo doesn't include the standard OMOP vocabularies. With the full Athena vocabularies, the same logic would use RxNorm ingredient concept sets.
* The 1-hour baseline window keeps confounders strictly pre-treatment, but it means 22–39% of vitals and labs had to be imputed.

## 9. Data pitfalls caught during development

Two definitions were corrected during development, before any results were produced. Both are easy traps for anyone working with this dataset:

1. **Empty birth dates.** Age was first computed from `person.birth_datetime`, which is empty for every patient in this extract. Every age was therefore missing, and the age criterion excluded the whole cohort. Age is now computed from `year_of_birth` (with `month_of_birth` / `day_of_birth` where present).
2. **Heparin flushes counted as treatment.** The first anticoagulant definition excluded products named "flush" or "lock" but not **heparin 10 units/mL prefilled syringes** (127 records), which are line flushes, not anticoagulation. They are now excluded along with 100 units/mL syringes and dialysis or dwell routes, and a unit test covers the rule.

The overlap-weight analysis in section 3 is a separate case. It was added after the primary balance diagnostics, and the README says so there.

## Data, references & licences

* **MIMIC-IV demo data in the OMOP Common Data Model, v0.9** (PhysioNet, Open Database License): https://physionet.org/content/mimic-iv-demo-omop/0.9/
* **NLM RxNav** (RxNorm API), U.S. National Library of Medicine: https://lhncbc.nlm.nih.gov/RxNav/

> Hernán MA, Robins JM. Using big data to emulate a target trial when a randomized trial is not available. *Am J Epidemiol* 2016;183:758–764.
>
> Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score weighting. *J Am Stat Assoc* 2018;113:390–400.
>
> VanderWeele TJ, Ding P. Sensitivity analysis in observational research: introducing the E-value. *Ann Intern Med* 2017;167:268–274.

## License

The code in this repository is released under the [MIT License](LICENSE), Copyright (c) 2026 Nelly Eke Okoroafo. The MIT License covers the code only. The datasets and pretrained models it downloads remain under their own licences and terms of use, as listed above.
