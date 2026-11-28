"""Emulate a target trial of early anticoagulation in the ICU on MIMIC-IV Demo (OMOP CDM).

Target trial (see README for the full protocol table)
-----------------------------------------------------
* **Eligibility** (assessed at time zero): adult (>= 18 y) at the first ICU admission in the
  database; alive and still hospitalised 24 h after ICU admission; **new user**, i.e. no
  systemic anticoagulant during the index hospitalisation before ICU admission + 1 h.
* **Treatment strategies:** (1) initiate a systemic anticoagulant (heparin SC/IV,
  enoxaparin, other LMWH, fondaparinux, DOAC, warfarin, direct thrombin inhibitor) between
  1 h and 24 h after ICU admission; (0) do not initiate one in that window. Heparin flushes,
  catheter locks and dialysis-circuit heparin are not systemic anticoagulation and are ignored.
* **Assignment:** emulated randomisation conditional on baseline confounders.
* **Time zero (t0):** ICU admission + 24 h, the end of the treatment-assignment (grace) window.
  Eligibility is confirmed, treatment status is fully determined, and follow-up starts at the
  same instant for both arms, so no arm accrues immortal time.
* **Baseline confounders** are measured in [ICU admission - 24 h, ICU admission + 1 h), i.e.
  strictly *before* any treatment can start (and therefore strictly before t0): age, sex,
  comorbidity count and number of hospitalisations from *prior* admissions only, surgical vs
  medical ICU, last heart rate / mean arterial pressure / respiratory rate / SpO2, and last
  creatinine / platelets / hemoglobin / WBC / lactate. Diagnoses of the index admission are not
  used: they are coded at discharge and would leak post-baseline information.
* **Outcomes:** primary - all-cause death within 28 days of t0 (time-to-event; MIMIC-IV links
  out-of-hospital deaths from state records, so no censoring before day 28); secondary -
  not discharged alive by day 7 after t0 (death or still hospitalised).

The script also tabulates the most frequent drug classes started in the first 24 ICU hours
and the measurement concepts available at baseline, to document that the chosen exposure is
common enough in both arms for stable propensity estimation.

Outputs:
    data/processed/tte_cohort.parquet        one row per eligible patient
    data/processed/baseline_audit.parquet    every measurement used as a baseline confounder
    reports/cohort_summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"

ICU_PATTERN = r"ICU|Intensive Care|Coronary Care Unit|\bCCU\b"
SURGICAL_ICU_PATTERN = r"Surgical|SICU|Cardiac Vascular|CVICU|Trauma|Neuro"
GRACE_HOURS = 24          # treatment-assignment window ends here = t0
BASELINE_START_HOURS = -24
BASELINE_END_HOURS = 1    # confounders measured before this; treatment window starts here
FOLLOW_UP_DAYS = 28
SECONDARY_DAYS = 7
MIN_AGE = 18

ANTICOAGULANT = re.compile(r"heparin|enoxaparin|dalteparin|tinzaparin|fondaparinux|apixaban|rivaroxaban|"
                           r"dabigatran|edoxaban|warfarin|argatroban|bivalirudin", re.I)
# Line flushes / catheter locks: named flush products and heparin 10 or 100 units/mL prefilled syringes.
NOT_SYSTEMIC = re.compile(r"flush|lock|\b(?:10|100) unt/ml prefilled syringe", re.I)
SYSTEMIC_ROUTES = {"SC", "IV", "IV DRIP", "IV BOLUS", "PO", "PO/NG", "NG", "IM"}

VITALS = {  # source concept name in 2b_concept.csv -> feature
    "Heart Rate": "heart_rate",
    "Arterial Blood Pressure mean": "map_arterial",
    "Non Invasive Blood Pressure mean": "map_noninvasive",
    "Respiratory Rate": "resp_rate",
    "O2 saturation pulseoxymetry": "spo2",
}
LAB_ITEMIDS = {  # MIMIC-IV labevents itemid carried in measurement_source_value
    "50912": "creatinine", "51265": "platelets", "51222": "hemoglobin", "51301": "wbc", "50813": "lactate",
}
CONFOUNDERS = ["age", "male", "prior_comorbidity_count", "prior_admissions", "surgical_icu",
               "heart_rate", "map", "resp_rate", "spo2",
               "creatinine", "platelets", "hemoglobin", "wbc", "lactate",
               "vitals_missing", "labs_missing"]
DRUG_CLASSES = {  # for the exposure-frequency table only
    "anticoagulant (systemic)": ANTICOAGULANT.pattern,
    "antibacterial": r"vancomycin|cefepime|piperacillin|meropenem|ceftriaxone|cefazolin|ampicillin|ceftazidime|"
                     r"metronidazole|levofloxacin|ciprofloxacin|azithromycin|sulfamethoxazole|clindamycin",
    "vasopressor": r"norepinephrine|phenylephrine|vasopressin|epinephrine|dopamine",
    "insulin": r"insulin",
    "opioid": r"fentanyl|hydromorphone|morphine|oxycodone",
    "loop diuretic": r"furosemide|bumetanide|torsemide",
    "beta blocker": r"metoprolol|carvedilol|labetalol|esmolol",
    "statin": r"atorvastatin|simvastatin|rosuvastatin|pravastatin",
    "proton pump inhibitor": r"pantoprazole|omeprazole|esomeprazole",
}

log = logging.getLogger("cohort_emulation")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_tables(raw: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    def rd(name, **kw):
        return pd.read_csv(raw / f"{name}.csv", low_memory=False, **kw)

    concept = rd("2b_concept", usecols=["concept_id", "concept_name"]).set_index("concept_id")["concept_name"]
    ndc = json.loads((raw / "ndc_rxnav.json").read_text())
    drugs = rd("drug_exposure", parse_dates=["drug_exposure_start_datetime"], dtype={"drug_source_value": str})
    drugs["drug_name"] = (drugs["drug_source_value"].map(lambda s: (ndc.get(s) or {}).get("name"))
                          .fillna(drugs["drug_source_concept_id"].map(concept))
                          .fillna(drugs["drug_source_value"]).astype(str).str.lower())
    meas = rd("measurement", usecols=["person_id", "measurement_datetime", "measurement_source_concept_id",
                                      "measurement_source_value", "value_as_number"],
              parse_dates=["measurement_datetime"], dtype={"measurement_source_value": str})
    meas["name"] = meas["measurement_source_concept_id"].map(concept)
    return {
        "person": rd("person", parse_dates=["birth_datetime"]),
        "visit": rd("visit_occurrence", parse_dates=["visit_start_datetime", "visit_end_datetime"]),
        "detail": rd("visit_detail", parse_dates=["visit_detail_start_datetime", "visit_detail_end_datetime"]),
        "care_site": rd("care_site").set_index("care_site_id")["care_site_name"],
        "condition": rd("condition_occurrence", usecols=["person_id", "condition_concept_id",
                                                         "condition_source_value", "visit_occurrence_id"]),
        "death": rd("death", parse_dates=["death_datetime"]),
        "drugs": drugs, "meas": meas,
    }


# --------------------------------------------------------------------------- #
# Cohort
# --------------------------------------------------------------------------- #
def systemic_anticoagulants(drugs: pd.DataFrame) -> pd.DataFrame:
    d = drugs[drugs["drug_name"].str.contains(ANTICOAGULANT, na=False)]
    d = d[~d["drug_name"].str.contains(NOT_SYSTEMIC, na=False)]
    return d[d["route_source_value"].isin(SYSTEMIC_ROUTES)]


def birth_dates(person: pd.DataFrame) -> pd.Series:
    """birth_datetime is empty in this extract: use year/month/day of birth (mid-year if unknown)."""
    if person["birth_datetime"].notna().all():
        return person["birth_datetime"]
    month = person["month_of_birth"].fillna(7).astype(int)
    day = person["day_of_birth"].fillna(1).astype(int)
    return pd.to_datetime(dict(year=person["year_of_birth"].astype(int), month=month, day=day))


def first_icu_stays(t: dict) -> pd.DataFrame:
    det = t["detail"].copy()
    det["unit"] = det["care_site_id"].map(t["care_site"])
    icu = det[det["unit"].str.contains(ICU_PATTERN, na=False, regex=True)]
    icu = icu.sort_values(["person_id", "visit_detail_start_datetime"]).groupby("person_id").head(1)
    icu = icu.rename(columns={"visit_detail_start_datetime": "icu_admit"})
    vis = t["visit"].set_index("visit_occurrence_id")[["visit_start_datetime", "visit_end_datetime"]]
    icu = icu.join(vis, on="visit_occurrence_id")
    return icu[["person_id", "visit_occurrence_id", "unit", "icu_admit", "visit_start_datetime", "visit_end_datetime"]]


def build_cohort(t: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], dict]:
    flow = []

    def step(name, df):
        flow.append({"step": name, "patients": int(df["person_id"].nunique())})
        log.info("%-75s %3d", name, df["person_id"].nunique())

    icu = first_icu_stays(t)
    step("Patients with an ICU stay (first stay per patient)", icu)

    p = t["person"].set_index("person_id")
    icu["age"] = (icu["icu_admit"] - icu["person_id"].map(birth_dates(p))).dt.days / 365.25
    icu["male"] = (icu["person_id"].map(p["gender_source_value"]) == "M").astype(int)
    icu = icu[icu["age"] >= MIN_AGE]
    step(f"Age >= {MIN_AGE} at ICU admission", icu)

    icu["t0"] = icu["icu_admit"] + pd.Timedelta(hours=GRACE_HOURS)
    icu["baseline_end"] = icu["icu_admit"] + pd.Timedelta(hours=BASELINE_END_HOURS)
    death = t["death"].sort_values("death_datetime").drop_duplicates("person_id").set_index("person_id")["death_datetime"]
    icu["death_datetime"] = icu["person_id"].map(death)
    alive = icu["death_datetime"].isna() | (icu["death_datetime"] > icu["t0"])
    icu = icu[alive & (icu["visit_end_datetime"] > icu["t0"])]
    step(f"Alive and still hospitalised at t0 (ICU admission + {GRACE_HOURS} h)", icu)

    ac = systemic_anticoagulants(t["drugs"]).merge(
        icu[["person_id", "visit_start_datetime", "icu_admit", "baseline_end", "t0"]], on="person_id")
    prevalent = set(ac.loc[(ac["drug_exposure_start_datetime"] >= ac["visit_start_datetime"])
                           & (ac["drug_exposure_start_datetime"] < ac["baseline_end"]), "person_id"])
    icu = icu[~icu["person_id"].isin(prevalent)].copy()
    step(f"New users: no systemic anticoagulant in the hospitalisation before ICU admission + {BASELINE_END_HOURS} h", icu)

    window = ac[(ac["drug_exposure_start_datetime"] >= ac["baseline_end"]) & (ac["drug_exposure_start_datetime"] < ac["t0"])]
    first_dose = window.sort_values("drug_exposure_start_datetime").groupby("person_id").head(1).set_index("person_id")
    icu["treated"] = icu["person_id"].isin(first_dose.index).astype(int)
    icu["treatment_start"] = icu["person_id"].map(first_dose["drug_exposure_start_datetime"])
    icu["treatment_drug"] = icu["person_id"].map(first_dose["drug_name"])
    icu["treatment_route"] = icu["person_id"].map(first_dose["route_source_value"])

    # ---------------- outcomes (from t0) ----------------
    horizon = icu["t0"] + pd.Timedelta(days=FOLLOW_UP_DAYS)
    icu["death_28d"] = (icu["death_datetime"].notna() & (icu["death_datetime"] <= horizon)).astype(int)
    end = icu["death_datetime"].where(icu["death_28d"] == 1, horizon)
    icu["followup_start"] = icu["t0"]
    icu["time_days"] = (end - icu["t0"]).dt.total_seconds() / 86400
    d7 = icu["t0"] + pd.Timedelta(days=SECONDARY_DAYS)
    icu["not_discharged_alive_7d"] = ((icu["death_datetime"].notna() & (icu["death_datetime"] <= d7))
                                      | (icu["visit_end_datetime"] > d7)).astype(int)

    # ---------------- confounders (strictly before baseline_end <= t0) ----------------
    icu["surgical_icu"] = icu["unit"].str.contains(SURGICAL_ICU_PATTERN, na=False, regex=True).astype(int)
    vis = t["visit"]
    prior = vis.merge(icu[["person_id", "visit_start_datetime"]].rename(columns={"visit_start_datetime": "index_start"}),
                      on="person_id")
    prior = prior[prior["visit_end_datetime"] < prior["index_start"]]
    icu["prior_admissions"] = icu["person_id"].map(prior.groupby("person_id").size()).fillna(0).astype(int)
    cond = t["condition"][t["condition"]["visit_occurrence_id"].isin(prior["visit_occurrence_id"])]
    cond_key = cond["condition_source_value"].fillna(cond["condition_concept_id"].astype(str))
    icu["prior_comorbidity_count"] = icu["person_id"].map(
        cond.assign(k=cond_key).groupby("person_id")["k"].nunique()).fillna(0).astype(int)

    meas = t["meas"].merge(icu[["person_id", "icu_admit", "baseline_end", "t0"]], on="person_id")
    meas["hours_from_icu_admit"] = (meas["measurement_datetime"] - meas["icu_admit"]).dt.total_seconds() / 3600
    in_window = (meas["hours_from_icu_admit"] >= BASELINE_START_HOURS) & (meas["measurement_datetime"] < meas["baseline_end"])
    meas = meas[in_window & meas["value_as_number"].notna()].copy()
    meas["feature"] = meas["name"].map(VITALS).fillna(meas["measurement_source_value"].map(LAB_ITEMIDS))
    meas = meas[meas["feature"].notna()]
    plausible = {"heart_rate": (20, 250), "map_arterial": (20, 200), "map_noninvasive": (20, 200),
                 "resp_rate": (2, 70), "spo2": (40, 100), "creatinine": (0.1, 20), "platelets": (1, 2000),
                 "hemoglobin": (2, 25), "wbc": (0.1, 200), "lactate": (0.1, 30)}
    lo = meas["feature"].map(lambda f: plausible[f][0])
    hi = meas["feature"].map(lambda f: plausible[f][1])
    meas = meas[(meas["value_as_number"] >= lo) & (meas["value_as_number"] <= hi)]
    last = meas.sort_values("measurement_datetime").groupby(["person_id", "feature"]).tail(1)
    wide = last.pivot(index="person_id", columns="feature", values="value_as_number")
    for f in list(VITALS.values()) + list(LAB_ITEMIDS.values()):
        icu[f] = icu["person_id"].map(wide[f]) if f in wide.columns else np.nan
    icu["map"] = icu["map_arterial"].fillna(icu["map_noninvasive"])
    vit, labs = ["heart_rate", "map", "resp_rate", "spo2"], list(LAB_ITEMIDS.values())
    icu["vitals_missing"] = icu[vit].isna().all(axis=1).astype(int)
    icu["labs_missing"] = icu[labs].isna().all(axis=1).astype(int)
    missing_share = {f: round(float(icu[f].isna().mean()), 3) for f in vit + labs}
    for f in vit + labs:  # median imputation; missingness itself captured by the two indicators
        icu[f] = icu[f].fillna(icu[f].median())

    audit = last[["person_id", "feature", "measurement_datetime", "hours_from_icu_admit", "value_as_number",
                  "baseline_end", "t0"]].reset_index(drop=True)
    keep = (["person_id", "unit", "icu_admit", "baseline_end", "t0", "followup_start", "visit_end_datetime",
             "death_datetime", "treated", "treatment_start", "treatment_drug", "treatment_route",
             "death_28d", "time_days", "not_discharged_alive_7d"] + CONFOUNDERS)
    return icu[keep].reset_index(drop=True), audit, flow, missing_share


def exposure_frequencies(t: dict, cohort_base: pd.DataFrame) -> list[dict]:
    """Share of ICU patients (alive at t0) starting each drug class in the first 24 ICU hours."""
    d = t["drugs"].merge(cohort_base[["person_id", "icu_admit"]], on="person_id")
    h = (d["drug_exposure_start_datetime"] - d["icu_admit"]).dt.total_seconds() / 3600
    d = d[(h >= 0) & (h < GRACE_HOURS)]
    n = cohort_base["person_id"].nunique()
    rows = []
    for cls, pat in DRUG_CLASSES.items():
        k = d.loc[d["drug_name"].str.contains(pat, na=False, regex=True), "person_id"].nunique()
        rows.append({"drug_class": cls, "patients": int(k), "share": round(k / n, 3)})
    return sorted(rows, key=lambda r: -r["share"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build the emulated target-trial cohort")
    p.add_argument("--raw", type=Path, default=RAW_DIR)
    p.add_argument("--out", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    warnings.filterwarnings("ignore", category=DeprecationWarning)  # numpy timedelta notice raised inside pandas

    t = load_tables(args.raw)
    cohort, audit, flow, missing = build_cohort(t)
    freqs = exposure_frequencies(t, first_icu_stays(t))
    meas_top = t["meas"]["name"].fillna(t["meas"]["measurement_source_value"].map(
        lambda s: f"lab itemid {s}")).value_counts().head(20)

    args.out.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(args.out / "tte_cohort.parquet", index=False)
    audit.to_parquet(args.out / "baseline_audit.parquet", index=False)
    arm_share = float(cohort["treated"].mean())
    summary = {
        "flow": flow,
        "n_eligible": int(len(cohort)),
        "treated": int(cohort["treated"].sum()), "untreated": int((1 - cohort["treated"]).sum()),
        "treated_share": round(arm_share, 3),
        "both_arms_at_least_25pct": bool(0.25 <= arm_share <= 0.75),
        "first_drug_in_treated_arm": cohort.loc[cohort.treated == 1, "treatment_drug"].value_counts().head(8).to_dict(),
        "first_dose_route": cohort.loc[cohort.treated == 1, "treatment_route"].value_counts().to_dict(),
        "hours_to_first_dose_median": round(float(((cohort["treatment_start"] - cohort["icu_admit"])
                                                   .dt.total_seconds() / 3600).median()), 2),
        "outcomes": {
            "death_28d": {"events": int(cohort["death_28d"].sum()),
                          "treated": int(cohort.loc[cohort.treated == 1, "death_28d"].sum()),
                          "untreated": int(cohort.loc[cohort.treated == 0, "death_28d"].sum())},
            "not_discharged_alive_7d": {"events": int(cohort["not_discharged_alive_7d"].sum()),
                                        "treated": int(cohort.loc[cohort.treated == 1, "not_discharged_alive_7d"].sum()),
                                        "untreated": int(cohort.loc[cohort.treated == 0, "not_discharged_alive_7d"].sum())},
        },
        "baseline_missing_share_before_imputation": missing,
        "exposure_candidates_first_24h_first_icu_stays": freqs,
        "top_measurement_concepts": {str(k): int(v) for k, v in meas_top.items()},
        "design": {"t0": f"ICU admission + {GRACE_HOURS} h", "treatment_window_hours": [BASELINE_END_HOURS, GRACE_HOURS],
                   "baseline_window_hours": [BASELINE_START_HOURS, BASELINE_END_HOURS],
                   "follow_up_days": FOLLOW_UP_DAYS, "confounders": CONFOUNDERS},
    }
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "cohort_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info("Cohort: %d eligible, %d treated (%.0f%%); 28-day deaths %d; not discharged alive by day 7: %d",
             len(cohort), cohort.treated.sum(), 100 * arm_share, cohort.death_28d.sum(), cohort.not_discharged_alive_7d.sum())
    return 0


if __name__ == "__main__":
    sys.exit(main())
