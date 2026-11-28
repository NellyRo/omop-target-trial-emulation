"""Tests for the emulated target trial: time-zero alignment, weights and end-to-end estimates.

Unit tests use synthetic data. Integration tests use the processed MIMIC-IV OMOP cohort and
are skipped only if ``src/cohort_emulation.py`` has not been run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_estimation import (e_value_ci, e_value_rr, overlap_weights, propensity_scores, run, smd,  # noqa: E402
                               stabilized_weights)
from cohort_emulation import (BASELINE_END_HOURS, CONFOUNDERS, GRACE_HOURS, birth_dates,  # noqa: E402
                              systemic_anticoagulants)

PROCESSED = ROOT / "data" / "processed"
COHORT = PROCESSED / "tte_cohort.parquet"
AUDIT = PROCESSED / "baseline_audit.parquet"
needs_data = pytest.mark.skipif(not COHORT.exists(), reason="run src/cohort_emulation.py first")


@pytest.fixture(scope="module")
def cohort() -> pd.DataFrame:
    return pd.read_parquet(COHORT)


def synthetic(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    logit = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2]
    A = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return X, A


# --------------------------------------------------------------------------- #
# 1. No immortal time: t0 alignment and pre-t0 confounders
# --------------------------------------------------------------------------- #
@needs_data
def test_time_zero_aligned_for_both_arms(cohort):
    expected_t0 = cohort["icu_admit"] + pd.Timedelta(hours=GRACE_HOURS)
    assert (cohort["t0"] == expected_t0).all()
    assert (cohort["followup_start"] == cohort["t0"]).all(), "follow-up must start at t0 in both arms"
    assert set(cohort["treated"]) == {0, 1}


@needs_data
def test_eligibility_confirmed_at_t0(cohort):
    alive = cohort["death_datetime"].isna() | (cohort["death_datetime"] > cohort["t0"])
    assert alive.all(), "no patient may die before t0 (no immortal time in either arm)"
    assert (cohort["visit_end_datetime"] > cohort["t0"]).all()
    assert (cohort["time_days"] > 0).all() and (cohort["time_days"] <= 28 + 1e-9).all()
    died = cohort["death_28d"] == 1
    end = cohort.loc[died, "t0"] + pd.to_timedelta(cohort.loc[died, "time_days"], unit="D")
    assert ((end - cohort.loc[died, "death_datetime"]).abs() < pd.Timedelta(seconds=1)).all()


@needs_data
def test_treatment_assigned_inside_grace_window_only(cohort):
    tr = cohort[cohort["treated"] == 1]
    assert (tr["treatment_start"] >= tr["baseline_end"]).all()
    assert (tr["treatment_start"] < tr["t0"]).all()
    assert cohort.loc[cohort["treated"] == 0, "treatment_start"].isna().all()
    assert (cohort["baseline_end"] == cohort["icu_admit"] + pd.Timedelta(hours=BASELINE_END_HOURS)).all()


@needs_data
def test_baseline_confounders_measured_strictly_before_t0_and_treatment(cohort):
    audit = pd.read_parquet(AUDIT)
    assert len(audit) > 0
    assert (audit["measurement_datetime"] < audit["baseline_end"]).all()
    assert (audit["measurement_datetime"] < audit["t0"]).all()
    starts = cohort.set_index("person_id")["treatment_start"]
    a = audit.assign(treatment_start=audit["person_id"].map(starts)).dropna(subset=["treatment_start"])
    assert (a["measurement_datetime"] < a["treatment_start"]).all(), "confounder measured after treatment started"
    assert cohort[CONFOUNDERS].notna().all().all()


def test_flushes_and_locks_are_not_systemic_anticoagulation():
    drugs = pd.DataFrame({
        "drug_name": ["heparin sodium, porcine 5000 unt/ml injectable solution",
                      "5 ml heparin sodium, porcine 10 unt/ml prefilled syringe",
                      "heparin flush 100 unit/ml", "enoxaparin sodium 40 mg/0.4 ml",
                      "heparin sodium, porcine 5000 unt/ml injectable solution", "acetaminophen"],
        "route_source_value": ["SC", "IV", "IV", "SC", "DWELL", "PO"]})
    kept = systemic_anticoagulants(drugs)["drug_name"].tolist()
    assert kept == ["heparin sodium, porcine 5000 unt/ml injectable solution", "enoxaparin sodium 40 mg/0.4 ml"]


def test_birth_dates_from_year_month_day():
    person = pd.DataFrame({"birth_datetime": [pd.NaT, pd.NaT], "year_of_birth": [1950, 1980],
                           "month_of_birth": [3, np.nan], "day_of_birth": [15, np.nan]})
    assert birth_dates(person).tolist() == [pd.Timestamp("1950-03-15"), pd.Timestamp("1980-07-01")]


# --------------------------------------------------------------------------- #
# 2. Propensity scores in (0, 1); stabilised weights average ~1
# --------------------------------------------------------------------------- #
def test_stabilized_weights_average_one_when_model_is_correct():
    X, A = synthetic()
    ps = propensity_scores(X, A)
    assert np.all((ps > 0) & (ps < 1))
    w = stabilized_weights(A, ps, trim=None)
    assert abs(w.mean() - 1) < 0.05
    wt = stabilized_weights(A, ps)
    assert wt.max() <= np.percentile(w, 99) + 1e-9 and wt.min() >= np.percentile(w, 1) - 1e-9
    assert abs(smd(X[:, 0], A, wt)) < abs(smd(X[:, 0], A)) and abs(smd(X[:, 0], A, wt)) < 0.10


def test_overlap_weights_balance_means():
    X, A = synthetic(seed=1)
    ps = propensity_scores(X, A)
    w = overlap_weights(A, ps)
    assert all(abs(smd(X[:, j], A, w)) < 0.05 for j in range(X.shape[1]))


@needs_data
def test_real_propensity_and_weights(cohort):
    X, A = cohort[CONFOUNDERS].to_numpy(float), cohort["treated"].to_numpy(int)
    ps = propensity_scores(X, A)
    assert np.all((ps > 0) & (ps < 1)), "propensity scores must lie strictly inside (0, 1)"
    w = stabilized_weights(A, ps)
    assert 0.8 < w.mean() < 1.2, w.mean()
    assert np.all(w > 0)


@pytest.mark.parametrize("rr,expected", [(2.0, 2 + np.sqrt(2)), (0.5, 2 + np.sqrt(2)), (1.0, 1.0), (3.9, 3.9 + np.sqrt(3.9 * 2.9))])
def test_e_value_formula(rr, expected):
    assert e_value_rr(rr) == pytest.approx(expected)


def test_e_value_ci_is_one_when_interval_crosses_null():
    assert e_value_ci(1.5, 0.8, 2.6) == 1.0
    assert e_value_ci(2.0, 1.3, 3.0) == pytest.approx(e_value_rr(1.3))
    assert e_value_ci(0.5, 0.3, 0.8) == pytest.approx(e_value_rr(0.8))


# --------------------------------------------------------------------------- #
# 3. End-to-end on the real emulated cohort
# --------------------------------------------------------------------------- #
@needs_data
def test_end_to_end_pipeline(tmp_path):
    r = run(PROCESSED, tmp_path, n_boot=200)
    for name in ("causal_results.json", "love_plot_smd.png", "propensity_overlap.png", "weighted_survival_curve.png"):
        assert (tmp_path / name).stat().st_size > 1000
    saved = json.loads((tmp_path / "causal_results.json").read_text())
    assert saved["cohort"]["n"] == r["cohort"]["n"] > 0
    for y, e in saved["effects"].items():
        est, ci = e["estimates"], e["bootstrap_ci95"]
        for k in ("aipw_r1", "aipw_r0", "iptw_r1", "iptw_r0"):
            assert 0 <= est[k] <= 1
        assert ci["aipw_rd"][0] <= est["aipw_rd"] <= ci["aipw_rd"][1], y
        assert ci["aipw_rr"][0] > 0 and ci["aipw_rr"][0] <= ci["aipw_rr"][1]
        assert e["e_value"]["aipw_rr_point"] >= 1 and e["e_value"]["aipw_rr_ci_limit"] >= 1
    b = saved["balance"]
    assert set(b["smd_unweighted"]) == set(b["smd_weighted"]) == set(CONFOUNDERS)
    assert all(np.isfinite(v) for v in b["smd_weighted"].values())
    assert b["max_abs_smd_weighted"] < b["max_abs_smd_unweighted"]
    assert b["max_abs_smd_overlap_weighted"] < 0.10
    cox = saved["survival"]["cox"]
    assert cox["hr"] > 0 and cox["ci95"][0] < cox["hr"] < cox["ci95"][1]
    assert cox["e_value_point"] >= 1
