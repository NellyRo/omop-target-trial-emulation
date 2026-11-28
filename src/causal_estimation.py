"""Causal estimation for the emulated target trial: sIPTW, AIPW, weighted survival, E-values.

Pipeline
--------
1. **Propensity score** P(A=1 | L) from an L2-penalised ``LogisticRegression`` (C = 1) on the
   standardised baseline confounders. With 67 patients and 16 confounders, penalisation
   stabilises the fit; scores lie strictly in (0, 1).
2. **Positivity / overlap:** PS distributions by arm, region of common support, and the number
   of patients outside it.
3. **Stabilised IPTW:** w = P(A=a) / P(A=a | L), truncated symmetrically at the 1st and 99th
   percentiles. Mean weight, range and Kish effective sample size per arm are reported.
4. **Balance:** standardised mean differences (pooled unweighted SD) before and after
   weighting, against the conventional |SMD| < 0.10 target.
5. **Effects** for the primary outcome (28-day death) and the secondary outcome (not
   discharged alive by day 7):
   * crude and sIPTW (Hajek) risk differences / risk ratios;
   * **AIPW** (doubly robust) risks under treatment and no treatment, ATE (risk
     difference) and risk ratio, with a penalised logistic outcome model;
   * **95% CIs from 2,000 nonparametric bootstrap resamples**, refitting the propensity
     model, weights and outcome model in every resample (percentile intervals).
6. **Survival:** sIPTW-weighted Kaplan-Meier curves to day 28 and a weighted Cox
   proportional-hazards model (treatment only; marginal structural model) with robust
   sandwich SEs (``lifelines``), plus a Schoenfeld-residual PH test.
   Secondary (added after the primary sIPTW diagnostics showed residual imbalance from limited
   overlap): **overlap weights** (ATO estimand), which give exact mean balance for a
   logistic propensity model; bootstrapped the same way.
7. **E-values** (VanderWeele & Ding 2017) for the AIPW risk ratio and the Cox hazard ratio
   (point estimate and the confidence limit closest to the null).

Outputs: reports/causal_results.json, reports/love_plot_smd.png,
reports/propensity_overlap.png, reports/weighted_survival_curve.png
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lifelines import CoxPHFitter, KaplanMeierFitter  # noqa: E402
from lifelines.statistics import proportional_hazard_test  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cohort_emulation import CONFOUNDERS, FOLLOW_UP_DAYS, PROCESSED_DIR, REPO_ROOT  # noqa: E402

REPORTS_DIR = REPO_ROOT / "reports"
SEED = 42
N_BOOT = 2000
TRIM = (1, 99)
SMD_TARGET = 0.10
OUTCOMES = {"death_28d": "28-day all-cause mortality (primary)",
            "not_discharged_alive_7d": "Not discharged alive by day 7 (secondary)"}
LABELS = {"age": "Age (years)", "male": "Male sex", "prior_comorbidity_count": "Prior comorbidity count",
          "prior_admissions": "Prior hospital admissions", "surgical_icu": "Surgical / cardiac ICU",
          "heart_rate": "Heart rate", "map": "Mean arterial pressure", "resp_rate": "Respiratory rate",
          "spo2": "SpO2", "creatinine": "Creatinine", "platelets": "Platelets", "hemoglobin": "Hemoglobin",
          "wbc": "White blood cells", "lactate": "Lactate", "vitals_missing": "Baseline vitals missing",
          "labs_missing": "Baseline labs missing"}
COLORS = {"treated": "#257de0", "control": "#f47230", "raw": "#f47230", "weighted": "#257de0"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

warnings.filterwarnings("ignore")
log = logging.getLogger("causal_estimation")


# --------------------------------------------------------------------------- #
# Core estimators
# --------------------------------------------------------------------------- #
def _logit() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=5000))])


def propensity_scores(X: np.ndarray, A: np.ndarray) -> np.ndarray:
    return _logit().fit(X, A).predict_proba(X)[:, 1]


def stabilized_weights(A: np.ndarray, ps: np.ndarray, trim: tuple[float, float] | None = TRIM) -> np.ndarray:
    p = A.mean()
    w = np.where(A == 1, p / ps, (1 - p) / (1 - ps))
    if trim is not None:
        lo, hi = np.percentile(w, trim)
        w = np.clip(w, lo, hi)
    return w


def smd(x: np.ndarray, A: np.ndarray, w: np.ndarray | None = None) -> float:
    """Standardised mean difference; denominator = pooled *unweighted* SD (Austin 2009)."""
    w = np.ones_like(x, dtype=float) if w is None else w
    m1 = np.average(x[A == 1], weights=w[A == 1])
    m0 = np.average(x[A == 0], weights=w[A == 0])
    sd = np.sqrt((x[A == 1].var(ddof=1) + x[A == 0].var(ddof=1)) / 2)
    return float((m1 - m0) / sd) if sd > 0 else 0.0


def overlap_weights(A: np.ndarray, ps: np.ndarray) -> np.ndarray:
    """Overlap (ATO) weights: 1 - e(L) for treated, e(L) for controls (Li, Morgan & Zaslavsky 2018)."""
    return np.where(A == 1, 1 - ps, ps)


def ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum())


def iptw_risks(Y, A, w) -> tuple[float, float]:
    return float(np.average(Y[A == 1], weights=w[A == 1])), float(np.average(Y[A == 0], weights=w[A == 0]))


def aipw_risks(X, A, Y, ps) -> tuple[float, float]:
    """Doubly robust potential-outcome risks with a penalised logistic outcome model Q(A, L)."""
    XA = np.column_stack([A, X])
    if Y.min() == Y.max():
        q1 = q0 = np.full(len(Y), float(Y[0]))
    else:
        q = _logit().fit(XA, Y)
        q1 = q.predict_proba(np.column_stack([np.ones_like(A), X]))[:, 1]
        q0 = q.predict_proba(np.column_stack([np.zeros_like(A), X]))[:, 1]
    mu1 = np.mean(q1 + A * (Y - q1) / ps)
    mu0 = np.mean(q0 + (1 - A) * (Y - q0) / (1 - ps))
    return float(np.clip(mu1, 1e-6, 1)), float(np.clip(mu0, 1e-6, 1))


def estimate(X, A, Y) -> dict:
    ps = propensity_scores(X, A)
    w = stabilized_weights(A, ps)
    r1_ip, r0_ip = iptw_risks(Y, A, w)
    r1_dr, r0_dr = aipw_risks(X, A, Y, ps)
    r1_ow, r0_ow = iptw_risks(Y, A, overlap_weights(A, ps))
    return {"crude_rd": float(Y[A == 1].mean() - Y[A == 0].mean()),
            "overlap_r1": r1_ow, "overlap_r0": r0_ow, "overlap_rd": r1_ow - r0_ow, "overlap_rr": r1_ow / max(r0_ow, 1e-6),
            "iptw_r1": r1_ip, "iptw_r0": r0_ip, "iptw_rd": r1_ip - r0_ip, "iptw_rr": r1_ip / max(r0_ip, 1e-6),
            "aipw_r1": r1_dr, "aipw_r0": r0_dr, "aipw_rd": r1_dr - r0_dr, "aipw_rr": r1_dr / r0_dr}


def bootstrap(X, A, Y, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    keys = ["crude_rd", "iptw_rd", "iptw_rr", "aipw_rd", "aipw_rr", "aipw_r1", "aipw_r0", "overlap_rd", "overlap_rr"]
    draws = {k: [] for k in keys}
    n = len(Y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if A[idx].min() == A[idx].max():
            continue
        est = estimate(X[idx], A[idx], Y[idx])
        for k in keys:
            draws[k].append(est[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()} | \
        {"successful_resamples": len(draws["aipw_rd"])}


# --------------------------------------------------------------------------- #
# E-values (VanderWeele & Ding 2017)
# --------------------------------------------------------------------------- #
def e_value_rr(rr: float) -> float:
    rr = 1 / rr if rr < 1 else rr
    return float(rr + np.sqrt(rr * (rr - 1)))


def e_value_ci(rr: float, lo: float, hi: float) -> float:
    """E-value for the confidence limit closest to the null (1 if the CI crosses 1)."""
    if lo <= 1 <= hi:
        return 1.0
    return e_value_rr(lo if rr > 1 else hi)


# --------------------------------------------------------------------------- #
# Survival
# --------------------------------------------------------------------------- #
def survival_analysis(df: pd.DataFrame, w: np.ndarray) -> tuple[dict, dict]:
    d = df[["time_days", "death_28d", "treated"]].copy()
    d["w"] = w
    km = {}
    for arm in (1, 0):
        sub = d[d.treated == arm]
        for kind, weights in (("weighted", sub["w"]), ("unweighted", None)):
            f = KaplanMeierFitter().fit(sub["time_days"], sub["death_28d"], weights=weights,
                                        label=f"{'treated' if arm else 'control'}_{kind}")
            km[(arm, kind)] = f
    cph = CoxPHFitter().fit(d, duration_col="time_days", event_col="death_28d", weights_col="w", robust=True)
    s = cph.summary.loc["treated"]
    try:
        ph_p = float(proportional_hazard_test(cph, d, time_transform="rank").p_value[0])
    except Exception:  # noqa: BLE001
        ph_p = None
    cox = {"hr": float(s["exp(coef)"]), "ci95": [float(s["exp(coef) lower 95%"]), float(s["exp(coef) upper 95%"])],
           "p_value": float(s["p"]), "robust_se": True, "schoenfeld_ph_test_p": ph_p,
           "events": int(d.death_28d.sum())}
    surv28 = {("treated" if a else "control") + "_" + k: float(f.survival_function_at_times(FOLLOW_UP_DAYS).iloc[0])
              for (a, k), f in km.items()}
    return {"cox": cox, "survival_at_28d": surv28}, km


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_love(smd_raw: dict, smd_w: dict, smd_ow: dict, path: Path) -> None:
    order = sorted(smd_raw, key=lambda k: abs(smd_raw[k]))
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 7), dpi=200)
    for i, k in enumerate(order):
        ax.plot([abs(smd_raw[k]), abs(smd_w[k])], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter([abs(smd_raw[k]) for k in order], y, s=60, color=COLORS["raw"], edgecolor="white", lw=1.5,
               zorder=3, label="Unweighted")
    ax.scatter([abs(smd_w[k]) for k in order], y, s=60, color=COLORS["weighted"], edgecolor="white", lw=1.5,
               zorder=3, label="Stabilised IPTW (truncated 1-99%) - primary")
    ax.scatter([abs(smd_ow[k]) for k in order], y, s=46, marker="D", color="#00b894", edgecolor="white", lw=1.2,
               zorder=4, label="Overlap weights (ATO) - secondary")
    ax.axvline(SMD_TARGET, color=INK, ls="--", lw=1)
    ax.text(SMD_TARGET, -0.9, "  |SMD| = 0.10 target", color=INK_2, fontsize=8.5)
    ax.set_ylim(-1.2, len(order) - 0.4)
    ax.set_yticks(y, [LABELS[k] for k in order])
    ax.set_xlabel("Absolute standardised mean difference")
    ax.set_title("Covariate balance before and after weighting (Love plot)", loc="left", color=INK, fontsize=11)
    _style(ax, "x")
    ax.tick_params(axis="y", colors=INK)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_overlap(ps: np.ndarray, A: np.ndarray, support: tuple[float, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    bins = np.linspace(0, 1, 21)
    h1, _ = np.histogram(ps[A == 1], bins=bins)
    h0, _ = np.histogram(ps[A == 0], bins=bins)
    centers = (bins[:-1] + bins[1:]) / 2
    wbar = (bins[1] - bins[0]) * 0.9
    ax.bar(centers, h1, width=wbar, color=COLORS["treated"], label=f"Anticoagulation started (n={int((A == 1).sum())})")
    ax.bar(centers, -h0, width=wbar, color=COLORS["control"], label=f"Not started (n={int((A == 0).sum())})")
    ax.axhline(0, color=INK_2, lw=1)
    ax.axvspan(*support, color="#eeeeee", zorder=0, label="Common support")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Propensity score  P(anticoagulation | baseline confounders)")
    ax.set_ylabel("Patients (treated up / control down)")
    yt = ax.get_yticks()
    ax.set_yticks(yt, [str(int(abs(v))) for v in yt])
    ax.set_title("Propensity score overlap (positivity check)", loc="left", color=INK, fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_survival(km: dict, cox: dict, n: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=200)
    for arm, key, name in ((1, "treated", "Anticoagulation started"), (0, "control", "Not started")):
        f = km[(arm, "weighted")]
        sf = f.survival_function_
        ax.step(sf.index, sf.iloc[:, 0], where="post", color=COLORS[key], lw=2.2, label=f"{name} (sIPTW, n={n[key]})")
        fu = km[(arm, "unweighted")].survival_function_
        ax.step(fu.index, fu.iloc[:, 0], where="post", color=COLORS[key], lw=1, ls=":", alpha=0.9,
                label=f"{name} (unweighted)")
    ax.set_xlim(0, FOLLOW_UP_DAYS)
    ax.set_ylim(0.6, 1.01)
    ax.set_xlabel("Days since time zero (ICU admission + 24 h)")
    ax.set_ylabel("Survival probability")
    ax.set_title(f"Weighted Kaplan-Meier survival to day {FOLLOW_UP_DAYS}  |  weighted Cox HR {cox['hr']:.2f} "
                 f"(95% CI {cox['ci95'][0]:.2f}-{cox['ci95'][1]:.2f}), {cox['events']} deaths",
                 loc="left", color=INK, fontsize=10.5)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _round(o, nd=4):
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, nd) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run(processed: Path = PROCESSED_DIR, reports: Path = REPORTS_DIR, n_boot: int = N_BOOT) -> dict:
    df = pd.read_parquet(processed / "tte_cohort.parquet")
    X = df[CONFOUNDERS].to_numpy(float)
    A = df["treated"].to_numpy(int)

    ps = propensity_scores(X, A)
    w_untrimmed = stabilized_weights(A, ps, trim=None)
    w = stabilized_weights(A, ps)
    support = (float(max(ps[A == 1].min(), ps[A == 0].min())), float(min(ps[A == 1].max(), ps[A == 0].max())))
    outside = int(((ps < support[0]) | (ps > support[1])).sum())
    smd_raw = {c: smd(df[c].to_numpy(float), A) for c in CONFOUNDERS}
    smd_w = {c: smd(df[c].to_numpy(float), A, w) for c in CONFOUNDERS}
    w_ow = overlap_weights(A, ps)
    smd_ow = {c: smd(df[c].to_numpy(float), A, w_ow) for c in CONFOUNDERS}

    effects = {}
    for y, label in OUTCOMES.items():
        Y = df[y].to_numpy(int)
        est = estimate(X, A, Y)
        ci = bootstrap(X, A, Y, n_boot)
        rr, (lo, hi) = est["aipw_rr"], ci["aipw_rr"]
        effects[y] = {"label": label, "events_treated": int(Y[A == 1].sum()), "events_control": int(Y[A == 0].sum()),
                      "n_treated": int((A == 1).sum()), "n_control": int((A == 0).sum()),
                      "estimates": est, "bootstrap_ci95": ci,
                      "e_value": {"aipw_rr_point": e_value_rr(rr), "aipw_rr_ci_limit": e_value_ci(rr, lo, hi)}}
        log.info("%-25s AIPW RD %+.3f (95%% CI %+.3f, %+.3f)  RR %.2f (%.2f-%.2f)  E-value %.2f",
                 y, est["aipw_rd"], *ci["aipw_rd"], rr, lo, hi, effects[y]["e_value"]["aipw_rr_point"])

    surv, km = survival_analysis(df, w)
    cox = surv["cox"]
    cox["e_value_point"] = e_value_rr(cox["hr"])
    cox["e_value_ci_limit"] = e_value_ci(cox["hr"], *cox["ci95"])
    log.info("Weighted Cox HR %.2f (95%% CI %.2f-%.2f), %d events", cox["hr"], *cox["ci95"], cox["events"])

    reports.mkdir(parents=True, exist_ok=True)
    plot_love(smd_raw, smd_w, smd_ow, reports / "love_plot_smd.png")
    plot_overlap(ps, A, support, reports / "propensity_overlap.png")
    plot_survival(km, cox, {"treated": int((A == 1).sum()), "control": int((A == 0).sum())},
                  reports / "weighted_survival_curve.png")

    results = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cohort": {"n": int(len(df)), "treated": int(A.sum()), "control": int((1 - A).sum())},
        "propensity": {"model": "L2-penalised logistic regression (C=1) on standardised confounders",
                       "confounders": CONFOUNDERS,
                       "ps_min": float(ps.min()), "ps_max": float(ps.max()),
                       "ps_by_arm": {"treated": [float(ps[A == 1].min()), float(np.median(ps[A == 1])), float(ps[A == 1].max())],
                                     "control": [float(ps[A == 0].min()), float(np.median(ps[A == 0])), float(ps[A == 0].max())]},
                       "common_support": list(support), "patients_outside_common_support": outside},
        "weights": {"type": "stabilised IPTW, truncated at 1st/99th percentiles",
                    "mean": float(w.mean()), "min": float(w.min()), "max": float(w.max()),
                    "mean_untruncated": float(w_untrimmed.mean()), "max_untruncated": float(w_untrimmed.max()),
                    "ess_treated": ess(w[A == 1]), "ess_control": ess(w[A == 0])},
        "balance": {"smd_unweighted": smd_raw, "smd_weighted": smd_w,
                    "max_abs_smd_unweighted": max(abs(v) for v in smd_raw.values()),
                    "max_abs_smd_weighted": max(abs(v) for v in smd_w.values()),
                    "n_confounders_abs_smd_below_0.10_weighted": sum(abs(v) < SMD_TARGET for v in smd_w.values()),
                    "smd_overlap_weighted": smd_ow,
                    "max_abs_smd_overlap_weighted": max(abs(v) for v in smd_ow.values()),
                    "n_confounders": len(CONFOUNDERS)},
        "effects": effects,
        "survival": surv,
        "settings": {"bootstrap_resamples": n_boot, "seed": SEED, "trim_percentiles": list(TRIM),
                     "follow_up_days": FOLLOW_UP_DAYS},
    }
    (reports / "causal_results.json").write_text(json.dumps(_round(results), indent=2))
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="sIPTW / AIPW / weighted survival for the emulated trial")
    p.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    p.add_argument("--reports", type=Path, default=REPORTS_DIR)
    p.add_argument("--bootstrap", type=int, default=N_BOOT)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    r = run(args.processed, args.reports, args.bootstrap)
    b = r["balance"]
    log.info("PS range %.3f-%.3f; mean sIPTW %.3f; max |SMD| %.3f -> %.3f (%d/%d below 0.10)",
             r["propensity"]["ps_min"], r["propensity"]["ps_max"], r["weights"]["mean"],
             b["max_abs_smd_unweighted"], b["max_abs_smd_weighted"],
             b["n_confounders_abs_smd_below_0.10_weighted"], b["n_confounders"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
