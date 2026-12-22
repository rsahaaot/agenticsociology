"""
Empirical anchors: secondary analyses of published aggregate estimates.

Anchor 1  Population attributable fraction (PAF) of persistent sadness or
         hopelessness linked to frequent social media use (YRBS 2023,
         Young et al. 2024), with Monte Carlo uncertainty.
Anchor 2  Dose-response meta-regression of Riehm et al. (2019) adjusted
         relative risk ratios on daily hours of social media use.
Anchor 3  Calibration of published effect sizes (r, R^2, d, CLES, BESD).
Anchor 4  Descriptive trend check (YRBS 2015-2025).

All inputs are in ../data and come from the cited sources.
Run:  python3 analysis.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "data", "results_analysis.json")
rng = np.random.default_rng(20261204)
res = {}

# ------------------------------------------------------------------ Anchor 1
fu = pd.read_csv(os.path.join(DATA, "yrbs2023_frequent_use.csv"))


def levin(p, rr):
    return p * (rr - 1) / (1 + p * (rr - 1))


def se_from_ci(lo, hi):
    return (np.log(hi) - np.log(lo)) / (2 * 1.959964)


def beta_from_ci(m, lo, hi, n_draw):
    # beta distribution matched to mean and CI half width (approx. SE)
    m, se = m / 100, (hi - lo) / 100 / (2 * 1.959964)
    k = m * (1 - m) / se**2 - 1
    return rng.beta(m * k, (1 - m) * k, n_draw)


paf = {}
B = 100_000
for _, r in fu[fu.outcome == "persistent_sadness"].iterrows():
    p = r.exposure_pct / 100
    point_adj = levin(p, r.aPR)
    point_crude = levin(p, r.PR)
    # Miettinen formula with crude prevalence among cases
    pf, pl = r.prev_frequent / 100, r.prev_less / 100
    pc = p * pf / (p * pf + (1 - p) * pl)
    mietti = pc * (r.PR - 1) / r.PR
    # Monte Carlo on aPR (log-normal) and exposure (beta)
    lrr = rng.normal(np.log(r.aPR), se_from_ci(r.aPR_lo, r.aPR_hi), B)
    pe = beta_from_ci(r.exposure_pct, r.exposure_lo, r.exposure_hi, B)
    draws = levin(pe, np.exp(lrr))
    # overall prevalence implied by the two strata
    prev_all = p * pf + (1 - p) * pl
    rd = (pf - pl) * 100
    pf_d = beta_from_ci(r.prev_frequent, r.prev_frequent_lo, r.prev_frequent_hi, B)
    pl_d = beta_from_ci(r.prev_less, r.prev_less_lo, r.prev_less_hi, B)
    pc_d = pe * pf_d / (pe * pf_d + (1 - pe) * pl_d)
    rr_d = np.exp(lrr)
    mi_d = pc_d * (rr_d - 1) / rr_d
    mi_point = pc * (r.aPR - 1) / r.aPR
    paf[r.group] = dict(
        PAF_miettinen_adj=round(100 * mi_point, 1),
        PAF_miettinen_adj_lo=round(100 * np.percentile(mi_d, 2.5), 1),
        PAF_miettinen_adj_hi=round(100 * np.percentile(mi_d, 97.5), 1),
        excess_miettinen_pts=round(100 * prev_all * mi_point, 1),
        pc_exposed_among_cases=round(100 * pc, 1),
        exposure=r.exposure_pct,
        aPR=r.aPR,
        PAF_adj=round(100 * point_adj, 1),
        PAF_adj_lo=round(100 * np.percentile(draws, 2.5), 1),
        PAF_adj_hi=round(100 * np.percentile(draws, 97.5), 1),
        PAF_crude_levin=round(100 * point_crude, 1),
        PAF_crude_miettinen=round(100 * mietti, 1),
        risk_difference_pts=round(rd, 1),
        implied_prevalence=round(100 * prev_all, 1),
        excess_cases_pts=round(100 * prev_all * point_adj, 1),
    )
res["studyA_paf"] = paf

# Counterfactual reading against the 2023->2025 change
res["studyA_context"] = dict(
    sadness_2023=40, sadness_2025=33, change_pts=-7,
    rel_change_pct=round(100 * (33 - 40) / 40, 1),
    hourly_use_2023=37, hourly_use_2025=36,
    max_attributable_pts_2023=round(40 * paf["overall"]["PAF_adj"] / 100, 1),
)

# ------------------------------------------------------------------ Anchor 2
dr = pd.read_csv(os.path.join(DATA, "riehm2019_dose_response.csv"))


def midpoint(row, top):
    if row.hours_high != row.hours_high:  # NaN -> open top category
        return top
    return (row.hours_low + row.hours_high) / 2


dose = {}
for outcome in ["internalizing_only", "comorbid"]:
    d = dr[(dr.outcome == outcome) & (dr.category != "none")].copy()
    out_o = {}
    for top in [7.5, 9.0]:
        x = np.array([midpoint(r, top) for _, r in d.iterrows()])
        y = np.log(d.aRRR.values)
        se = se_from_ci(d.lo.values, d.hi.values)
        w = 1 / se**2
        # weighted regression through the origin (reference = no use, log RR = 0)
        b = np.sum(w * x * y) / np.sum(w * x * x)
        se_b = np.sqrt(1 / np.sum(w * x * x))
        # model 2: log(1+hours)
        xl = np.log1p(x)
        b2 = np.sum(w * xl * y) / np.sum(w * xl * xl)
        se_b2 = np.sqrt(1 / np.sum(w * xl * xl))
        q1 = np.sum(w * (y - b * x) ** 2)
        q2 = np.sum(w * (y - b2 * xl) ** 2)
        out_o[str(top)] = dict(
            slope_per_hour=round(float(b), 4),
            RR_per_hour=round(float(np.exp(b)), 3),
            RR_per_hour_lo=round(float(np.exp(b - 1.959964 * se_b)), 3),
            RR_per_hour_hi=round(float(np.exp(b + 1.959964 * se_b)), 3),
            Q_linear=round(float(q1), 3),
            log_slope=round(float(b2), 4),
            RR_per_unit_log1p=round(float(np.exp(b2)), 3),
            Q_log=round(float(q2), 3),
            p_Q_linear=round(float(1 - stats.chi2.cdf(q1, len(x) - 1)), 3),
            p_Q_log=round(float(1 - stats.chi2.cdf(q2, len(x) - 1)), 3),
            RR_at_3h_linear=round(float(np.exp(3 * b)), 2),
            RR_at_3h_log=round(float(np.exp(b2 * np.log1p(3))), 2),
        )
    dose[outcome] = out_o
res["studyB_dose_response"] = dose

# GLS sensitivity: category log-RRs share the reference group, so their errors
# are positively correlated. Compound-symmetric correlation rho in {0, .3, .6}.
gls = {}
for outcome in ["internalizing_only", "comorbid"]:
    d = dr[(dr.outcome == outcome) & (dr.category != "none")]
    x1 = np.array([midpoint(r, 7.5) for _, r in d.iterrows()])
    y = np.log(d.aRRR.values)
    se = se_from_ci(d.lo.values, d.hi.values)
    out_o = {}
    for rho in [0.0, 0.3, 0.6]:
        R = np.full((4, 4), rho); np.fill_diagonal(R, 1.0)
        V = np.outer(se, se) * R
        Vi = np.linalg.inv(V)
        row = {}
        for name, x in [("M1", x1), ("M2", np.log1p(x1))]:
            info = x @ Vi @ x
            b = (x @ Vi @ y) / info
            seb = np.sqrt(1 / info)
            e = y - b * x
            q = float(e @ Vi @ e)
            row[name] = dict(beta=round(float(b), 4), se=round(float(seb), 4), Q=round(q, 2),
                             p=round(float(1 - stats.chi2.cdf(q, 3)), 3))
        row["M1"]["RR_per_hour"] = round(float(np.exp(row["M1"]["beta"])), 3)
        row["M1"]["RR_lo"] = round(float(np.exp(row["M1"]["beta"] - 1.959964 * row["M1"]["se"])), 3)
        row["M1"]["RR_hi"] = round(float(np.exp(row["M1"]["beta"] + 1.959964 * row["M1"]["se"])), 3)
        row["M2"]["RR_3h"] = round(float(np.exp(row["M2"]["beta"] * np.log1p(3))), 2)
        out_o[str(rho)] = row
    gls[outcome] = out_o
res["studyB_gls_sensitivity"] = gls

# ------------------------------------------------------------------ Anchor 3


def conv(r):
    d = 2 * r / np.sqrt(1 - r**2)
    return dict(r=round(r, 3), R2_pct=round(100 * r * r, 2), d=round(d, 2),
                CLES_pct=round(100 * stats.norm.cdf(d / np.sqrt(2)), 1),
                BESD_low=round(100 * (0.5 - r / 2), 1),
                BESD_high=round(100 * (0.5 + r / 2), 1))


g_burnell = 0.17
effects = {
    "Orben2019_upper": conv(float(np.sqrt(0.004))),
    "Fassi2024_time_clinical": conv(0.08),
    "Teague2026_low": conv(0.09),
    "Typical_r_0.11": conv(0.11),
    "Fassi2024_engagement_clinical": conv(0.12),
    "Teague2026_high": conv(0.21),
    "Burnell2025_RCT_g_as_r": conv(float(g_burnell / np.sqrt(g_burnell**2 + 4))),
}
res["studyC_effects"] = effects

# ------------------------------------------------------------------ Anchor 4
tr = pd.read_csv(os.path.join(DATA, "yrbs_trends.csv"))
s = tr[tr.indicator == "persistent_sadness_or_hopelessness"]
# simple descriptive: change 2015->2021 and 2021->2025
res["studyD_trend"] = dict(
    rise_2015_2021=int(s[s.year == 2021].percent.iloc[0] - s[s.year == 2015].percent.iloc[0]),
    fall_2021_2025=int(s[s.year == 2025].percent.iloc[0] - s[s.year == 2021].percent.iloc[0]),
)

with open(OUT, "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
