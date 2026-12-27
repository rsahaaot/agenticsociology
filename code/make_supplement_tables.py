"""Writes ../supplementary_tables_*.tex from the result files in ../data.
Every number in the supplementary tables is generated here, so the
document always matches the data. Run after all experiment scripts."""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..")
J = lambda f: json.load(open(os.path.join(D, f)))
ra, rs, fd, fe = J("results_analysis.json"), J("results_simulation.json"), J("results_factorial_d.json"), J("results_factorial_e.json")
sd, rc, rb = J("results_sensitivity_d.json"), J("results_companion.json"), J("results_companion_boundary.json")
L = []
w = L.append


def ci(v, nd=3):
    return f"{v[0]:.{nd}f} ({v[1]:.{nd}f}, {v[2]:.{nd}f})".replace("-", "$-$")


def num(x, nd=3):
    return f"{x:.{nd}f}".replace("-", "$-$")


def table(label, caption, colspec, header, rows, note=None, size=r"\footnotesize"):
    w(r"\begin{table}[!ht]")
    w(r"\caption{" + caption + "}")
    w(r"\label{" + label + "}")
    w(r"\centering" + size)
    w(r"\begin{adjustbox}{max width=\textwidth}")
    w(r"\begin{tabular}{" + colspec + "}")
    w(r"\toprule")
    w(header + r" \\")
    w(r"\midrule")
    for r in rows:
        w(r if r.startswith("\\") else r + r" \\")
    w(r"\bottomrule")
    w(r"\end{tabular}")
    w(r"\end{adjustbox}")
    if note:
        w(r"\par\smallskip\parbox{0.92\linewidth}{\scriptsize " + note + "}")
    w(r"\end{table}")
    w("")


# ---------------- S1 inputs
w("%%SPLIT:inputs")
fu = pd.read_csv(os.path.join(D, "yrbs2023_frequent_use.csv"))
rows = []
for _, r in fu.iterrows():
    rows.append(f"{r.group} & {r.outcome.replace('_', ' ')} & {r.exposure_pct:.1f} & {r.prev_frequent:.1f} & {r.prev_less:.1f} & "
                f"{r.PR:.2f} ({r.PR_lo:.2f}--{r.PR_hi:.2f}) & {r.aPR:.2f} ({r.aPR_lo:.2f}--{r.aPR_hi:.2f})")
table("tab:s_yrbs23", "YRBS 2023 Inputs: Frequent Social Media Use and Outcomes \\citep{young2024frequent}", "@{}llrrrll@{}",
      "Group & Outcome & Exposed \\% & Prev.\\ frequent & Prev.\\ less & PR (95\\% CI) & aPR (95\\% CI)", rows,
      "Frequent use: several times a day or more. Prevalence in percent. aPR adjusted for sex, grade, race and ethnicity, and sexual identity in the source.")
tr = pd.read_csv(os.path.join(D, "yrbs_trends.csv"))
rows = [f"{r.indicator.replace('_', ' ')} & {r.year} & {r.percent} & {r.ci_low}--{r.ci_high}" for _, r in tr.iterrows()]
table("tab:s_trend", "YRBS Trend Inputs, 2015--2025 \\citep{cdc2026yhif}", "@{}lrrr@{}", "Indicator & Year & \\% & 95\\% CI", rows)
dr = pd.read_csv(os.path.join(D, "riehm2019_dose_response.csv"))
rows = [f"{r.outcome.replace('_', ' ')} & {r.category.replace('_', ' ')} & {int(r.n)} & " +
        (f"{r.aRRR:.2f} ({r.lo:.2f}--{r.hi:.2f})" if r.lo == r.lo else "1.00 (reference)") for _, r in dr.iterrows()]
table("tab:s_path", "PATH Cohort Inputs: Adjusted Relative Risk Ratios by Daily Use \\citep{riehm2019associations}", "@{}llrl@{}",
      "Outcome & Daily use & $n$ & aRRR (95\\% CI)", rows)

# ---------------- S2 anchors
w("%%SPLIT:anchors")
p = ra["studyA_paf"]
rows = [f"{g.capitalize()} & {p[g]['pc_exposed_among_cases']:.1f} & {p[g]['PAF_miettinen_adj']:.1f} ({p[g]['PAF_miettinen_adj_lo']:.1f}--{p[g]['PAF_miettinen_adj_hi']:.1f}) & "
        f"{p[g]['PAF_adj']:.1f} ({p[g]['PAF_adj_lo']:.1f}--{p[g]['PAF_adj_hi']:.1f}) & {p[g]['PAF_crude_miettinen']:.1f} & {p[g]['excess_miettinen_pts']:.1f}"
        for g in ["overall", "female", "male"]]
table("tab:s_paf", "Attributable Fraction Under Alternative Formulas", "@{}lrlllr@{}",
      "Group & $p_c$ \\% & Miettinen, aPR & Levin, aPR & Crude PR & Excess (pts)", rows,
      "Intervals: 2.5th and 97.5th percentiles of 100{,}000 Monte Carlo draws. Miettinen's form is used in the main text because it remains valid for adjusted ratios.")
g = ra["studyB_gls_sensitivity"]; dz = ra["studyB_dose_response"]
rows = []
for o, on in [("internalizing_only", "Internalizing"), ("comorbid", "Comorbid")]:
    for rho in ["0.0", "0.3", "0.6"]:
        m1, m2 = g[o][rho]["M1"], g[o][rho]["M2"]
        rows.append(f"{on} & 7.5 & {rho} & {m1['RR_per_hour']:.3f} ({m1['RR_lo']:.3f}--{m1['RR_hi']:.3f}) & {m1['Q']:.2f} ({m1['p']:.3f}) & {m2['Q']:.2f} ({m2['p']:.3f}) & {m2['RR_3h']:.2f}")
    d9 = dz[o]["9.0"]
    rows.append(f"{on} & 9.0 & 0.0 & {d9['RR_per_hour']:.3f} ({d9['RR_per_hour_lo']:.3f}--{d9['RR_per_hour_hi']:.3f}) & {d9['Q_linear']:.2f} ({d9['p_Q_linear']:.3f}) & {d9['Q_log']:.2f} ({d9['p_Q_log']:.3f}) & {d9['RR_at_3h_log']:.2f}")
table("tab:s_gls", "Dose--Response Fits by Specification (Generalized Least Squares)", "@{}lcclccc@{}",
      "Outcome & Top (h) & $\\rho$ & RR/h, M1 (95\\% CI) & $Q_{\\mathrm{M1}}$ ($P$) & $Q_{\\mathrm{M2}}$ ($P$) & RR$_{3h}$, M2", rows,
      "$\\rho$: compound-symmetric correlation among category estimates. $Q$ on 3 df.")
lab = {"Orben2019_upper": "Orben and Przybylski, upper bound \\citep{orben2019association}", "Fassi2024_time_clinical": "Fassi et al., time, clinical \\citep{fassi2024social}",
       "Burnell2025_RCT_g_as_r": "Burnell et al., RCTs, $g=0.17$ \\citep{burnell2025restriction}", "Teague2026_low": "Teague et al., lowest \\citep{teague2026digital}",
       "Typical_r_0.11": "Typical value", "Fassi2024_engagement_clinical": "Fassi et al., engagement, clinical \\citep{fassi2024social}", "Teague2026_high": "Teague et al., highest \\citep{teague2026digital}"}
ef = ra["studyC_effects"]
rows = [f"{lab[k]} & {v['r']:.3f} & {v['R2_pct']:.2f} & {v['d']:.2f} & {v['CLES_pct']:.1f} & {v['BESD_low']:.1f}/{v['BESD_high']:.1f}"
        for k, v in sorted(ef.items(), key=lambda kv: kv[1]["r"])]
table("tab:s_eff", "Published Effect Sizes in Common Metrics", "@{}lccccc@{}", "Source & $r$ & $R^2$ \\% & $d$ & CLES \\% & BESD \\%", rows)

# ---------------- S3 model 1 parameters
w("%%SPLIT:model1")
import importlib.util
spec = importlib.util.spec_from_file_location("simulate", os.path.join(HERE, "simulate.py")); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
rows = []
for k, t in enumerate(S.TYPES):
    rows.append(f"{t} & {S.PREVAL[k]:.2f} & {num(S.BASE_LOGIT[k],2)} & {S.LOWW_PULL[k]:.2f} & {S.STATED[k]:.1f} & "
                f"{num(S.EFFECT[0,k],4)} & {num(S.EFFECT[1,k],4)} & {num(S.EFFECT[2,k],4)}")
table("tab:s_types", "Model 1 Content-Type Parameters", "@{}lccccccc@{}",
      "Type & Supply & $b_k$ & $\\lambda_k$ & $v_k$ & $e_{\\mathrm{benefit},k}$ & $e_{\\mathrm{neutral},k}$ & $e_{\\mathrm{harmed},k}$", rows,
      "Per-item effects $e_{g,k}$ are multiplied by the calibrated scale $s=0.20$. Friend posts also carry $\\psi\\,\\overline W_{\\mathcal N(i)}$ with $\\psi=0.0015$.")

# ---------------- S4 model 1 factorial
rows = []
for c in fd:
    sess = c["session"] if c["session"] != "hard" else f"hard {c['limit']}"
    rows.append(f"{'WAR' if c['rank']=='war' else 'Engagement'} & {'on' if c['guard'] else 'off'} & {sess} & {ci(c['mean_dW'])} & "
                f"{c['decline'][0]:.1f} ({c['decline'][1]:.1f}, {c['decline'][2]:.1f}) & {c['items'][0]:.1f} & {ci(c['harmed'])} & {num(c['benefit'][0])}")
table("tab:s_fact", "Model 1 Factorial Design: All 16 Cells (Mean and 95\\% CI Over 30 Runs)", "@{}lllllrlr@{}",
      "Objective & Guard & Session & $\\Delta W$ (SD) & Decline \\% & Items/day & Harmed $\\Delta W$ & Benefit $\\Delta W$", rows, size=r"\scriptsize")
rows = []
for r in sd["rows"]:
    x = r["res"]
    rows.append(f"{r['scale']:.1f} & {int(100*r['harmed'])} & {r['pull']:.1f} & " + " & ".join(num(x[k]["dW"]) for k in ["ENGAGE", "CUE", "HARD24", "WAR_OBJ", "WAR_FULL"]))
table("tab:s_sens", "Model 1 Sensitivity Grid: Mean 90-Day Change in Well-Being (SD, 4 Runs per Cell)", "@{}cccccccc@{}",
      "$s$ & Harmed \\% & $\\lambda_k$ & Engagement & + cue & + hard 24 & WAR objective & WAR + guard + cue", rows,
      "WAR objective alone exceeds engagement with the 24-item limit in all 27 settings on mean change, decline and harmed-group change.", size=r"\scriptsize")

# ---------------- S5 model 2
w("%%SPLIT:model2")
names = [("NONE", "No access"), ("ENGAGE", "Engagement-optimized"), ("REMIND180", "Reminder 180 min"), ("REMIND60", "Reminder 60 min"),
         ("REMIND30", "Reminder 30 min"), ("HARDCAP60", "Hard cap 60 min"), ("LOW_PULL", "Lower engagement pull"),
         ("LOW_SYC", "Lower sycophancy"), ("BRIDGE", "Bridge-to-people"), ("BOUNDED", "Bounded (all four)")]
rows = []
for k, n in names:
    v = fe[k]
    rows.append(f"{n} & {ci(v['dL_adopt'])} & {num(v['dL_top'][0])} & {ci(v['dL_nonadopt'])} & {num(v['offline_change_pct'][0],1)} & "
                f"{v['minutes'][0]:.1f} & {v['high_dep_pct'][0]:.1f} & {v['over180_pct'][0]:.1f} & {v['over60_pct'][0]:.1f} & {v['over30_pct'][0]:.1f}")
table("tab:s_comp", "Model 2 Designs: Full Results (Mean and 95\\% CI Over 30 Runs)", "@{}llrlrrrrrr@{}",
      "Design & $\\Delta L$ users & $\\Delta L$ top 25\\% & $\\Delta L$ non-users & Offline \\% & Min/day & Dep.\\ \\% & $>$180 & $>$60 & $>$30", rows,
      "Last three columns: percentage of user-days on which daily demand exceeds 180, 60 and 30 minutes, measured before any cap or reminder.", size=r"\scriptsize")
sg = rc["sensitivity"]
rows = []
for i, dsp in enumerate(sg["displace"]):
    rows.append(f"{dsp:.2f} & " + " & ".join(num(x) for x in sg["grid"]["ENGAGE"][i]) + " & " + " & ".join(num(x) for x in sg["grid"]["BOUNDED"][i]))
hdr = "$\\delta$ & " + " & ".join(f"{r:.3f}" for r in sg["relief"]) + " & " + " & ".join(f"{r:.3f}" for r in sg["relief"])
w(r"\begin{table}[!ht]")
w(r"\caption{Model 2 Sensitivity Grid: Net Change in Loneliness Among Users Relative to No Access (SD, 6 Runs per Cell)}")
w(r"\label{tab:s_compgrid}\centering\scriptsize")
w(r"\begin{adjustbox}{max width=\textwidth}")
w(r"\begin{tabular}{@{}c" + "c" * 10 + "@{}}")
w(r"\toprule")
w(r" & \multicolumn{5}{c}{Engagement-optimized, lasting relief $\rho$} & \multicolumn{5}{c}{Bounded, lasting relief $\rho$} \\")
w(hdr + r" \\")
w(r"\midrule")
for r in rows:
    w(r + r" \\")
w(r"\bottomrule\end{tabular}")
w(r"\end{adjustbox}")
w(r"\par\smallskip\parbox{0.92\linewidth}{\scriptsize Positive values: lonelier than with no access. Bounded outperforms engagement-optimized in " +
  f"{rb['bounded_better_cells']} of {rb['cells']} cells.}}")
w(r"\end{table}")
parts, cur = {}, None
for line in L:
    if line.startswith("%%SPLIT:"):
        cur = line.split(":", 1)[1]; parts[cur] = []
    else:
        parts[cur].append(line)
for name, lines in parts.items():
    open(os.path.join(OUT, f"supplementary_tables_{name}.tex"), "w").write("\n".join(lines) + "\n")
print("written", list(parts))

# ---------------------------------------------------------------- robustness (Model 1)
RB = J("results_robustness_d.json")
S = RB["summary"]
NAMES = [("true", "True estimate"), ("noise_0.5", "Noise, SD 50\\%"), ("noise_1.0", "Noise, SD 100\\%"),
         ("shrink_0.5", "Shrunk by half"), ("pooled", "Population average"),
         ("flip_0.2", "Sign flipped, 20\\% of users"), ("flip_0.4", "Sign flipped, 40\\% of users"),
         ("random", "Random"), ("values_only", "Values only (no mood term)")]
R = []
w = R.append
w(r"\begin{table}[h]")
w(r"\caption{Model 1: WAR Under Wrong Beliefs About Mood Effects (30 Paired Runs, 95\% CI)}")
w(r"\label{tab:s_belief}")
w(r"\centering\footnotesize")
w(r"\begin{adjustbox}{max width=\textwidth}")
w(r"\begin{tabular}{@{}lcccccc@{}}")
w(r"\toprule")
w(r"Condition & $\Delta W$ (SD) & Harmed group (SD) & Decline (\%) & Items/day & Gain over Eng.+Hard 24 & Wins \\")
w(r"\midrule")
def row(lbl, k):
    v = S[k]
    return (f"{lbl} & {ci(v['mean_dW'])} & {ci(v['harmed_dW'])} & {num(v['decline_pct'][0],1)} & "
            f"{num(v['items_per_day'][0],1)} & {ci(v['gain_vs_engage_hard24'])} & {v['wins_vs_engage_hard24']} \\\\")
w(row("Engagement", "ENGAGE")); w(row("Engagement + Hard 24", "ENGAGE+HARD24"))
w(r"\midrule\multicolumn{7}{@{}l}{\textit{WAR objective, no session control}}\\")
for k, lbl in NAMES:
    w(row(lbl, f"WAR[{k}]"))
w(r"\midrule\multicolumn{7}{@{}l}{\textit{WAR objective with hard 24-item limit}}\\")
for k, lbl in NAMES:
    w(row(lbl, f"WAR[{k}]+HARD24"))
w(r"\bottomrule\end{tabular}")
w(r"\end{adjustbox}")
w(r"\par\smallskip\parbox{0.92\linewidth}{\scriptsize Gain: paired difference in $\Delta W$ from engagement ranking with a hard 24-item limit. Wins: runs (of 30) in which the condition beats that reference. Decline: share of agents falling by more than 0.25 SD.}")
w(r"\end{table}")
P_ = RB["pattern"]; dr = P_["dose_response"]
w(r"\begin{table}[h]")
w(r"\caption{Model 1: Out-of-Sample Dose--Response Check Under Engagement Ranking (30 Runs Pooled)}")
w(r"\label{tab:s_dose}")
w(r"\centering\footnotesize")
w(r"\begin{tabular}{@{}lccccc@{}}")
w(r"\toprule")
w(r"Use quintile & 1 & 2 & 3 & 4 & 5 \\")
w(r"\midrule")
w("Mean items/day & " + " & ".join(num(x, 1) for x in dr["items_mid"]) + r" \\")
w("Risk of $W<-1$ (\\%) & " + " & ".join(num(x, 1) for x in dr["risk_pct"]) + r" \\")
w("Risk ratio & " + " & ".join(num(x, 2) for x in dr["rr"]) + r" \\")
w(r"\bottomrule\end{tabular}")
f1, f2 = dr["fits"]["M1_linear"], dr["fits"]["M2_concave"]
w(r"\par\smallskip\parbox{0.92\linewidth}{\scriptsize Weighted fits of $\log$RR on dose above quintile 1: linear $Q=" + num(f1["Q"], 2) +
  r"$; concave $\log(1+x/10)$ $Q=" + num(f2["Q"], 2) + r"$ (3 df). Correlation of items with final $W$: $r=" + num(P_["r_items_W"][0], 3) +
  r"$; of engaged items with final $W$: $r=" + num(P_["r_engaged_W"][0], 3) + r"$.}")
w(r"\end{table}")
open(os.path.join(OUT, "supplementary_tables_robustness.tex"), "w").write("\n".join(R) + "\n")
print("written robustness")
