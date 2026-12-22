"""Builds every data figure as a separate single-panel, black-and-white PNG
(600 dpi). Panel titles are not drawn on the plots: sub-captions are set in
LaTeX so that they appear below each panel.
Run after analysis.py, simulate.py, factorial_d.py, companion.py and factorial_e.py."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
for f in os.listdir(FIG):
    if f.endswith(".png") and f.startswith("f"):
        os.remove(os.path.join(FIG, f))

K, G1, G2, G3 = "#000000", "#555555", "#8c8c8c", "#c8c8c8"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6, "legend.handlelength": 1.6, "legend.borderaxespad": 0.2, "axes.edgecolor": K, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e0e0e0", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "lines.linewidth": 1.4, "hatch.linewidth": 0.6,
})
W4, H4 = 1.72, 1.55   # four panels across a 7.16 in page
W3, H3 = 2.30, 1.65   # three panels across


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=600)
    plt.close(fig)


ra = json.load(open(os.path.join(DATA, "results_analysis.json")))
rs = json.load(open(os.path.join(DATA, "results_simulation.json")))
rc = json.load(open(os.path.join(DATA, "results_companion.json")))
fd = json.load(open(os.path.join(DATA, "results_factorial_d.json")))
fe = json.load(open(os.path.join(DATA, "results_factorial_e.json")))


# ============================================================ Fig. 2 (empirical anchors)
WC, HC = 1.70, 1.55   # two panels across one 3.5 in column
tr = pd.read_csv(os.path.join(DATA, "yrbs_trends.csv"))
fig, ax = plt.subplots(figsize=(WC, HC))
d = tr[tr.indicator == "persistent_sadness_or_hopelessness"]
ax.errorbar(d.year, d.percent, yerr=[d.percent - d.ci_low, d.ci_high - d.percent], color=K, marker="o",
            ms=3, capsize=1.5, lw=1.1, elinewidth=0.7, label="Persistent sadness")
h = tr[tr.indicator == "social_media_hourly_or_more"]
ax.errorbar(h.year, h.percent, yerr=[h.percent - h.ci_low, h.ci_high - h.percent], color=K, marker="s",
            mfc="white", ms=3.5, capsize=1.5, lw=1.1, ls="--", elinewidth=0.7, label="Hourly use")
ax.set_xticks([2015, 2019, 2023]); ax.set_xticklabels(["15", "19", "23"]); ax.set_xlim(2014, 2026)
ax.set_ylim(25, 50); ax.set_ylabel("Students (%)"); ax.set_xlabel("Survey year (20xx)")
ax.legend(loc="upper left", fontsize=5.6)
save(fig, "f2a_trend")

dr = pd.read_csv(os.path.join(DATA, "riehm2019_dose_response.csv"))
mids = {"none": 0, "le30min": 0.25, "30min_3h": 1.75, "3h_6h": 4.5, "gt6h": 7.5}
fig, ax = plt.subplots(figsize=(WC, HC))
d = dr[dr.outcome == "internalizing_only"]
x = d.category.map(mids).values; yv = d.aRRR.values
lo = np.where(d.lo.isna(), yv, d.lo); hi = np.where(d.hi.isna(), yv, d.hi)
r = ra["studyB_dose_response"]["internalizing_only"]["7.5"]
xs = np.linspace(0, 8, 200)
ax.plot(xs, np.exp(r["slope_per_hour"] * xs), color=G1, lw=1.0, label="M1 linear")
ax.plot(xs, np.exp(r["log_slope"] * np.log1p(xs)), color=K, ls="--", lw=1.2, label="M2 concave")
ax.errorbar(x, yv, yerr=[yv - lo, hi - yv], fmt="o", color=K, mfc="white", ms=3.2, capsize=1.5, lw=0.8, zorder=3)
ax.axhline(1, color=K, lw=0.5); ax.set_ylim(0.8, 3.0); ax.set_xticks([0, 2, 4, 6, 8])
ax.set_xlabel("Daily use (h)"); ax.set_ylabel("Adjusted RR")
ax.legend(loc="upper left", fontsize=5.6)
save(fig, "f2b_dose")

# ============================================================ Fig. 3 (Model 1 factorial)
def cell(rank, guard, sess, lim):
    for c in fd:
        if c["rank"] == rank and c["guard"] == guard and c["session"] == sess and c["limit"] == lim:
            return c
    raise KeyError((rank, guard, sess, lim))

sess = [("none", None, "None"), ("cue", 40, "Soft cue"), ("hard", 40, "Hard 40"), ("hard", 24, "Hard 24")]
arms = [("engage", False, "Engagement", "white", ""), ("engage", True, "Engagement + guardrail", G3, "////"),
        ("war", False, "WAR objective", K, "")]
for tag, key, ylab in [("f3a_mean", "mean_dW", "Mean 90-day change (SD)"), ("f3b_harmed", "harmed", "Harmed group change (SD)")]:
    fig, ax = plt.subplots(figsize=(W3, H3))
    bw = 0.26
    for i, (rk, gd, nm, fc, ht) in enumerate(arms):
        vals = [cell(rk, gd, s_, l_)[key] for s_, l_, _ in sess]
        m = np.array([v[0] for v in vals]); lo = np.array([v[1] for v in vals]); hi = np.array([v[2] for v in vals])
        xp = np.arange(4) + (i - 1) * bw
        ax.bar(xp, m, width=bw, color=fc, edgecolor=K, lw=0.5, hatch=ht, label=nm)
        ax.errorbar(xp, m, yerr=[m - lo, hi - m], fmt="none", color=K, capsize=1, lw=0.6)
    ax.axhline(0, color=K, lw=0.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([s_[2] for s_ in sess])
    ax.set_xlabel("Session control"); ax.set_ylabel(ylab)
    if key == "mean_dW":
        ax.set_ylim(-0.09, 0.21); ax.legend(loc="upper left", fontsize=5.6)
    save(fig, tag)

fig, ax = plt.subplots(figsize=(W3, H3))
fr = rs["frontier"]; lams = sorted(fr, key=float)
pass
mk = {"none": "o", "cue": "D", "hard": "s"}
for rk, gd, fc, nm in [("engage", False, "white", "Engagement"), ("war", False, K, "WAR objective")]:
    for s_, l_, lab in sess:
        c = cell(rk, gd, s_, l_)
        ax.plot(c["items"][0], c["mean_dW"][0], mk[s_], color=K, mfc=fc, ms=4.5 if l_ != 24 else 3.2, ls="none")
for s_, l_, lab in sess:
    c = cell("engage", False, s_, l_)
    off = {"None": (-6, 6), "Soft cue": (2, 6), "Hard 40": (-24, -10), "Hard 24": (-6, -10)}[lab]
    ax.annotate(lab, (c["items"][0], c["mean_dW"][0]), xytext=off, textcoords="offset points", fontsize=5.6)
from matplotlib.lines import Line2D
hs = [Line2D([], [], marker="o", color=K, mfc="white", ls="none", ms=4),
      Line2D([], [], marker="o", color=K, mfc=K, ls="none", ms=4)]
ax.legend(hs, ["Engagement ranking (open)", "WAR objective (filled)"], loc="center left",
          bbox_to_anchor=(0.0, 0.5), fontsize=5.6)
ax.axhline(0, color=K, lw=0.5)
ax.set_xlabel("Items viewed per day"); ax.set_ylabel("Mean 90-day change (SD)")
ax.set_xlim(15, 33)
save(fig, "f3c_exposure")

# ============================================================ Fig. 4 (Model 2)
dn = {"NONE": "No access", "ENGAGE": "Engagement-optimized", "REMIND30": "Reminder at 30 min",
      "HARDCAP60": "Hard cap 60 min", "BOUNDED": "Bounded design"}
fig, ax = plt.subplots(figsize=(W3, H3))
for d_, ls, col in [("NONE", ":", K), ("ENGAGE", "-", K), ("REMIND30", "--", G2), ("HARDCAP60", (0, (5, 1, 1, 1)), G1), ("BOUNDED", "-.", K)]:
    s_ = np.array(fe["series_seed1"][d_])
    ax.plot(np.arange(1, len(s_) + 1), s_, color=col, ls=ls, lw=1.1, label=dn[d_])
ax.axhline(0, color=K, lw=0.4)
ax.set_xlabel("Day"); ax.set_ylabel("Change in loneliness, users (SD)"); ax.set_ylim(-0.08, 0.27)
ax.legend(loc="upper left", fontsize=5.6)
save(fig, "f4a_series")

order = [("ENGAGE", "Engagement-optimized"), ("REMIND180", "Reminder 180 min"), ("REMIND60", "Reminder 60 min"),
         ("REMIND30", "Reminder 30 min"), ("HARDCAP60", "Hard cap 60 min"), ("LOW_PULL", "Lower engagement pull"),
         ("LOW_SYC", "Lower sycophancy"), ("BRIDGE", "Bridge-to-people"), ("BOUNDED", "Bounded (all levers)")]
fig, ax = plt.subplots(figsize=(W3, H3))
yy = np.arange(len(order))[::-1]
m = np.array([fe[k]["dL_adopt"][0] for k, _ in order]); lo = np.array([fe[k]["dL_adopt"][1] for k, _ in order]); hi = np.array([fe[k]["dL_adopt"][2] for k, _ in order])
fills = [("white", "") if k == "ENGAGE" else ((G3, "////") if k.startswith("REMIND") or k == "HARDCAP60" else ((K, "") if k == "BOUNDED" else ("white", "xxx"))) for k, _ in order]
for y_, v_, (fc, ht) in zip(yy, m, fills):
    ax.barh(y_, v_, color=fc, edgecolor=K, lw=0.5, hatch=ht, height=0.62)
ax.errorbar(m, yy, xerr=[m - lo, hi - m], fmt="none", color=K, capsize=1, lw=0.6)
ax.axvline(0, color=K, lw=0.5)
ax.set_yticks(yy); ax.set_yticklabels([n for _, n in order], fontsize=5.8)
ax.set_xlabel("90-day change in loneliness, users (SD)"); ax.set_xlim(-0.08, 0.2)
save(fig, "f4b_levers")

# break-even boundaries: displacement at which net effect vs. no access = 0
sens = rc["sensitivity"]
rel = np.array(sens["relief"]); dis = np.array(sens["displace"])
fig, ax = plt.subplots(figsize=(W3, H3))
bound = {}
for d_, ls, mk in [("ENGAGE", "-", "s"), ("BOUNDED", "--", "o")]:
    Z = np.array(sens["grid"][d_])            # rows: displacement, cols: relief
    xs_, ys_ = [], []
    for j, r_ in enumerate(rel):
        col = Z[:, j]
        y0 = None
        if col[0] >= 0:
            y0 = 0.0
        else:
            for i in range(len(dis) - 1):
                if col[i] < 0 <= col[i + 1]:
                    y0 = dis[i] + (0 - col[i]) * (dis[i + 1] - dis[i]) / (col[i + 1] - col[i]); break
        if y0 is None:
            y0 = 0.75   # no harm anywhere on the tested grid (top edge)
        xs_.append(r_); ys_.append(y0)
    bound[d_] = list(zip(map(float, xs_), map(float, ys_)))
    ax.plot(xs_, ys_, ls=ls, marker=mk, color=K, mfc="white", ms=3.5, lw=1.1,
            label=("Engagement-optimized" if d_ == "ENGAGE" else "Well-being-bounded"))
ax.fill_between(rel, [b[1] for b in bound["ENGAGE"]], 0.75, color=G3, alpha=0.6, lw=0)
ax.text(0.0085, 0.52, "harm region,\nengagement design", fontsize=5.8)
ax.plot(0.006, 0.50, "*", color=K, ms=7)
ax.annotate("default", (0.006, 0.50), xytext=(-8, 6), textcoords="offset points", fontsize=6)
ax.set_xlim(0, 0.016); ax.set_ylim(0, 0.78)
ax.set_xlabel("Lasting relief per day (SD)"); ax.set_ylabel("Max. offline time displaced")
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.3), fontsize=5.6)
save(fig, "f4c_boundary")
diff = np.array(sens["grid"]["BOUNDED"]) - np.array(sens["grid"]["ENGAGE"])
json.dump(dict(boundaries=bound, bounded_better_cells=int((diff < 0).sum()), cells=int(diff.size),
               bounded_minus_engage_min=float(diff.min()), bounded_minus_engage_max=float(diff.max()),
               engage_harm_cells=int((np.array(sens["grid"]["ENGAGE"]) > 0).sum()),
               bounded_harm_cells=int((np.array(sens["grid"]["BOUNDED"]) > 0).sum())),
          open(os.path.join(DATA, "results_companion_boundary.json"), "w"), indent=2)
print("figures:", sorted(os.listdir(FIG)))
