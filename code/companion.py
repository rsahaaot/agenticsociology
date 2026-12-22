"""
Model 2: agent-based model of AI companion chatbots and adolescent loneliness.

Stylized, theory-driven model. Directions of effects follow published work:
  * companion conversations give short-term relief from loneliness
    (De Freitas et al., J. Consumer Research 2026);
  * heavier voluntary daily use goes with more loneliness, less socializing
    with people and more emotional dependence (Fang et al., arXiv:2503.17473);
  * lonelier people are more likely to adopt and to use more (selection);
  * 72% of U.S. teens have used an AI companion (Common Sense Media 2025).
Magnitudes are NOT estimated from data; Section "sensitivity" maps the
conclusions across the plausible range of the two key parameters.

Designs compared
  NONE      no companion access (e.g., an under-18 ban)
  ENGAGE    engagement-optimized companion (proactive messages, high
            agreeableness / sycophancy, no limits)
  REMIND    ENGAGE plus a break reminder after 3 hours of continuous use
            (the minimum required by California SB 243 for known minors)
  BOUNDED   well-being-bounded companion: daily cap of 60 min for minors,
            lower sycophancy, and "bridge-to-people" nudges

Run: python3 companion.py   (about 1 minute)
"""
import json
import os

import networkx as nx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")

C = dict(
    N=1000, T=90, K_NET=10, P_REWIRE=0.10,
    ADOPT=0.72,          # share who ever use a companion
    ADOPT_SLOPE=0.5,     # lonelier teens adopt more (logit per SD)
    M0=12.0,             # baseline minutes/day for an average adopter
    A_L=0.25,            # use rises with loneliness (log-minutes per SD)
    TASTE=0.7,           # person-level spread in use (log-minutes SD)
    A_D=0.80,            # use rises with dependence
    RELIEF=0.006,        # max lasting daily relief from feeling heard (SD units)
    MOMENT=0.04,         # max momentary relief right after a session (SD units)
    DISPLACE=0.50,       # max share of offline time displaced
    H=0.04,              # loneliness response to offline contact
    THETA=0.04, SIGMA=0.04,
    K_DEP=0.02, DECAY=0.02, WITHDRAW=0.15,
)
DESIGN = {
    "NONE":    dict(mult=0.0, cap=0,   syc=0.0, bridge=0.0, remind=False),
    "ENGAGE":  dict(mult=1.5, cap=300, syc=1.0, bridge=0.0, remind=False),
    "REMIND":  dict(mult=1.5, cap=300, syc=1.0, bridge=0.0, remind=True),
    "BOUNDED": dict(mult=1.0, cap=60,  syc=0.5, bridge=0.10, remind=False),
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def run(design, seed, relief=None, displace=None, return_series=False):
    p = dict(C)
    if relief is not None:
        p["RELIEF"] = relief
    if displace is not None:
        p["DISPLACE"] = displace
    d = DESIGN[design]
    rng = np.random.default_rng(seed)
    N, T = p["N"], p["T"]
    G = nx.watts_strogatz_graph(N, p["K_NET"], p["P_REWIRE"], seed=int(seed))
    A = nx.to_scipy_sparse_array(G, format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    L0 = rng.normal(0, 1, N)
    L = L0.copy()
    S0 = 60 * np.exp(rng.normal(0, 0.4, N) - 0.25 * L0)
    adopt = rng.random(N) < sigmoid(np.log(p["ADOPT"] / (1 - p["ADOPT"])) + p["ADOPT_SLOPE"] * L0)
    D = np.zeros(N)
    taste = rng.normal(0, p["TASTE"], N)
    series, mins, raw_over = [], np.zeros((T, N)), np.zeros(3)
    for t in range(T):
        m = adopt * p["M0"] * np.exp(taste + p["A_L"] * L + p["A_D"] * D) * d["mult"]
        m = m * np.exp(rng.normal(0, 0.6, N))       # day-to-day variation
        if adopt.any():
            raw_over += np.array([np.mean(m[adopt] > x) for x in (180, 60, 30)])
        m = np.minimum(m, d["cap"])
        if d["remind"]:
            T_r = d.get("remind_T", 180)
            m = np.where(m > T_r, T_r + 0.7 * (m - T_r), m)
        relief = p["RELIEF"] * (1 - np.exp(-m / 30))
        avail = S0 * (1 - p["DISPLACE"] * m / (m + 90)) * np.exp(-p["WITHDRAW"] * D)
        avail = avail * (1 + d["bridge"] * (m > 0))
        friends = (A @ (avail / S0)) / np.maximum(deg, 1)
        offline = avail * (0.5 + 0.5 * friends)
        L = (L + p["THETA"] * (L0 - L) - relief
             - p["H"] * (offline / S0 - 1) + rng.normal(0, p["SIGMA"], N))
        D = D + p["K_DEP"] * (m / 60) * d["syc"] - p["DECAY"] * D
        mins[t] = m
        if return_series:
            series.append([float((L - L0)[adopt].mean()), float((L - L0)[~adopt].mean())])
    dL = L - L0
    moment = p["MOMENT"] * (1 - np.exp(-m / 30))   # felt right after last session
    top = L0 >= np.quantile(L0, 0.75)
    m_last = mins[-30:].mean(axis=0)
    out = dict(
        dL_all=float(dL.mean()),
        after_session=float((dL - moment)[adopt].mean()),
        dL_adopt=float(dL[adopt].mean()),
        dL_nonadopt=float(dL[~adopt].mean()),
        dL_top=float(dL[top & adopt].mean()),
        offline_change_pct=float(100 * (offline[adopt] / S0[adopt] - 1).mean()),
        minutes=float(m_last[adopt].mean()),
        high_dep_pct=float(100 * np.mean(D[adopt] > 1.0)),
        over180_pct=float(100 * raw_over[0] / T), over60_pct=float(100 * raw_over[1] / T),
        over30_pct=float(100 * raw_over[2] / T),
        r_use_L=float(np.corrcoef(m_last[adopt], L[adopt])[0, 1]) if design != "NONE" else 0.0,
    )
    if return_series:
        out["series"] = series
    return out


def summ(v):
    v = np.asarray(v, float)
    h = 1.959964 * v.std(ddof=1) / np.sqrt(len(v))
    return [round(v.mean(), 4), round(v.mean() - h, 4), round(v.mean() + h, 4)]


if __name__ == "__main__":
    R = 30
    main, series = {}, {}
    for des in DESIGN:
        runs = [run(des, 1 + s, return_series=(s == 0)) for s in range(R)]
        series[des] = runs[0].pop("series")
        main[des] = {k: summ([r[k] for r in runs]) for k in runs[0]}
        print(des, {k: v[0] for k, v in main[des].items()}, flush=True)
    # selection-only check: no relief, no displacement, no withdrawal
    C_save = dict(C)
    C.update(RELIEF=0.0, DISPLACE=0.0, WITHDRAW=0.0)
    sel = summ([run("ENGAGE", 300 + s)["r_use_L"] for s in range(10)])
    C.clear(); C.update(C_save)
    print("selection-only r", sel)
    # sensitivity: net effect of ENGAGE and BOUNDED vs NONE among adopters
    reliefs = [0.0, 0.004, 0.008, 0.012, 0.016]
    displaces = [0.0, 0.25, 0.50, 0.75]
    grid = {"ENGAGE": [], "BOUNDED": []}
    for des in grid:
        for dsp in displaces:
            row = []
            for rel in reliefs:
                vals = [run(des, 700 + s, relief=rel, displace=dsp)["dL_adopt"]
                        - run("NONE", 700 + s)["dL_adopt"] for s in range(6)]
                row.append(round(float(np.mean(vals)), 4))
            grid[des].append(row)
        print(des, grid[des], flush=True)
    json.dump(dict(params=C, design=DESIGN, main=main, selection_only_r=sel,
                   sensitivity=dict(relief=reliefs, displace=displaces, grid=grid),
                   series=series),
              open(os.path.join(OUT, "results_companion.json"), "w"), indent=2)
