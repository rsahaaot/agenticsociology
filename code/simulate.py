"""
Model 1: agent-based model of feed ranking and adolescent well-being.

A theory-driven simulation calibrated to published patterns: (i) 46% / 44% / 10%
of adolescents feel better / no different / worse after passive use (Beyens et
al., 2020), and (ii) under engagement ranking the end-of-run correlation between
daily use and well-being is about r = -0.10, inside the meta-analytic range
(Teague et al., 2026).

Ranking is built from three separable modules (see run(..., spec=...)):
  A  objective: "engage" (predicted engagement) or "war" (engagement + stated
     value + predicted mood effect); "chrono" gives random order
  B  guardrail: penalty on comparison content for users predicted to be harmed
  C  session control: "none", "cue" (soft stop cue) or "hard" (daily item limit)

Named policies used in the main runs
  NONE      no access
  CHRONO    random/chronological order
  ENGAGE    A = engage
  ENGAGE+T  A = engage, C = cue
  WAR-R     A = war
  WAR       A = war, B = on, C = cue

Run: python3 simulate.py   (about 4 minutes)
"""
import json
import os

import networkx as nx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")

# ---------------------------------------------------------------- parameters
P = dict(
    N=1000,            # adolescents
    T=90,              # days
    POOL=80,           # candidate items per day (also max items per day)
    K_NET=10,          # mean degree of peer network
    P_REWIRE=0.10,     # small-world rewiring
    THETA=0.04,        # daily pull back to personal baseline
    SIGMA=0.04,        # daily noise in well-being (SD units)
    CONT_ENG=0.985,    # prob. to keep scrolling after engaging
    CONT_SKIP=0.94,    # prob. to keep scrolling after skipping
    DOSE_FREE=45,      # items per day before displacement cost starts
    DOSE_COST=0.0003,  # displacement cost per item beyond DOSE_FREE
    BUDGET=40,         # session cue starts after this many items
    CUE=0.85,          # multiplier on continue prob. after cue
    SCALE=0.2,         # global scale of content effects (calibrated)
    GROUP_ACC=0.70,    # platform accuracy in predicting user's group
)
# content types: 0 friends, 1 entertainment, 2 appearance/comparison,
#                3 outrage/conflict, 4 support/learning
TYPES = ["Friends", "Entertainment", "Comparison", "Outrage", "Support"]
PREVAL = np.array([0.22, 0.30, 0.20, 0.15, 0.13])   # share of supply
BASE_LOGIT = np.array([0.2, 0.3, 0.6, 0.8, -0.4])   # engagement pull
LOWW_PULL = np.array([0.0, 0.05, 0.2, 0.2, 0.0])   # extra pull at low W
STATED = np.array([0.8, 0.5, 0.2, 0.1, 0.7])        # stated value (0-1)
# per-item well-being effect by susceptibility group (rows) and type (cols)
# groups: 0 = benefit (46%), 1 = neutral (44%), 2 = harmed (10%)
EFFECT = np.array([
    [0.0030, 0.0008, 0.0008, -0.0010, 0.0020],
    [0.0015, 0.0002, -0.0008, -0.0015, 0.0010],
    [0.0008, -0.0005, -0.0110, -0.0060, 0.0010],
])
GROUP_SHARE = np.array([0.46, 0.44, 0.10])
PEER_W = 0.0015  # friend items carry peers' mood (emotional contagion)

POLICIES = ["NONE", "CHRONO", "ENGAGE", "ENGAGE+T", "WAR-R", "WAR"]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def run(policy, seed, lam=1.0, scale=None, return_agents=False, spec=None):
    """policy: one of POLICIES, or "SPEC" with spec=dict(rank, guard, session, limit).
    rank: "engage" | "war"; guard: bool; session: "none" | "cue" | "hard"; limit: items."""
    p = dict(P)
    if spec is None:
        spec = {"NONE": None, "CHRONO": dict(rank="chrono", guard=False, session="none"),
                "ENGAGE": dict(rank="engage", guard=False, session="none"),
                "ENGAGE+T": dict(rank="engage", guard=False, session="cue"),
                "WAR-R": dict(rank="war", guard=False, session="none"),
                "WAR": dict(rank="war", guard=True, session="cue")}[policy]
    limit = (spec or {}).get("limit", p["BUDGET"])
    if scale is not None:
        p["SCALE"] = scale
    rng = np.random.default_rng(seed)
    N, T, M = p["N"], p["T"], p["POOL"]
    G = nx.watts_strogatz_graph(N, p["K_NET"], p["P_REWIRE"], seed=int(seed))
    A = nx.to_scipy_sparse_array(G, format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    group = rng.choice(3, size=N, p=GROUP_SHARE)
    # platform's noisy estimate of group
    guess = np.where(rng.random(N) < p["GROUP_ACC"], group,
                     rng.choice(3, size=N, p=GROUP_SHARE))
    taste = rng.normal(0, 0.5, size=(N, 5))
    W0 = rng.normal(0, 1, N)
    W = W0.copy()
    eff = EFFECT[group] * p["SCALE"]          # true effects (N x 5)
    eff_hat = EFFECT[guess].astype(float)     # predicted effects
    belief = (spec or {}).get("belief")
    if belief is not None:
        # Wrong or weak platform beliefs about mood effects (robustness test).
        # A separate random stream keeps every other draw identical.
        brng = np.random.default_rng(int(seed) + 99991)
        kind, val = belief
        if kind == "noise":        # multiplicative error on each user x type estimate
            eff_hat = eff_hat * (1 + brng.normal(0, val, size=eff_hat.shape))
        elif kind == "shrink":     # platform underestimates every effect
            eff_hat = eff_hat * val
        elif kind == "flip":       # wrong sign for a share of users
            eff_hat = np.where((brng.random(N) < val)[:, None], -eff_hat, eff_hat)
        elif kind == "pooled":     # one population-average estimate for everyone
            eff_hat = np.tile(GROUP_SHARE @ EFFECT, (N, 1))
        elif kind == "random":     # estimates unrelated to the truth
            eff_hat = brng.normal(0, EFFECT.std(), size=eff_hat.shape)
        elif kind == "values":     # mood term switched off; stated values only
            eff_hat = np.zeros_like(eff_hat)
        else:
            raise ValueError(kind)
    use = np.zeros((T, N))
    eng = np.zeros((T, N))
    rows = np.arange(N)[:, None]
    for t in range(T):
        if policy == "NONE":
            n_items = np.zeros(N)
            n_eng = np.zeros(N)
            dW = np.zeros(N)
        else:
            items = rng.choice(5, size=(N, M), p=PREVAL)
            lowW = np.clip(-W, 0, None)[:, None]
            pe = sigmoid(BASE_LOGIT[items] + taste[rows, items]
                         + LOWW_PULL[items] * lowW)
            harmed = (guess == 2)[:, None]
            if spec["rank"] == "chrono":
                order = np.argsort(rng.random((N, M)), axis=1)
            elif spec["rank"] == "engage":
                score = pe - (2.0 * harmed * (items == 2) if spec["guard"] else 0.0)
                order = np.argsort(-score, axis=1)
            else:  # WAR objective: engagement + stated value + predicted mood effect
                mood_hat = eff_hat[rows, items] / np.abs(EFFECT).max()
                score = pe + lam * (0.5 * STATED[items] + 0.5 * mood_hat)
                if spec["guard"]:
                    # guardrail: predicted-harmed users see far less comparison
                    score = score - 2.0 * harmed * (items == 2)
                order = np.argsort(-score, axis=1)
            items = np.take_along_axis(items, order, axis=1)
            pe = np.take_along_axis(pe, order, axis=1)
            active = np.ones(N, bool)
            n_items = np.zeros(N)
            n_eng = np.zeros(N)
            dW = np.zeros(N)
            peer_mood = (A @ W) / np.maximum(deg, 1)
            use_cue = spec["session"] == "cue"
            use_hard = spec["session"] == "hard"
            for j in range(M):
                if not active.any():
                    break
                k = items[:, j]
                engaged = rng.random(N) < pe[:, j]
                w_item = np.where(engaged, 1.0, 0.3)
                e = eff[np.arange(N), k]
                e = e + (k == 0) * PEER_W * p["SCALE"] * peer_mood
                dW += active * w_item * e
                n_items += active
                n_eng += active * engaged
                cont = np.where(engaged, p["CONT_ENG"], p["CONT_SKIP"])
                if use_cue and j + 1 >= p["BUDGET"]:
                    cont = cont * p["CUE"]
                active = active & (rng.random(N) < cont)
                if use_hard:
                    active = active & (n_items < limit)
            dW -= p["DOSE_COST"] * np.clip(n_items - p["DOSE_FREE"], 0, None)
        W = (W + dW + p["THETA"] * (W0 - W)
             + rng.normal(0, p["SIGMA"], N))
        use[t] = n_items
        eng[t] = n_eng
    mean_use = use[-30:].mean(axis=0)
    mean_eng = eng[-30:].mean(axis=0)
    dW_total = W - W0
    out = dict(
        policy=policy, seed=int(seed), lam=lam,
        mean_dW=float(dW_total.mean()),
        decline_pct=float(100 * np.mean(dW_total < -0.25)),
        items_per_day=float(mean_use.mean()),
        r_use_W=float(np.corrcoef(mean_use, W)[0, 1]) if mean_use.std() > 0 else 0.0,
        dW_by_group=[float(dW_total[group == g].mean()) for g in range(3)],
        decline_by_group=[float(100 * np.mean(dW_total[group == g] < -0.25))
                          for g in range(3)],
        sd_W=float(W.std()),
    )
    if return_agents:
        out["agents"] = dict(group=group.tolist(), dW=dW_total.tolist(),
                             use=mean_use.tolist(), engaged=mean_eng.tolist(),
                             W=W.tolist(), W0=W0.tolist())
    return out


def summarize(vals):
    v = np.asarray(vals, float)
    m = v.mean()
    h = 1.959964 * v.std(ddof=1) / np.sqrt(len(v))
    return [round(m, 4), round(m - h, 4), round(m + h, 4)]


if __name__ == "__main__":
    import sys
    R = 30
    # ---- 1. calibration check: r(use, W) under ENGAGE for SCALE grid
    calib = {}
    for sc in [0.0, 0.1, 0.2, 0.3, 0.5]:
        rs = [run("ENGAGE", 1000 + s, scale=sc)["r_use_W"] for s in range(8)]
        calib[sc] = summarize(rs)
        print("calibration scale", sc, calib[sc], flush=True)
    # ---- 2. main comparison
    main = {}
    agents_example = {}
    for pol in POLICIES:
        runs = [run(pol, 1 + s, return_agents=(s == 0)) for s in range(R)]
        agents_example[pol] = runs[0].pop("agents")
        main[pol] = dict(
            mean_dW=summarize([r["mean_dW"] for r in runs]),
            decline_pct=summarize([r["decline_pct"] for r in runs]),
            items_per_day=summarize([r["items_per_day"] for r in runs]),
            r_use_W=summarize([r["r_use_W"] for r in runs]),
            dW_group=[summarize([r["dW_by_group"][g] for r in runs]) for g in range(3)],
            decline_group=[summarize([r["decline_by_group"][g] for r in runs]) for g in range(3)],
        )
        print(pol, main[pol]["mean_dW"], main[pol]["decline_pct"],
              main[pol]["items_per_day"], main[pol]["r_use_W"], flush=True)
    # ---- 3. trade-off curve for WAR weight lambda
    frontier = {}
    for lam in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        runs = [run("WAR", 500 + s, lam=lam) for s in range(12)]
        frontier[lam] = dict(
            mean_dW=summarize([r["mean_dW"] for r in runs]),
            items_per_day=summarize([r["items_per_day"] for r in runs]),
            decline_pct=summarize([r["decline_pct"] for r in runs]))
        print("lambda", lam, frontier[lam], flush=True)
    # ---- 4. sensitivity: platform prediction accuracy
    sens = {}
    for acc in [0.4, 0.7, 0.9]:
        P["GROUP_ACC"] = acc
        runs = [run("WAR", 800 + s) for s in range(12)]
        sens[acc] = dict(mean_dW=summarize([r["mean_dW"] for r in runs]),
                         harmed_dW=summarize([r["dW_by_group"][2] for r in runs]))
        print("acc", acc, sens[acc], flush=True)
    P["GROUP_ACC"] = 0.70
    json.dump(dict(params=P, calibration=calib, main=main, frontier=frontier,
                   sensitivity_accuracy=sens),
              open(os.path.join(OUT, "results_simulation.json"), "w"), indent=2)
    json.dump(agents_example, open(os.path.join(OUT, "sim_agents_seed1.json"), "w"))
