"""Model 1 robustness tests added for the compressed manuscript.

Test A (wrong platform beliefs). The WAR objective uses the platform's estimate
of each content type's effect on each user's mood. Here that estimate is wrong:
noisy, shrunk, sign-flipped for a share of users, pooled across users, random,
or switched off (stated values only). Each WAR variant is compared with
engagement ranking under a hard 24-item limit, with and without the same limit.

Test B (a pattern the model is not tuned to). Calibration targets only the
size of the use-outcome correlation. Here the shape of the dose-response curve
under engagement ranking is compared with the concave shape found in the PATH
cohort (Riehm et al., 2019): risk of low final well-being (W < -1) by use
quintile, fitted with the same log-linear (M1) and log(1+h) (M2) forms.
The script also reports r(items, W) and r(engaged items, W) as a descriptive
check.

Run: python3 robustness_d.py   (about 6 minutes on two cores)
Output: data/results_robustness_d.json
"""
import json, os
import numpy as np
from multiprocessing import Pool
from simulate import run, summarize

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
R = 30
SEEDS = [1 + s for s in range(R)]          # same seeds as the factorial design

BELIEFS = [
    ("true", None),
    ("noise_0.5", ("noise", 0.5)),
    ("noise_1.0", ("noise", 1.0)),
    ("shrink_0.5", ("shrink", 0.5)),
    ("flip_0.2", ("flip", 0.2)),
    ("flip_0.4", ("flip", 0.4)),
    ("pooled", ("pooled", None)),
    ("random", ("random", None)),
    ("values_only", ("values", None)),
]


def job(args):
    name, spec, seed, agents = args
    r = run("SPEC", seed, spec=spec, return_agents=agents)
    return name, seed, r


def cells():
    jobs = []
    for seed in SEEDS:
        jobs.append(("ENGAGE", dict(rank="engage", guard=False, session="none"), seed, True))
        jobs.append(("ENGAGE+HARD24", dict(rank="engage", guard=False, session="hard", limit=24), seed, False))
        for name, b in BELIEFS:
            spec = dict(rank="war", guard=False, session="none")
            if b is not None:
                spec["belief"] = b
            jobs.append((f"WAR[{name}]", spec, seed, False))
            spec24 = dict(spec, session="hard", limit=24)
            jobs.append((f"WAR[{name}]+HARD24", spec24, seed, False))
    return jobs


def concavity_test(agents_runs):
    """Relative risk of low final well-being (W < -1) by use quintile, pooled over
    runs, then log-linear and log-concave fits, as in the PATH anchor."""
    use = np.concatenate([np.asarray(a["use"]) for a in agents_runs])
    W = np.concatenate([np.asarray(a["W"]) for a in agents_runs])
    q = np.quantile(use, [0.2, 0.4, 0.6, 0.8])
    b = np.digitize(use, q)
    mid = np.array([use[b == k].mean() for k in range(5)])
    risk = np.array([np.mean(W[b == k] < -1.0) for k in range(5)])
    n = np.array([np.sum(b == k) for k in range(5)])
    rr = risk / risk[0]
    x = mid - mid[0]                       # dose above the lowest-use group
    y = np.log(rr[1:])
    se2 = (1 - risk[1:]) / (risk[1:] * n[1:]) + (1 - risk[0]) / (risk[0] * n[0])
    w = 1 / se2
    out = {}
    for name, f in [("M1_linear", x[1:]), ("M2_concave", np.log1p(x[1:] / 10.0))]:
        beta = np.sum(w * f * y) / np.sum(w * f * f)
        Q = float(np.sum(w * (y - beta * f) ** 2))
        out[name] = dict(beta=float(beta), Q=Q)
    return dict(items_mid=mid.round(2).tolist(), risk_pct=(100 * risk).round(2).tolist(),
                rr=rr.round(3).tolist(), fits=out,
                concave_better=bool(out["M2_concave"]["Q"] < out["M1_linear"]["Q"]))


if __name__ == "__main__":
    jobs = cells()
    with Pool(2) as pool:
        res = pool.map(job, jobs, chunksize=4)
    by = {}
    agents = []
    for name, seed, r in res:
        if "agents" in r:
            agents.append(r.pop("agents"))
        by.setdefault(name, {})[seed] = r
    base24 = by["ENGAGE+HARD24"]
    base = by["ENGAGE"]
    summary = {}
    for name, runs in by.items():
        s = [runs[k] for k in SEEDS]
        summary[name] = dict(
            mean_dW=summarize([r["mean_dW"] for r in s]),
            decline_pct=summarize([r["decline_pct"] for r in s]),
            items_per_day=summarize([r["items_per_day"] for r in s]),
            harmed_dW=summarize([r["dW_by_group"][2] for r in s]),
            benefit_dW=summarize([r["dW_by_group"][0] for r in s]),
            # paired differences against the two engagement baselines
            gain_vs_engage=summarize([runs[k]["mean_dW"] - base[k]["mean_dW"] for k in SEEDS]),
            gain_vs_engage_hard24=summarize([runs[k]["mean_dW"] - base24[k]["mean_dW"] for k in SEEDS]),
            wins_vs_engage_hard24=int(sum(runs[k]["mean_dW"] > base24[k]["mean_dW"] for k in SEEDS)),
        )
        print(f"{name:26s} dW={summary[name]['mean_dW'][0]:+.3f}  items={summary[name]['items_per_day'][0]:5.1f}"
              f"  harmed={summary[name]['harmed_dW'][0]:+.3f}  vs E+H24={summary[name]['gain_vs_engage_hard24'][0]:+.3f}"
              f"  wins={summary[name]['wins_vs_engage_hard24']}/30", flush=True)
    # Test B
    r_items = [np.corrcoef(a["use"], a["W"])[0, 1] for a in agents]
    r_eng = [np.corrcoef(a["engaged"], a["W"])[0, 1] for a in agents]
    pattern = dict(
        r_items_W=summarize(r_items),
        r_engaged_W=summarize(r_eng),
        engaged_stronger_runs=int(sum(abs(e) > abs(i) for e, i in zip(r_eng, r_items))),
        dose_response=concavity_test(agents),
    )
    print("Test B:", json.dumps(pattern, indent=1))
    json.dump(dict(seeds=SEEDS, beliefs=[b[0] for b in BELIEFS], summary=summary, pattern=pattern),
              open(os.path.join(OUT, "results_robustness_d.json"), "w"), indent=2)
