"""Global sensitivity of the Model 1 comparison (27 settings).
Varies effect scale s, harmed share and low-mood pull jointly, and runs five
policies with 4 seeds each: engagement ranking; engagement + soft cue;
engagement + exposure-matched hard limit (24 items); WAR objective only (no
guardrail, no session control); full WAR.  Run: python3 sensitivity_d.py (~12 min)
"""
import itertools
import json
import os

import numpy as np

import simulate as S

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "results_sensitivity_d.json")
POL = {"ENGAGE": dict(rank="engage", guard=False, session="none"),
       "CUE": dict(rank="engage", guard=False, session="cue"),
       "HARD24": dict(rank="engage", guard=False, session="hard", limit=24),
       "WAR_OBJ": dict(rank="war", guard=False, session="none"),
       "WAR_FULL": dict(rank="war", guard=True, session="cue")}
base_share, base_pull = S.GROUP_SHARE.copy(), S.LOWW_PULL.copy()
rows = []
for scale, harmed, pull in itertools.product([0.1, 0.2, 0.3], [0.05, 0.10, 0.20], [0.1, 0.2, 0.4]):
    rest = 1 - harmed
    S.GROUP_SHARE[:] = [rest * 46 / 90, rest * 44 / 90, harmed]
    S.LOWW_PULL[:] = np.array([0.0, pull / 4, pull, pull, 0.0])
    res = {}
    for name, spec in POL.items():
        runs = [S.run("SPEC", 2000 + k, scale=scale, spec=spec) for k in range(4)]
        res[name] = dict(dW=float(np.mean([r["mean_dW"] for r in runs])),
                         decline=float(np.mean([r["decline_pct"] for r in runs])),
                         harmed=float(np.mean([r["dW_by_group"][2] for r in runs])))
    rows.append(dict(scale=scale, harmed=harmed, pull=pull, res=res))
    print(scale, harmed, pull, {k: round(v["dW"], 3) for k, v in res.items()}, flush=True)
S.GROUP_SHARE[:], S.LOWW_PULL[:] = base_share, base_pull


def count(f):
    return int(sum(bool(f(r["res"])) for r in rows))


summary = dict(
    n=len(rows),
    warobj_beats_hard24_dW=count(lambda x: x["WAR_OBJ"]["dW"] > x["HARD24"]["dW"]),
    warobj_beats_hard24_decline=count(lambda x: x["WAR_OBJ"]["decline"] < x["HARD24"]["decline"]),
    warobj_beats_hard24_harmed=count(lambda x: x["WAR_OBJ"]["harmed"] > x["HARD24"]["harmed"]),
    warfull_best_dW=count(lambda x: x["WAR_FULL"]["dW"] >= max(v["dW"] for v in x.values())),
    warfull_best_decline=count(lambda x: x["WAR_FULL"]["decline"] <= min(v["decline"] for v in x.values())),
    hard24_gain=[min(r["res"]["HARD24"]["dW"] - r["res"]["ENGAGE"]["dW"] for r in rows),
                 max(r["res"]["HARD24"]["dW"] - r["res"]["ENGAGE"]["dW"] for r in rows)],
    cue_gain=[min(r["res"]["CUE"]["dW"] - r["res"]["ENGAGE"]["dW"] for r in rows),
              max(r["res"]["CUE"]["dW"] - r["res"]["ENGAGE"]["dW"] for r in rows)],
    warobj_gain=[min(r["res"]["WAR_OBJ"]["dW"] - r["res"]["ENGAGE"]["dW"] for r in rows),
                 max(r["res"]["WAR_OBJ"]["dW"] - r["res"]["ENGAGE"]["dW"] for r in rows)],
)
print(summary)
json.dump(dict(rows=rows, summary=summary), open(OUT, "w"), indent=2)
