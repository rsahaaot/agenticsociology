"""Model 1 factorial: separates the ranking objective from session controls.
Factors: ranking objective {engagement, WAR} x vulnerability guardrail {off, on}
x session control {none, soft cue at 40 items, hard limit at 40 items, hard limit
at 24 items}. The 24-item hard limit matches the daily exposure of the full WAR
(23.7 items), so it compares the same volume of content under a different ranking.
Seeds 1-30 are the same as in simulate.py.  Run: python3 factorial_d.py (~10 min)
"""
import itertools
import json
import os

import numpy as np

import simulate as S

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "results_factorial_d.json")
R = 30
cells = []
sessions = [("none", None), ("cue", 40), ("hard", 40), ("hard", 24)]
for rank, guard, (sess, lim) in itertools.product(["engage", "war"], [False, True], sessions):
    spec = dict(rank=rank, guard=guard, session=sess, limit=lim if lim else 40)
    runs = [S.run("SPEC", s + 1, spec=spec) for s in range(R)]
    row = dict(rank=rank, guard=guard, session=sess, limit=lim,
               mean_dW=S.summarize([r["mean_dW"] for r in runs]),
               decline=S.summarize([r["decline_pct"] for r in runs]),
               items=S.summarize([r["items_per_day"] for r in runs]),
               harmed=S.summarize([r["dW_by_group"][2] for r in runs]),
               benefit=S.summarize([r["dW_by_group"][0] for r in runs]))
    cells.append(row)
    print(rank, guard, sess, lim, row["mean_dW"][0], row["decline"][0], row["items"][0], row["harmed"][0], flush=True)
json.dump(cells, open(OUT, "w"), indent=2)
