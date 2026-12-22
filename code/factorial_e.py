"""Model 2 factorial: separates companion design levers and tests reminders at
thresholds that fall inside the observed range of daily use.
Reminders are applied to total daily minutes, treated as one continuous session.
Real sessions are shorter than daily totals, so this gives reminders their
largest possible effect.  Seeds 1-30 as in companion.py.
Run: python3 factorial_e.py (~1 min)
"""
import json
import os

import companion as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "results_factorial_e.json")
E = dict(mult=1.5, cap=300, syc=1.0, bridge=0.0, remind=False)
DES = {
    "ENGAGE": dict(E),
    "REMIND180": dict(E, remind=True, remind_T=180),
    "REMIND60": dict(E, remind=True, remind_T=60),
    "REMIND30": dict(E, remind=True, remind_T=30),
    "HARDCAP60": dict(E, cap=60),
    "LOW_PULL": dict(E, mult=1.0),
    "LOW_SYC": dict(E, syc=0.5),
    "BRIDGE": dict(E, bridge=0.10),
    "BOUNDED": dict(mult=1.0, cap=60, syc=0.5, bridge=0.10, remind=False),
    "NONE": dict(mult=0.0, cap=0, syc=0.0, bridge=0.0, remind=False),
}
C.DESIGN.update(DES)
out = {}
for name in DES:
    runs = [C.run(name, 1 + s) for s in range(30)]
    out[name] = {k: C.summ([r[k] for r in runs]) for k in runs[0]}
    print(name, {k: out[name][k][0] for k in ["dL_adopt", "dL_nonadopt", "offline_change_pct", "minutes",
                                              "high_dep_pct", "over180_pct", "over60_pct", "over30_pct"]}, flush=True)
series = {}
for name in ["NONE", "ENGAGE", "REMIND30", "HARDCAP60", "BOUNDED"]:
    series[name] = [x[0] for x in C.run(name, 1, return_series=True)["series"]]
out["series_seed1"] = series
json.dump(out, open(OUT, "w"), indent=2)
