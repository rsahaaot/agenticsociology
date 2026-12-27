#!/usr/bin/env bash
# Reproduces every result, figure and supplementary table (about 35 minutes).
set -e
cd "$(dirname "$0")"
python3 analysis.py            # empirical anchors
python3 simulate.py            # Model 1 main policies, calibration, lambda frontier
python3 factorial_d.py         # Model 1 factorial design (16 cells)
python3 sensitivity_d.py       # Model 1 27-setting sensitivity grid
python3 robustness_d.py        # Model 1 wrong-belief test of WAR and out-of-sample check
python3 -c "import simulate as s, json; s.P['DOSE_COST']=0; o=dict(pure_selection_r=s.summarize([s.run('ENGAGE',1000+i,scale=0.0)['r_use_W'] for i in range(8)])); d=json.load(open('../data/results_simulation.json')); d['pure_selection_check']=o; json.dump(d,open('../data/results_simulation.json','w'),indent=2)"
python3 companion.py           # Model 2 main designs and sensitivity grid
python3 factorial_e.py         # Model 2 lever decomposition and reminder thresholds
python3 make_figures.py        # all data figures (PNG)
bash make_diagrams.sh          # framework diagram (PNG)
python3 make_supplement_tables.py
