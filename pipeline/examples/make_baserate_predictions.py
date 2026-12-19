#!/usr/bin/env python3
"""Example of the prediction file that 31_evaluate_detector.py reads: the text-blind
base-rate predictor (each report scored by its source LLM's training-set rate; under
held-out source the unseen LLM gets the pooled rate). Use it as a template.

    python3 make_baserate_predictions.py ../../results/benchmark_labels.csv.gz baserate_predictions.csv
"""
import pandas as pd, sys
H=["H1","H2","H3","H4","H5","H6","any_hallucination"]; K=["model","technique","video"]
lab=pd.read_csv(sys.argv[1],usecols=K+H+["split_random"]); rows=[]
tr=lab[lab.split_random=="train"]; te=lab[lab.split_random=="test"]
p=te[K].copy(); 
for t in H: p[t]=te.model.map(tr.groupby("model")[t].mean())
p["condition"]="standard"; rows.append(p)
for s in ["Claude","GPT","Gemini"]:
    q=lab[lab.model==s][K].copy()
    for t in H: q[t]=lab[lab.model!=s][t].mean()
    q["condition"]=f"loso_{s}"; rows.append(q)
pd.concat(rows).to_csv(sys.argv[2],index=False)
