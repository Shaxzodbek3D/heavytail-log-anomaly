"""Evaluation harness: reproduces all tables and figures of the paper.

Usage:
    python experiments.py main        # Table 3 (main comparison, 3 seeds)
    python experiments.py cont        # Fig. 2 data (contamination sweep)
    python experiments.py tail        # Fig. 4 data (tail-heaviness sweep)
"""
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

import loggen
from features import build_features
from detectors import detector_pool, rank_normalize, hybrid_if_ae

REF = dict(sigma=0.52, pi=0.01, alpha=1.5)
PRESETS = [dict(sigma=0.35, pi=0.0,   alpha=1.5),
           dict(sigma=0.52, pi=0.01,  alpha=1.5),
           dict(sigma=0.60, pi=0.015, alpha=1.3),
           dict(sigma=0.70, pi=0.02,  alpha=1.2),
           dict(sigma=0.90, pi=0.03,  alpha=1.0)]

def run_once(seed, cont=0.03, tail=None):
    log, lab = loggen.generate(seed=seed, contamination=cont, **(tail or REF))
    F = build_features(log, loggen.ADMIN_ACTIONS)
    labels = lab.set_index("user_id").loc[F.index, "label"]
    y = (labels != "normal").astype(int).values
    X = StandardScaler().fit_transform(F.values)
    R = rank_normalize(detector_pool(X, cont, seed=42))
    R["Hybrid"] = hybrid_if_ae(R)
    R["Mean5"] = np.mean([R[k] for k in ("IF", "LOF", "OC-SVM", "ECOD", "AE")], 0)
    rows = {}
    for nm, sc in R.items():
        pred = (sc >= np.quantile(sc, 1 - cont)).astype(int)
        row = {"AUC": roc_auc_score(y, sc),
               "PR": average_precision_score(y, sc),
               "F1": f1_score(y, pred)}
        for s in sorted(set(labels[labels != "normal"].str.split("|").str[0])):
            m = labels.str.startswith(s).values
            row[s.split("_")[0]] = pred[m].mean()
        rows[nm] = row
    ua = log[log.user_id.str.startswith(("U", "W"))].groupby("user_id").size()
    return pd.DataFrame(rows).T, float(ua.skew())

def main_table(seeds=(42, 7, 2026)):
    frames = []
    for s in seeds:
        d, _ = run_once(s); d["seed"] = s; frames.append(d)
    agg = pd.concat(frames).groupby(level=0).agg(["mean", "std"])
    agg.round(4).to_csv("results_main.csv")
    print(agg.xs("mean", axis=1, level=1).round(3).to_string())

def cont_sweep(seeds=(42, 7)):
    rows = []
    for c in (0.01, 0.02, 0.03, 0.04, 0.05):
        for s in seeds:
            d, _ = run_once(s, cont=c)
            for nm in ("IF", "AE", "Hybrid"):
                rows.append({"cont": c, "seed": s, "model": nm,
                             "PR": d.loc[nm, "PR"], "F1": d.loc[nm, "F1"]})
    pd.DataFrame(rows).to_csv("results_cont.csv", index=False)
    print("saved results_cont.csv")

def tail_sweep(seeds=(42, 7)):
    rows = []
    for k, pr in enumerate(PRESETS):
        for s in seeds:
            d, sk = run_once(s, tail=pr)
            for nm in d.index:
                rows.append({"preset": k, "skewness": sk, "seed": s, "model": nm,
                             "PR": d.loc[nm, "PR"], "F1": d.loc[nm, "F1"]})
    pd.DataFrame(rows).to_csv("results_tail.csv", index=False)
    print("saved results_tail.csv")

if __name__ == "__main__":
    {"main": main_table, "cont": cont_sweep, "tail": tail_sweep}[
        sys.argv[1] if len(sys.argv) > 1 else "main"]()
