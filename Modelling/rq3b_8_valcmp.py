"""Validation-only comparison (2021-22) of rq3b_7 runs: raw, 90-day and 180-day recalibration.
Run from Master_Thesis: python Modelling/rq3b_8_valcmp.py _v4val,_v5val_hl180"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rq3b_8_combine as C
tags = sys.argv[1].split(","); rows = []
for side in ("short", "long"):
    for tag in tags:
        W = C.load(tag, "q99", side)
        W = W[W["hk"] < pd.Timestamp("2023-01-01")].reset_index(drop=True)
        for o in ("d1", "h1"):
            L = f"ladder_{o}"
            V = {"raw": W[L].to_numpy(), "rc90": C.rolling_fit(W, [L], 90, fallback=L), "rc180": C.rolling_fit(W, [L], 180, fallback=L)}
            m = (W["date"] >= C.VAL[0]).to_numpy() & W[["clim_roll", "cal_hist_d1", "persist_h1"]].notna().all(1).to_numpy()
            y = W["y"].to_numpy(float)[m]
            ref = min(((W[b].to_numpy(float)[m] - y) ** 2).mean() for b in ("clim_exp", "clim_roll", "persist_d1", "persist_h1", "cal_hist_d1"))
            for k, v in V.items():
                rows.append({"side": side, "tag": tag, "origin": o, "var": k, "BSS": 1 - ((v[m] - y) ** 2).mean() / ref,
                             "PR_AUC": C.R.avg_precision(y, v[m])})
M = pd.DataFrame(rows)
print(M.pivot_table(index=["origin", "var", "tag"], columns="side", values=["BSS", "PR_AUC"]).round(3).to_string())
