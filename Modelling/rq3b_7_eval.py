"""Evaluate rq3b_7 (threshold ladder) against the rq3b_1 baselines and models on identical hours.

Targets: q99 = thesis rolling-quantile label (merged with Output/rq3b_1/predictions.csv);
         s300 / s1000 = hourly spread to the Swiss DA price beyond 300 / 1,000 EUR/MWh (baselines built here:
         rolling hour x day-type frequency, and the calendar + persistence logistic model of rq3b_1).
Metrics: Brier, Brier skill vs best baseline, Murphy reliability / resolution, PR-AUC, ROC-AUC, share of spike
hours in the top 5 % of predicted hours; 95 % bootstrap over days for the Brier-skill difference.
Run: python Modelling/rq3b_7_eval.py [--tag ""] [--cache hourly.parquet]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent               # Modelling/
MOD = HERE
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(MOD)); sys.path.insert(0, str(MOD.parent / "Clean"))
import rq3b_1_riskmodel as R  # noqa: E402
avg_precision, auc = R.avg_precision, R.auc

CAP = pd.Timestamp("2025-03-03")


def murphy(y, p, bins=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False).to_numpy()
    n = np.bincount(q, minlength=bins); ob = y.mean()
    mp = np.bincount(q, weights=p, minlength=bins) / np.maximum(n, 1)
    my = np.bincount(q, weights=y, minlength=bins) / np.maximum(n, 1)
    return float((n * (mp - my) ** 2).sum() / n.sum()), float((n * (my - ob) ** 2).sum() / n.sum())


def top5(y, p):
    k = max(int(round(0.05 * len(p))), 1)
    return float(y[np.argsort(-p)[:k]].sum() / max(y.sum(), 1))


def met(y, p):
    rel, res = murphy(y, p)
    return {"n": len(y), "pos": int(y.sum()), "Brier": float(((p - y) ** 2).mean()), "REL": rel, "RES": res,
            "PR_AUC": avg_precision(y, p), "ROC_AUC": auc(y, p), "top5_capture": top5(y, p), "mean_pred": float(p.mean())}


def boot_bss(d, m, ref, B=1000, seed=1):
    days = d["date"].to_numpy(); u, inv = np.unique(days, return_inverse=True)
    e_m = np.bincount(inv, (d[m] - d["y"]) ** 2); e_r = np.bincount(inv, (d[ref] - d["y"]) ** 2)
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        i = rng.integers(0, len(u), len(u)); out.append(1 - e_m[i].sum() / e_r[i].sum())
    return np.percentile(out, [2.5, 97.5])


def rolling_recal(d, pcol, ycol, window=180, min_pos=10):
    """Platt map refitted every day D on the out-of-sample predictions and outcomes of days D-1-window .. D-2
    (D-1 is not complete at the d1 origin). Fewer than min_pos spikes in the window -> prediction left as is."""
    d = d.sort_values("hk").reset_index(drop=True)
    loc = d["hk"].dt.tz_localize("UTC").dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.normalize()
    days = np.unique(loc); p = d[pcol].to_numpy(float); y = d[ycol].to_numpy(float); out = p.copy()
    di = np.searchsorted(days, loc.to_numpy())
    starts = np.searchsorted(di, np.arange(len(days))); ends = np.r_[starts[1:], len(di)]
    for k, D in enumerate(days):
        a = np.searchsorted(days, D - np.timedelta64(window + 1, "D")); b = k - 1        # days a .. k-2
        if b <= a:
            continue
        i0, i1 = starts[a], starts[b]
        ok = np.isfinite(p[i0:i1]) & np.isfinite(y[i0:i1])
        if y[i0:i1][ok].sum() < min_pos:
            continue
        sl = slice(starts[k], ends[k])
        out[sl] = R._platt_map(p[i0:i1][ok], y[i0:i1][ok], p[sl])
    d[pcol + "_rc"] = out
    return d


def fixed_baselines(h, side, thr):
    """clim_roll / clim_exp and calendar + persistence logistic for the spread target, as in rq3b_1."""
    da = h["ch_price_da_eur_mwh__fc_d1"]
    sp = (h["tgt_price_short_eur_mwh"] - da) if side == "short" else (da - h["tgt_price_long_eur_mwh"])
    g = h[["hk", "cell", "date"] + R.blocks(h)["cal"]].copy()
    g["y"] = (sp > thr).astype("int8").fillna(0)
    g["spike_short_fix"] = g["y"]; g["spike_long_fix"] = g["y"]
    R.add_fixhist(g)
    e, r = R.climatology(g, "y")
    g["clim_exp"], g["clim_roll"] = e, r
    hk = g["hk"].dt.tz_localize(None) if g["hk"].dt.tz is not None else g["hk"]
    g["cal_hist_d1"] = np.nan
    s = R.TEST_START
    while s <= hk.max():
        f1 = s + pd.DateOffset(months=6)
        tr = (hk < s - R.EMBARGO).to_numpy(); te = ((hk >= s) & (hk < f1)).to_numpy()
        if te.any():
            g.loc[te, "cal_hist_d1"] = R.lr_fit_predict(g[tr], g[te], R.blocks(h)["cal"] + [f"fixhist_{side}__lb24h_d1"], "y")
        s = f1
    g["hk"] = hk
    return g[["hk", "date", "y", "clim_exp", "clim_roll", "cal_hist_d1"]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default=""); ap.add_argument("--cache", default="")
    ap.add_argument("--window", type=int, default=180, help="days in the rolling recalibration window (fixed a priori)")
    a = ap.parse_args()
    out = HERE / "Output" / ("rq3b_7" + a.tag)
    D = pd.read_parquet(out / "predictions.parquet")
    D["hk"] = pd.to_datetime(D["hk"])
    parts = []
    for (side, origin), g in D.groupby(["side", "origin"]):
        for t in ("q99", "s300", "s1000"):
            g = rolling_recal(g, f"p_{t}", f"y_{t}", window=a.window)
        parts.append(g)
    D = pd.concat(parts)
    vals = [f"p_{t}{r}" for t in ("q99", "s300", "s1000") for r in ("", "_rc")]
    W = D.pivot_table(index=["hk", "side"], columns="origin", values=vals)
    W.columns = [f"ladder_{o}{'_rc' if v.endswith('_rc') else ''}_{v[2:].replace('_rc', '')}" for v, o in W.columns]
    W = W.reset_index()
    old = pd.read_csv(MOD / "Output" / "rq3b_1" / "predictions.csv", parse_dates=["hk", "date"])
    h = pd.read_parquet(a.cache) if a.cache else R.build_hourly()[0]
    rows, boots = [], []
    for target in ("q99", "s300", "s1000"):
        for side in ("short", "long"):
            if target == "q99":
                base = old[old["side"] == side].copy()
                bl = ["clim_exp", "clim_roll", "persist_d1", "persist_h1", "cal_hist_d1"]
                mods = bl + ["lr_d1", "lr_h1", "gbm_d1", "gbm_h1"]
            else:
                base = fixed_baselines(h, side, float(target[1:]))
                base = base[base["hk"] >= R.TEST_START]
                bl = ["clim_exp", "clim_roll", "cal_hist_d1"]; mods = list(bl)
            lm = ["ladder_d1", "ladder_h1", "ladder_d1_rc", "ladder_h1_rc"]
            ww = W[W["side"] == side][["hk"] + [f"{m}_{target}" for m in lm]]
            ww.columns = ["hk"] + lm
            d = base.merge(ww, on="hk", how="inner")
            d = d[d["hk"] >= R.TEST_START]
            mods = mods + lm
            d = d[d[mods].notna().all(axis=1)]
            for per, dd in (("all", d), ("from_2023", d[d["date"] >= "2023-01-01"]), ("pre_cap", d[d["date"] < CAP]),
                            ("post_cap", d[d["date"] >= CAP]), *[(str(y), d[d["date"].dt.year == y]) for y in range(2021, 2027)]):
                if dd["y"].sum() < 5:
                    continue
                bb = min(bl, key=lambda m: ((dd[m] - dd["y"]) ** 2).mean())   # best baseline IN this period
                bref = ((dd[bb] - dd["y"]) ** 2).mean()
                for m in mods:
                    r = met(dd["y"].to_numpy(float), dd[m].to_numpy(float))
                    rows.append({"target": target, "side": side, "period": per, "model": m, "best_baseline": bb,
                                 "BSS": 1 - r["Brier"] / bref, **r})
                if per in ("all", "from_2023", "post_cap"):
                    for m in ("ladder_d1", "ladder_h1", "ladder_d1_rc", "ladder_h1_rc") + (("lr_h1",) if target == "q99" else ()):
                        lo, hi = boot_bss(dd, m, bb)
                        boots.append({"target": target, "side": side, "period": per, "model": m, "vs": bb, "lo": lo, "hi": hi})
    M = pd.DataFrame(rows); M.to_csv(out / "metrics.csv", index=False)
    Bt = pd.DataFrame(boots); Bt.to_csv(out / "bss_bootstrap.csv", index=False)
    with open(out / "report.txt", "w") as f:
        for (t, s, p), g in M[M["period"].isin(["all", "from_2023", "post_cap"])].groupby(["target", "side", "period"], sort=False):
            f.write(f"\n-- {t} {s} {p} (best baseline in period: {g['best_baseline'].iloc[0]})\n")
            f.write(g.set_index("model")[["n", "pos", "Brier", "BSS", "REL", "RES", "PR_AUC", "ROC_AUC", "top5_capture", "mean_pred"]]
                    .round(4).to_string() + "\n")
        f.write("\n-- bootstrap 95% CI of Brier skill vs best baseline (days)\n" + Bt.round(3).to_string() + "\n")
        f.write("\n-- Brier skill by year\n" + M[M["period"].str.isdigit()].pivot_table(index=["target", "side", "model"],
                columns="period", values="BSS").round(3).to_string() + "\n")
    print(open(out / "report.txt").read())


if __name__ == "__main__":
    main()
