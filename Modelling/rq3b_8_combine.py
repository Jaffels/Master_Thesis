"""RQ3b: combination and recalibration variants on top of rq3b_7 (v3) and rq3b_1 predictions.

Selection protocol (decided before looking at the results): variants are compared on the VALIDATION period
2021-01-01..2022-12-31 only; the variant with the best mean Brier skill over both sides on validation is the
selected one, and 2023-01-01..2026-08-31 is the held-out test. Every map is fitted on past outcomes only:
refit on days D-1-window .. D-2 (D-1 is incomplete at the d1 origin).

Run: python Modelling/rq3b_8_combine.py [--ladder-tag _v3] [--target q99]
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent               # Modelling/
MOD = HERE
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(MOD)); sys.path.insert(0, str(MOD.parent / "Clean"))
import rq3b_1_riskmodel as R  # noqa: E402

VAL = (pd.Timestamp("2021-01-01"), pd.Timestamp("2023-01-01"))
TEST0 = pd.Timestamp("2023-01-01")
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
sg = lambda z: 1 / (1 + np.exp(-z))


def rolling_fit(d, cols, window=180, lam=0.1, min_pos=10, every=1, intercept_only=False, fallback=None):
    """Logistic map from the logits of `cols` to y, refitted every `every` days on days D-1-window..D-2."""
    loc = d["date"].to_numpy("datetime64[D]")
    days = np.unique(loc); di = np.searchsorted(days, loc)
    starts = np.searchsorted(di, np.arange(len(days))); ends = np.r_[starts[1:], len(di)]
    Z = np.column_stack([lg(d[c].to_numpy(float)) for c in cols])
    y = d["y"].to_numpy(float)
    out = d[fallback].to_numpy(float).copy() if fallback else sg(Z.mean(1))
    beta = None; mu = sd = None
    for k in range(len(days)):
        if k % every == 0:
            a = np.searchsorted(days, days[k] - np.timedelta64(window + 1, "D")); b = k - 1
            beta = None
            if b > a:
                i0, i1 = starts[a], starts[b]
                ok = np.isfinite(Z[i0:i1]).all(1) & np.isfinite(y[i0:i1])
                if y[i0:i1][ok].sum() >= min_pos:
                    Zc, yc = Z[i0:i1][ok], y[i0:i1][ok]
                    if intercept_only:
                        off = Zc[:, 0]
                        b0 = 0.0
                        for _ in range(30):                     # Newton on the intercept with offset
                            p = sg(off + b0); g = (yc - p).sum(); hss = (p * (1 - p)).sum() + 1e-9
                            b0 += g / hss
                        beta = ("int", b0)
                    else:
                        mu, sd = Zc.mean(0), Zc.std(0) + 1e-9
                        bb, _ = R.fit_logit((Zc - mu) / sd, yc, lam)
                        beta = ("full", bb, mu, sd)
        if beta is None:
            continue
        sl = slice(starts[k], ends[k])
        if beta[0] == "int":
            out[sl] = sg(Z[sl, 0] + beta[1])
        else:
            out[sl] = R.predict(beta[1], (Z[sl] - beta[2]) / beta[3])
    return np.clip(out, 1e-5, 1 - 1e-5)


def load(ladder_tag, target, side):
    D = pd.read_parquet(HERE / "Output" / f"rq3b_7{ladder_tag}" / "predictions.parquet")
    D = D[D["side"] == side]
    W = D.pivot_table(index="hk", columns="origin", values=f"p_{target}")
    W.columns = [f"ladder_{c}" for c in W.columns]
    y = D[D["origin"] == "h1"].set_index("hk")[f"y_{target}"]
    W["y"] = y
    W = W.reset_index()
    W["hk"] = pd.to_datetime(W["hk"])
    W["date"] = W["hk"].dt.tz_localize("UTC").dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.normalize()
    if target == "q99":
        old = pd.read_csv(MOD / "Output" / "rq3b_1" / "predictions.csv", parse_dates=["hk"])
        old = old[old["side"] == side][["hk", "clim_roll", "clim_exp", "persist_d1", "persist_h1", "cal_hist_d1", "lr_d1", "lr_h1"]]
        W = W.merge(old, on="hk", how="left")
    return W.sort_values("hk").reset_index(drop=True)


def variants(W, o):
    L, V = f"ladder_{o}", {}
    V["ladder_raw"] = W[L].to_numpy()
    V["rc180"] = rolling_fit(W, [L], 180, fallback=L)
    V["rc90"] = rolling_fit(W, [L], 90, fallback=L)
    V["rc365"] = rolling_fit(W, [L], 365, fallback=L)
    V["int180"] = rolling_fit(W, [L], 180, intercept_only=True, fallback=L)
    V["int90"] = rolling_fit(W, [L], 90, intercept_only=True, fallback=L)
    W["_rc180"] = V["rc180"]
    V["avg_raw_rc180"] = sg((lg(V["ladder_raw"]) + lg(V["rc180"])) / 2)
    if "lr_h1" in W:
        lr = f"lr_{o}"
        m = W[lr].notna().to_numpy()
        a = V["rc180"].copy(); a[m] = sg((lg(V["rc180"][m]) + lg(W.loc[m, lr].to_numpy())) / 2)
        V["avg_rc180_lr"] = a
        Wm = W.copy()
        for c in ("clim_roll", "cal_hist_d1", f"persist_{o}", lr):
            Wm[c] = Wm[c].fillna(Wm[L])                 # 2020H2 has no rq3b_1 predictions: neutral filler
        V["stack365"] = rolling_fit(Wm, [L, lr, "cal_hist_d1", "clim_roll", f"persist_{o}"], 365, lam=1.0, min_pos=20,
                                    every=7, fallback="_rc180")
        V["stack365_small"] = rolling_fit(Wm, [L, "clim_roll", f"persist_{o}"], 365, lam=1.0, min_pos=20, every=7,
                                          fallback="_rc180")
    return V


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ladder-tag", default="_v3"); ap.add_argument("--target", default="q99")
    ap.add_argument("--origins", default="h1,d1")
    a = ap.parse_args()
    out = HERE / "Output" / f"rq3b_8{a.ladder_tag}"; out.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    for side in ("short", "long"):
        W = load(a.ladder_tag, a.target, side)
        for o in a.origins.split(","):
            V = variants(W, o)
            ev = W[W["hk"] >= R.TEST_START].copy()
            for k, v in V.items():
                ev[k] = v[(W["hk"] >= R.TEST_START).to_numpy()]
            bl = [c for c in ("clim_exp", "clim_roll", "persist_d1", "persist_h1", "cal_hist_d1") if c in ev]
            for per, msk in (("val_2021_22", (ev["date"] >= VAL[0]) & (ev["date"] < VAL[1])), ("test_2023_26", ev["date"] >= TEST0),
                             ("post_cap", ev["date"] >= pd.Timestamp("2025-03-03"))):
                dd = ev[msk & ev[bl].notna().all(1)] if bl else ev[msk]
                y = dd["y"].to_numpy(float)
                ref = min(((dd[b] - y) ** 2).mean() for b in bl) if bl else np.nan
                for k in list(V) + ([f"lr_{o}"] if f"lr_{o}" in dd else []):
                    p = dd[k].to_numpy(float); br = ((p - y) ** 2).mean()
                    rows.append({"side": side, "origin": o, "period": per, "variant": k, "Brier": br, "BSS": 1 - br / ref,
                                 "PR_AUC": R.avg_precision(y, p), "n": len(y), "pos": int(y.sum())})
            keep = ev[["hk", "date", "y"]].copy(); keep["side"], keep["origin"] = side, o
            for k in V: keep[k] = ev[k].to_numpy()
            preds.append(keep)
    M = pd.DataFrame(rows); M.to_csv(out / f"metrics_{a.target}.csv", index=False)
    pd.concat(preds).to_parquet(out / f"predictions_{a.target}.parquet")
    P = M.pivot_table(index=["origin", "variant"], columns=["period", "side"], values="BSS").round(3)
    P[("val_2021_22", "mean")] = P["val_2021_22"].mean(1).round(3)
    print(P.sort_values(("val_2021_22", "mean"), ascending=False).to_string())


if __name__ == "__main__":
    main()
