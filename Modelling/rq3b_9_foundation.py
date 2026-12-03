"""RQ3b benchmark: pretrained foundation models vs the threshold ladder (1 h origin).

  tabpfn   TabPFN classifier (tabular in-context learning) on the h1 ex-ante features of rq3b_1.
           Per 6-month fold: context = all spike hours + a random sample of non-spike hours from the last
           --ctx-years years before the fold (minus embargo), capped at --ctx rows (TabPFN limit ~10k).
           Negative subsampling is undone with the prior-shift correction odds_true = odds_model * r.
  chronos  Chronos-2 zero-shot on the hourly spread series Y (asinh scale), with the Swiss DA price and calendar
           as known future covariates. Each test hour t gets its own context window ending at t-2 (imbalance
           prices are public 1 h after the hour; origin = t-1), prediction_length 2, quantiles of step 2.
           P(Y > u) is read off the predicted quantile function; above the top quantile an exponential tail
           is fitted to the 0.95 and 0.99 quantiles.

Both write Modelling/Output/rq3b_9/pred_<model>.parquet with the columns of rq3b_7 (hk, side, origin, p_q99, p_s300,
y_q99, y_s300, spread), so they evaluate against the same hours and baselines.

Weights download from HuggingFace on first use (needs internet). Setup, from Master_Thesis with .venv active:
    pip install "tabpfn>=2.1" "chronos-forecasting>=2.0" torch
    python Modelling/rq3b_9_foundation.py --model tabpfn  --device mps     # Apple GPU; use cpu if mps fails
    python Modelling/rq3b_9_foundation.py --model chronos --device mps
Smoke test first:  add --from 2025-01-01 --until 2025-02-01
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "Clean"))
OUT = HERE / "Output" / "rq3b_9"
CACHE = HERE / "Output" / "rq3b_cache" / "hourly.parquet"
EMBARGO = pd.Timedelta(days=2)
LAB = {"short": "spike_short_q990", "long": "spike_long_q010"}


def load():
    """Hourly table of rq3b_1 (built once and cached; ~5-10 min the first time)."""
    if CACHE.exists():
        return pd.read_parquet(CACHE), json.load(open(CACHE.with_name("feats.json")))
    import rq3b_1_riskmodel as R
    h, feats = R.build_hourly()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    h.to_parquet(CACHE); json.dump(feats, open(CACHE.with_name("feats.json"), "w"))
    return h, feats


def targets(h):
    da = h["ch_price_da_eur_mwh__fc_d1"].to_numpy(float)
    Y = {"short": h["tgt_price_short_eur_mwh"].to_numpy(float) - da,
         "long": da - h["tgt_price_long_eur_mwh"].to_numpy(float)}
    U = {"short": h["thr_short_q990"].to_numpy(float) - da, "long": da - h["thr_long_q010"].to_numpy(float)}
    return Y, U


def folds(start, until):
    s, out = pd.Timestamp("2021-01-01"), []
    while s < until:
        f1 = s + pd.DateOffset(months=6)
        if f1 > start:
            out.append((max(s, start), min(f1, until)))
        s = f1
    return out


# ------------------------------------------------------------------ TabPFN
def run_tabpfn(h, feats, a, hk, Y, U):
    from tabpfn import TabPFNClassifier
    cols = [c for c in feats["h1"] if c in h.columns] + ["thr_short_q990", "thr_long_q010"]
    cols = list(dict.fromkeys(cols))[:500]
    X = h[cols].to_numpy(np.float32)
    rng = np.random.default_rng(7); rows = []
    for side in a.sides:
        for tgt in ("q99", "s300"):
            y = h[LAB[side]].to_numpy(float) if tgt == "q99" else (Y[side] > 300).astype(float)
            ok_y = np.isfinite(Y[side])
            P = np.full(len(h), np.nan)
            for f0, f1 in folds(a.start, a.until):
                tr = ((hk < f0 - EMBARGO) & (hk >= f0 - pd.DateOffset(years=a.ctx_years))).to_numpy() & ok_y
                te = ((hk >= f0) & (hk < f1)).to_numpy()
                pos, neg = np.where(tr & (y == 1))[0], np.where(tr & (y == 0))[0]
                pos = pos if len(pos) <= a.ctx // 2 else rng.choice(pos, a.ctx // 2, replace=False)
                k = min(len(neg), a.ctx - len(pos)); r = k / max(len(neg), 1)
                rp = len(pos) / max((tr & (y == 1)).sum(), 1)
                idx = np.r_[pos, rng.choice(neg, k, replace=False)]
                m = TabPFNClassifier(device=a.device, ignore_pretraining_limits=True, random_state=7)
                m.fit(X[idx], y[idx].astype(int))
                p = np.concatenate([m.predict_proba(X[te][i:i + 2000])[:, 1] for i in range(0, te.sum(), 2000)])
                odds = p / np.clip(1 - p, 1e-6, None) * (r / max(rp, 1e-9))            # undo the sampling
                P[te] = np.clip(odds / (1 + odds), 1e-5, 1 - 1e-5)
                print(f"tabpfn {side} {tgt} {f0.date()}: ctx {len(idx)} (pos {len(pos)}), test {te.sum()}", flush=True)
            rows.append((side, tgt, P))
    return rows


# ------------------------------------------------------------------ Chronos-2
def p_exceed(qlev, qval, u):
    """P(Y > u) from quantiles (rows = hours). Linear in between, exponential tail above the top quantile."""
    qlev = np.asarray(qlev); out = np.empty(len(u))
    s = np.maximum((qval[:, -1] - qval[:, -2]) / np.log((1 - qlev[-2]) / (1 - qlev[-1])), 1e-3)
    for i in range(len(u)):
        q = np.maximum.accumulate(qval[i])
        if u[i] >= q[-1]:
            out[i] = (1 - qlev[-1]) * np.exp(-(u[i] - q[-1]) / s[i])
        elif u[i] <= q[0]:
            out[i] = 1 - qlev[0]
        else:
            out[i] = 1 - np.interp(u[i], q, qlev)
    return np.clip(out, 1e-5, 1 - 1e-5)


def run_chronos(h, feats, a, hk, Y, U):
    import torch
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=a.device, torch_dtype=torch.float32)
    QL = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    loc = hk.dt.tz_localize("UTC").dt.tz_convert("Europe/Zurich") if hk.dt.tz is None else hk.dt.tz_convert("Europe/Zurich")
    cov = pd.DataFrame({"da": np.arcsinh(h["ch_price_da_eur_mwh__fc_d1"].to_numpy(float) / 100),
                        "hs": np.sin(2 * np.pi * loc.dt.hour / 24), "hc": np.cos(2 * np.pi * loc.dt.hour / 24),
                        "wk": (loc.dt.weekday >= 5).astype(float)})
    full = pd.date_range(hk.min(), hk.max(), freq="h")
    pos = full.get_indexer(hk)
    rows = []
    for side in a.sides:
        y_full = pd.Series(np.arcsinh(Y[side] / 100), index=pos).reindex(range(len(full))).to_numpy()
        c_full = cov.set_index(pd.Index(pos)).reindex(range(len(full)))
        te_idx = np.where(((hk >= a.start) & (hk < a.until)).to_numpy())[0]
        P = {k: np.full(len(h), np.nan) for k in ("q99", "s300")}
        L = a.context
        for b0 in range(0, len(te_idx), a.batch):
            bi = te_idx[b0:b0 + a.batch]; ctx, fut = [], []
            for j in bi:
                t = pos[j]; e = t - 1                                   # context = hours t-1-L .. t-2
                s0 = max(e - L, 0)
                g = pd.DataFrame({"id": j, "timestamp": full[s0:e], "target": y_full[s0:e]})
                for c in cov.columns:
                    g[c] = c_full[c].to_numpy()[s0:e]
                ctx.append(g)
                f = pd.DataFrame({"id": j, "timestamp": full[e:t + 1]})
                for c in cov.columns:
                    f[c] = c_full[c].to_numpy()[e:t + 1]
                fut.append(f)
            pr = pipe.predict_df(pd.concat(ctx), future_df=pd.concat(fut), prediction_length=2, quantile_levels=QL,
                                 id_column="id", timestamp_column="timestamp", target="target")
            pr = pr.sort_values(["id", "timestamp"]).groupby("id").tail(1).set_index("id").loc[bi]
            qv = np.sinh(pr[[str(q) for q in QL]].to_numpy(float)) * 100           # back to EUR/MWh
            P["q99"][bi] = p_exceed(QL, qv, np.nan_to_num(U[side][bi], nan=1e9))
            P["s300"][bi] = p_exceed(QL, qv, np.full(len(bi), 300.0))
            print(f"chronos {side}: {b0 + len(bi):,}/{len(te_idx):,}", flush=True)
        rows += [(side, "q99", P["q99"]), (side, "s300", P["s300"])]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tabpfn", "chronos"], required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--from", dest="start", default="2021-01-01"); ap.add_argument("--until", default="2026-09-01")
    ap.add_argument("--sides", default="short,long")
    ap.add_argument("--ctx", type=int, default=10000); ap.add_argument("--ctx-years", type=float, default=2.0)
    ap.add_argument("--context", type=int, default=1024, help="chronos context length (hours)")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    a.start, a.until, a.sides = pd.Timestamp(a.start), pd.Timestamp(a.until), a.sides.split(",")
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    h, feats = load()
    hk = h["hk"].dt.tz_localize(None) if h["hk"].dt.tz is not None else h["hk"]
    Y, U = targets(h)
    res = (run_tabpfn if a.model == "tabpfn" else run_chronos)(h, feats, a, hk, Y, U)
    parts = []
    for side in a.sides:
        P = {tgt: p for s, tgt, p in res if s == side}
        m = np.isfinite(P["q99"])
        parts.append(pd.DataFrame({"hk": hk[m].to_numpy(), "side": side, "origin": "h1", "p_q99": P["q99"][m],
                                   "p_s300": P["s300"][m], "y_q99": h[LAB[side]].to_numpy()[m],
                                   "y_s300": (Y[side][m] > 300).astype(float), "spread": Y[side][m]}))
    D = pd.concat(parts, ignore_index=True)
    tag = "" if (a.start == pd.Timestamp("2021-01-01") and a.until == pd.Timestamp("2026-09-01")) else f"_{a.start:%Y%m%d}_{a.until:%Y%m%d}"
    D.to_parquet(OUT / f"pred_{a.model}{tag}.parquet")
    json.dump({k: str(v) for k, v in vars(a).items()} | {"runtime_s": round(time.time() - t0)},
              open(OUT / f"meta_{a.model}{tag}.json", "w"), indent=1)
    print(f"done: {len(D):,} rows, {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
