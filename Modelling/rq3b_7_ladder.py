"""RQ3b, alternative risk model: threshold-ladder distribution regression of the imbalance-price spread.

Why (diagnosis, 3 Dec 2026): the rolling-quantile spike label is mostly a function of LAST year's price
distribution (threshold 156 EUR/MWh in 2021 -> 10.9 % spike hours; 1,015 EUR/MWh in 2025 -> 0.5 %), so a
classifier trained on the 0/1 label learns year-to-year threshold drift and loses calibration whenever the
regime changes. Instead this script models the conditional distribution of the price itself and applies the
(ex-ante known) threshold afterwards:

    Y_short = max QH short price in the hour - Swiss DA price of the hour     (EUR/MWh)
    Y_long  = Swiss DA price - min QH long price in the hour
    spike   <=>  Y > u*,   u*_short = thr_short_q990 - DA,  u*_long = DA - thr_long_q010
    (identical to the thesis label in every hour, 2016-2026, checked)

One LightGBM per side, origin and fold estimates S(u | x) = P(Y > u | x) for any u: every training hour is
repeated over a ladder of spread levels u (fixed rungs + its own u*), with label 1{Y > u}, the rung asinh(u/100)
as a feature with a monotone (decreasing) constraint. All hours inform every threshold, so the rare top rung
borrows strength from the frequent lower rungs. Training rows are weighted by recency (half-life HL days).
The same model also gives P(spread > 300) and P(spread > 1000), threshold-free targets that are stable in
meaning across regimes.

Folds, embargo, origins, features and the test period are those of rq3b_1 (imported), so the predictions merge
row by row with Output/rq3b_1/predictions.csv.

Run from Master_Thesis:  python Modelling/rq3b_7_ladder.py [--hl 365] [--rounds 400] [--tag ""]
    (optionally per --origin / --side, then --merge to combine the part files)
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

HERE = Path(__file__).resolve().parent               # Modelling/
MOD = HERE
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(MOD)); sys.path.insert(0, str(MOD.parent / "Clean"))
import rq3b_1_riskmodel as R  # noqa: E402

RUNGS = np.array([0, 50, 100, 200, 300, 500, 800, 1200, 2000], dtype=float)
FIXED_EVAL = (300.0, 1000.0)
EMBARGO = R.EMBARGO


def log(s, fh):
    print(s, flush=True); fh.write(s + "\n"); fh.flush()


def ladder(X, y_spread, ustar, w, rng, n_fixed=5):
    """Stack rows over rungs: own u* (always) + n_fixed random fixed rungs."""
    n = len(X)
    picks = np.stack([rng.permutation(len(RUNGS))[:n_fixed] for _ in range(n)])
    u = np.concatenate([ustar[:, None], RUNGS[picks]], axis=1)          # n x (1+n_fixed)
    ok = np.isfinite(u)
    rows = np.repeat(np.arange(n), u.shape[1])[ok.ravel()]
    uu = u.ravel()[ok.ravel()]
    lab = (y_spread[rows] > uu).astype(np.float32)
    Xs = np.column_stack([X[rows], np.arcsinh(uu / 100.0).astype(np.float32)])
    return Xs, lab, w[rows]


def add_spreadhist(h, Y, feats, pub_lag_h=1):
    """Share of hours with spread > 100 / 300 / 1000 EUR/MWh among the 24 latest PUBLISHED hours at the d1 origin
    (D-1 18:00 local) and the 4 latest published hours at the h1 origin (hour start - 1 h). Imbalance prices are
    public 1 h after the quarter-hour (thesis availability rule, ENTSO-E 17.1.G), so a window ending at the origin
    is shifted back by pub_lag_h hours."""
    idx = pd.DatetimeIndex(h["hk"])
    full = pd.date_range(idx.min(), idx.max(), freq="h", tz=idx.tz)
    pos = full.get_indexer(idx)
    loc = idx.tz_convert("Europe/Zurich").tz_localize(None) if idx.tz is not None else idx
    o = (loc.normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=18))
    o = o.tz_localize("Europe/Zurich", ambiguous="NaT", nonexistent="shift_forward")
    o = o.tz_convert(idx.tz) if idx.tz is not None else o.tz_convert("UTC").tz_localize(None)
    o_pos = full.get_indexer(o.floor("h"), method="pad")            # index of the hour starting at the origin
    for thr in (100, 300, 1000):
        for side in ("short", "long"):
            fl = pd.Series((np.nan_to_num(Y[side], nan=-1e9) > thr).astype(float), index=idx).reindex(full).fillna(0.0)
            cs = np.r_[0.0, fl.cumsum().to_numpy()]
            b = np.clip(o_pos - pub_lag_h, 0, None); a = np.clip(b - 24, 0, None)      # hours a .. b-1
            c24 = f"sprhist_{side}_{thr}__lb24h_d1"
            h[c24] = ((cs[b] - cs[a]) / np.maximum(b - a, 1)).astype(np.float32)
            b4 = np.clip(pos - 1 - pub_lag_h, 0, None); a4 = np.clip(b4 - 4, 0, None)  # origin = pos - 1
            c4 = f"sprhist_{side}_{thr}__lb4h_h1"
            h[c4] = ((cs[b4] - cs[a4]) / np.maximum(b4 - a4, 1)).astype(np.float32)
            feats["d1"].append(c24); feats["h1"] += [c24, c4]


def add_extra(h, feats):
    """Features the rq3b_1 logistic model uses but the tree feature list lacked, plus ramps of the DA price and of
    the scheduled exchanges (hour-to-hour schedule changes create deterministic imbalances). All are DA results or
    calendar, public by D-1 12:00, so known at both origins."""
    add = ["da_ch_rel30", "da_de_lu_minus_ch", "da_fr_minus_ch", "da_it_nord_minus_ch", "da_at_minus_ch",
           "cal_school_holiday_share"]
    hk = pd.DatetimeIndex(h["hk"])
    full = pd.date_range(hk.min(), hk.max(), freq="h", tz=hk.tz)
    def ramp(c):
        s = pd.Series(h[c].to_numpy(float), index=hk).reindex(full)
        r = (s - s.shift(1)).reindex(hk).to_numpy(np.float32)
        return r
    for c in ("ch_price_da_eur_mwh__fc_d1", "ch_de_sched_da_mw__fc_d1", "ch_fr_sched_da_mw__fc_d1",
              "ch_it_nord_sched_da_mw__fc_d1", "ch_at_sched_da_mw__fc_d1"):
        if c in h:
            h[c + "_ramp"] = ramp(c); add.append(c + "_ramp")
    sched = [c for c in ("ch_de_sched_da_mw__fc_d1_ramp", "ch_fr_sched_da_mw__fc_d1_ramp",
                         "ch_it_nord_sched_da_mw__fc_d1_ramp", "ch_at_sched_da_mw__fc_d1_ramp") if c in h]
    if sched:
        h["sched_net_ramp_abs"] = np.abs(h[sched].sum(axis=1, min_count=1)).astype(np.float32); add.append("sched_net_ramp_abs")
    add = [c for c in add if c in h.columns]
    for o in ("d1", "h1"):
        feats[o] += [c for c in add if c not in feats[o]]


def predict_at(m, X, u):
    return np.clip(m.predict(np.column_stack([X, np.arcsinh(u / 100.0).astype(np.float32)])), 1e-5, 1 - 1e-5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hl", type=float, default=365.0, help="recency half-life in days (0 = no weighting)")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--cache", default="", help="parquet with R.build_hourly() output (speed-up)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--origin", choices=["d1", "h1", "both"], default="both")
    ap.add_argument("--side", choices=["short", "long", "both"], default="both")
    ap.add_argument("--test-start", default="2021-01-01", help="first fold; 2020-07-01 gives the 6 months of out-of-sample"
                    " predictions that the rolling recalibration in rq3b_7_eval.py needs before 2021")
    ap.add_argument("--folds", default=":", help="python slice of the fold list, e.g. 0:6 (to split long runs)")
    ap.add_argument("--extra", action="store_true", help="add DA-relative, neighbour-spread, school-holiday and"
                    " DA/schedule ramp features (all known at both origins)")
    ap.add_argument("--hp", default="base", choices=["base", "deep"], help="LightGBM capacity variant")
    ap.add_argument("--no-spreadhist", action="store_true", help="omit the spread-exceedance history features")
    ap.add_argument("--merge", action="store_true", help="only combine the part files written by earlier runs")
    a = ap.parse_args()
    out = HERE / "Output" / ("rq3b_7" + a.tag); out.mkdir(parents=True, exist_ok=True)
    if a.merge:
        D = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("part_*.parquet"))], ignore_index=True)
        D.to_parquet(out / "predictions.parquet"); print(f"merged {len(D):,} rows"); return
    fh = open(out / "run.log", "a")
    t0 = time.time()
    if a.cache:
        h = pd.read_parquet(a.cache); feats = json.load(open(Path(a.cache).with_name("feats.json")))
    else:
        h, feats = R.build_hourly()
    hk = h["hk"].dt.tz_localize(None) if h["hk"].dt.tz is not None else h["hk"]
    da = h["ch_price_da_eur_mwh__fc_d1"].to_numpy(float)
    Y = {"short": h["tgt_price_short_eur_mwh"].to_numpy(float) - da,
         "long": da - h["tgt_price_long_eur_mwh"].to_numpy(float)}
    U = {"short": h["thr_short_q990"].to_numpy(float) - da, "long": da - h["thr_long_q010"].to_numpy(float)}
    LAB = {"short": "spike_short_q990", "long": "spike_long_q010"}
    if not a.no_spreadhist:
        add_spreadhist(h, Y, feats)
    if a.extra:
        add_extra(h, feats)
    folds, s = [], pd.Timestamp(a.test_start)
    end = hk.max()
    while s <= end:
        folds.append((s, s + pd.DateOffset(months=6))); s = s + pd.DateOffset(months=6)
    lo, hi = (int(x) if x else None for x in a.folds.split(":"))
    folds = folds[lo:hi]
    rng = np.random.default_rng(7)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.5,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, num_threads=4, verbose=-1, seed=7)
    if a.hp == "deep":
        params.update(learning_rate=0.03, num_leaves=63, min_data_in_leaf=100)
    rows = []
    for origin in (("d1", "h1") if a.origin == "both" else (a.origin,)):
        cols = [c for c in feats[origin] if c in h.columns] + ["thr_short_q990", "thr_long_q010"]
        cols = list(dict.fromkeys(cols))
        X = h[cols].to_numpy(np.float32)
        mono = [0] * len(cols) + [-1]
        for side in (("short", "long") if a.side == "both" else (a.side,)):
            P = {k: np.full(len(h), np.nan) for k in ("q99", "s300", "s1000")}
            for f0, f1 in folds:
                tr = ((hk < f0 - EMBARGO) & np.isfinite(Y[side]) & np.isfinite(U[side])).to_numpy()
                te = ((hk >= f0) & (hk < f1)).to_numpy()
                if te.sum() == 0:
                    continue
                age = (f0 - hk[tr]).dt.days.to_numpy(float)
                w = np.power(0.5, age / a.hl) if a.hl > 0 else np.ones(tr.sum())
                Xs, lab, ws = ladder(X[tr], Y[side][tr], U[side][tr], w.astype(np.float32), rng)
                ds = lgb.Dataset(Xs, label=lab, weight=ws, params={"monotone_constraints": mono}, free_raw_data=True)
                m = lgb.train({**params, "monotone_constraints": mono}, ds, num_boost_round=a.rounds)
                del Xs, ds
                Xt = X[te]
                P["q99"][te] = predict_at(m, Xt, np.nan_to_num(U[side][te], nan=1e9))
                for k, u in (("s300", 300.0), ("s1000", 1000.0)):
                    P[k][te] = predict_at(m, Xt, np.full(te.sum(), u))
                log(f"{origin} {side} fold {f0.date()}: train {tr.sum():,} h, ladder rows {len(lab):,} "
                    f"(pos share {lab.mean():.3f}), test {te.sum():,}  [{time.time()-t0:.0f}s]", fh)
            m_te = np.isfinite(P["q99"]) | np.isfinite(P["s300"])
            rows.append(pd.DataFrame({"hk": hk[m_te].to_numpy(), "side": side, "origin": origin,
                                      "p_q99": P["q99"][m_te], "p_s300": P["s300"][m_te], "p_s1000": P["s1000"][m_te],
                                      "y_q99": h[LAB[side]].to_numpy()[m_te],
                                      "y_s300": (Y[side][m_te] > 300).astype(float),
                                      "y_s1000": (Y[side][m_te] > 1000).astype(float),
                                      "spread": Y[side][m_te]}))
    D = pd.concat(rows, ignore_index=True)
    D.to_parquet(out / f"part_{a.origin}_{a.side}_{a.folds.replace(':', '-')}.parquet")
    json.dump(vars(a) | {"rungs": RUNGS.tolist(), "params": params, "runtime_s": round(time.time() - t0)},
              open(out / "run_meta.json", "w"), indent=1)
    log(f"done, {len(D):,} prediction rows, {time.time()-t0:.0f}s", fh)


if __name__ == "__main__":
    main()
