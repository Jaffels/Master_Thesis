# %% [markdown]
# # rq3b_15a: TFT + LightGBM on a fresh 2026 holdout (exploratory)
#
# Same code as `rq3b_13_tft` with three changes: folds 1 Jan 2025 -> 31 Aug 2026 (2025 only serves as burn-in
# for the daily ewp30 recalibration; the holdout is Jan-Aug 2026, never looked at before), EPEX features
# incl. 2026 (`rq3_epex_2026.parquet`), continuous-intraday features dropped (no 2026 data). Main model only,
# pretraining reused from `rq3b_13`. Outputs: `Modelling/Output/rq3b_15a_h26_tft`.

# %% Setup: Drive, paths, device
import os, sys, json, math, time, re, warnings
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
if IN_COLAB:
    if not Path("/content/drive/MyDrive").exists():      # the driver notebook mounts Drive once
        from google.colab import drive
        drive.mount("/content/drive")
    DRIVE_ROOT = Path("/content/drive/MyDrive/Master_Thesis")
    DATA_DIR = DRIVE_ROOT / "Data"
    JC_DATA = DATA_DIR                                # rq3_epex_2026.parquet + dictionary sit with the views
    OUT_DIR = DRIVE_ROOT / "Output" / "rq3b_15a_h26_tft"
    PRETRAIN_SRC = DRIVE_ROOT / "Output" / "rq3b_13_tft"
else:  # local run from Master_Thesis/Modelling (or override with environment variables)
    REPO = Path(os.environ.get("THESIS_REPO", Path.cwd().parent if Path.cwd().name == "Modelling" else Path.cwd()))
    DATA_DIR = Path(os.environ.get("TFT_DATA_DIR", REPO / "Clean" / "Data" / "views"))
    JC_DATA = Path(os.environ.get("JC_DATA", DATA_DIR))
    OUT_DIR = Path(os.environ.get("JC_OUT", REPO / "Modelling" / "Output")) / "rq3b_15a_h26_tft"
    PRETRAIN_SRC = Path(os.environ.get("TFT_OUT_DIR", REPO / "Modelling" / "Output" / "rq3b_13_tft"))
ENTSOE_FILE = DATA_DIR / "imbalance_volumes_long.parquet"
if not ENTSOE_FILE.exists():  # local repo layout
    alt = DATA_DIR.parent / "external" / "entsoe_imbalance_volumes" / "imbalance_volumes_long.parquet"
    ENTSOE_FILE = alt if alt.exists() else ENTSOE_FILE
OUT_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")
print("data:", DATA_DIR, "| out:", OUT_DIR)

# %% Configuration
CFG = dict(
    origin="h1",                       # h1 (1 h before the hour) | d1 (D-1 18:00 local)
    q_target=0.01,                     # CH target: below q01 / above q99
    q_pretrain=0.05,                   # pretraining target: below q05 / above q95
    ch_train_from="2019-04-18",        # EPEX window start (first CH intraday auction)
    test_start="2025-01-01",           # rq3b_15: 2025 = burn-in for ewp30, evaluation on 2026
    test_end="2026-09-01",             # exclusive; Swiss data end 31 Aug 2026
    epex_file="rq3_epex_2026.parquet",  # rq3b_15: EPEX features incl. 2026
    drop_prefix=["ch_idc_"],           # continuous intraday: no 2026 data -> dropped in every fold
    cap_date="2025-03-03",             # Swiss imbalance price cap (period split only)
    refit_months=6,
    embargo_days=2,
    calib_months=6,
    seq_len=96,                        # encoder length in QH (24 h)
    pub_lag_min=60,                    # publication lag of the volume series
    thr_window_days=365,
    thr_delay_days=2,
    areas=["CH", "AT", "BE", "FR", "NL", "IT", "DE"],   # IT and DE are spliced series, see composite()
    use_pretrain=True,
    d_model=64, heads=4, dropout=0.15,
    batch=1024, lr=1e-3, wd=1e-4,
    pre_epochs=8, ft_epochs=30, patience=4,
    refine_epochs=3, refine_lr=2e-4, refine_pos_share=0.3,
    focal_gamma=2.0, evt_weight=0.1,
    seeds=[0, 1, 2],                   # probabilities are averaged over seeds (ensemble)
    bootstrap=1000,
    variants=["full"],                 # rq3b_15: main model only
    lgbm=True,                         # LightGBM benchmark on the same target, folds, features and calibration
    ewp_halflife_days=30,              # forgetting-factor Platt (as ewp30 in the v5 price ladder)
    smoke=False,                       # True: 2 folds, 1 epoch, 1 seed (quick end-to-end check)
)
if CFG["smoke"]:
    CFG.update(pre_epochs=1, ft_epochs=1, refine_epochs=1, seeds=[0], bootstrap=100)
json.dump(CFG, open(OUT_DIR / "config.json", "w"), indent=2)
TZ = "Europe/Zurich"
EMB = pd.Timedelta(days=CFG["embargo_days"])
SIDES = ["short", "long"]
torch.backends.cudnn.benchmark = True

# %% Helpers: thresholds, flags, calendar, publication-lag index
def daily_thresholds(ts: pd.DatetimeIndex, x: np.ndarray, qs, window_days=365, delay_days=2, min_frac=0.25):
    """Past-only rolling quantiles on a regular 15-min grid. Threshold for UTC day D uses the values in
    [D - delay - window, D - delay). Returns {q: per-QH threshold array} (NaN while the window is too short)."""
    days = ts.floor("D")
    uday = days.unique()
    pos = np.searchsorted(ts.values, uday.values)            # first QH of each day
    out = {q: np.full(len(uday), np.nan) for q in qs}
    w = window_days * 96
    for i, d in enumerate(uday):
        end = np.searchsorted(ts.values, (d - pd.Timedelta(days=delay_days)).to_datetime64())
        start = max(0, end - w)
        seg = x[start:end]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= min_frac * w:
            v = np.quantile(seg, qs)
            for q, vq in zip(qs, v):
                out[q][i] = vq
    day_idx = np.searchsorted(uday.values, days.values)
    return {q: out[q][day_idx] for q in qs}


def calendar_features(hk_utc: pd.Series) -> np.ndarray:
    idx = pd.DatetimeIndex(hk_utc)
    loc = (idx.tz_localize("UTC") if idx.tz is None else idx).tz_convert(TZ)
    hr = loc.hour.values.astype(float)
    doy = loc.dayofyear.values.astype(float)
    dow = loc.dayofweek.values
    cols = [np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
            np.sin(4 * np.pi * hr / 24), np.cos(4 * np.pi * hr / 24),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            (dow >= 5).astype(float)]
    cols += [(dow == d).astype(float) for d in range(6)]
    return np.stack(cols, 1).astype(np.float32)


def origin_times(hk_utc: pd.Series, origin: str) -> pd.DatetimeIndex:
    hk = pd.DatetimeIndex(hk_utc)
    if origin == "h1":
        return hk - pd.Timedelta(hours=1)
    loc = hk.tz_convert(TZ).tz_localize(None).normalize() - pd.Timedelta(days=1) + pd.Timedelta(hours=18)
    return loc.tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")


def last_published_index(grid: pd.DatetimeIndex, t0: pd.DatetimeIndex, lag_min: int) -> np.ndarray:
    """Index (in the 15-min grid) of the newest QH whose END is <= t0 - lag."""
    last_start = t0 - pd.Timedelta(minutes=lag_min) - pd.Timedelta(minutes=15)
    return np.searchsorted(grid.values, last_start.values, side="right") - 1


def build_series(ts: pd.DatetimeIndex, vol: np.ndarray, short_is_low: bool, q_target: float, q_pre: float, cfg):
    """Regular 15-min grid -> encoder features and per-QH flags for one area."""
    qs = [q_target, 1 - q_target, q_pre, 1 - q_pre]
    thr = daily_thresholds(ts, vol, qs, cfg["thr_window_days"], cfg["thr_delay_days"])
    med = np.nanmedian(vol)
    iqr = np.nanpercentile(vol, 75) - np.nanpercentile(vol, 25)
    scale = iqr / 1.349 if iqr > 0 else np.nanstd(vol)
    lo_t, hi_t, lo_p, hi_p = (thr[q] for q in qs)
    flag = lambda m: np.where(np.isnan(vol) | np.isnan(m[1]), np.nan, m[0]).astype(np.float32)
    f_lo_t = flag(((vol < lo_t).astype(float), lo_t))
    f_hi_t = flag(((vol > hi_t).astype(float), hi_t))
    f_lo_p = flag(((vol < lo_p).astype(float), lo_p))
    f_hi_p = flag(((vol > hi_p).astype(float), hi_p))
    z = (vol - med) / scale
    seq = np.stack([z, np.abs(z), f_lo_t, f_hi_t, f_lo_p, f_hi_p, np.isnan(vol).astype(float)], 1).astype(np.float32)
    seq = np.where(np.isnan(seq), 0.0, seq).astype(np.float32)       # missing -> 0, mask in last column
    # side order in the model is (short, long)
    if short_is_low:
        side_t = dict(short=(f_lo_t, lo_t, -1), long=(f_hi_t, hi_t, 1))
        side_p = dict(short=(f_lo_p, lo_p, -1), long=(f_hi_p, hi_p, 1))
    else:
        side_t = dict(short=(f_hi_t, hi_t, 1), long=(f_lo_t, lo_t, -1))
        side_p = dict(short=(f_hi_p, hi_p, 1), long=(f_lo_p, lo_p, -1))
    return dict(ts=ts, vol=vol, seq=seq, scale=scale, side_t=side_t, side_p=side_p)


def hourly_targets(S: dict, which: str):
    """Hour-level labels (any QH beyond the threshold) and GPD excess (in robust-scale units).
    Only hours with 4 non-missing QH get a label."""
    ts, vol = S["ts"], S["vol"]
    hk = ts.floor("h")
    df = pd.DataFrame({"hk": hk, "vol": vol})
    sides = S["side_t"] if which == "target" else S["side_p"]
    for s in SIDES:
        f, thr, sgn = sides[s]
        df[f"f_{s}"] = f
        df[f"e_{s}"] = np.where(f == 1, sgn * (vol - thr) / S["scale"], 0.0)
    g = df.groupby("hk")
    agg = g.agg(n=("vol", "count"), **{f"y_{s}": (f"f_{s}", "max") for s in SIDES},
                **{f"e_{s}": (f"e_{s}", "max") for s in SIDES},
                **{f"fn_{s}": (f"f_{s}", "count") for s in SIDES})
    for s in SIDES:
        agg.loc[(agg["n"] < 4) | (agg[f"fn_{s}"] < 4), f"y_{s}"] = np.nan
    return agg.reset_index()[["hk"] + [f"y_{s}" for s in SIDES] + [f"e_{s}" for s in SIDES]]

# %% Load the Swiss view + EPEX features
t_load = time.time()
dct = pd.read_csv(DATA_DIR / "_rq3_dictionary.csv")
edct = pd.read_csv(JC_DATA / "_rq3_epex_dictionary_2026.csv")
q = pd.read_parquet(DATA_DIR / "rq3_15min.parquet")
ep = pd.read_parquet(JC_DATA / CFG["epex_file"])               # EPEX incl. 2026 (supervisor licence)
q["ts_utc"] = pd.to_datetime(q["ts_utc"], utc=True)
ep["ts_utc"] = pd.to_datetime(ep["ts_utc"], utc=True)
ep = ep.drop(columns=[c for c in ep.columns if c in q.columns and c != "ts_utc"])
n0 = len(q)
q = q.merge(ep, on="ts_utc", how="left", validate="one_to_one")
assert len(q) == n0
q = q.sort_values("ts_utc").reset_index(drop=True)

ROLES = {"calendar", "regime", "forecast", "lookback", "lag", "outage_exante", "nowcast"}
orig_ok = {"d1": {"", "d1"}, "h1": {"", "d1", "h1"}}[CFG["origin"]]
dct["origin"] = dct["origin"].fillna("")
base_feats = [c for c, r, o in zip(dct["column"], dct["role"], dct["origin"])
              if r in ROLES and o in orig_ok and c in q.columns and c != "cal_year"]
SPARSE_D1 = {"ch_idc_vwap_pre_eur_mwh__fc_d1", "ch_idc_spread_pre_da_eur_mwh__fc_d1",
             "ch_idc_vol_pre_mwh__fc_d1", "ch_idc_ntrades_pre_n__fc_d1"}
eorig = {"d1": {"d1"}, "h1": {"d1", "h1"}}[CFG["origin"]]
epex_feats = [c for c, r, o in zip(edct["column"], edct["role"], edct["origin"].fillna(""))
              if r in {"forecast", "lookback", "lag", "nowcast"} and o in eorig and c in q.columns and c not in SPARSE_D1
              and not any(c.startswith(p) for p in CFG["drop_prefix"])]   # no continuous-intraday data for 2026
print(f"view: {len(q):,} QH, {q.ts_utc.min()} -> {q.ts_utc.max()} | base features {len(base_feats)}, EPEX features {len(epex_feats)}")

# derived features (as rq3b_1): DA price vs trailing 30 d, neighbour DA spreads; regimes -> numeric
REGIME_MAP = {"mixed": 0, "hourly_dominant": 1, "qh": 2, "dual": 0, "single": 1}
ch = q["ch_price_da_eur_mwh__fc_d1"]
q["da_ch_rel30"] = ch - ch.rolling(96 * 30, min_periods=96 * 7).mean()
derived = ["da_ch_rel30"]
for z in ("de_lu", "fr", "it_nord", "at"):
    c = f"{z}_price_da_eur_mwh__fc_d1"
    if c in q:
        q[f"da_{z}_minus_ch"] = q[c] - ch
        derived.append(f"da_{z}_minus_ch")
for c in ("regime_imb_resolution", "regime_imb_pricing"):
    if c in q:
        q[c] = q[c].astype(str).map(REGIME_MAP).astype("float32")
COV = list(dict.fromkeys(base_feats + epex_feats + derived))
COV = [c for c in COV if pd.api.types.is_numeric_dtype(q[c])]

# hourly covariates: origin features at the first QH, day-ahead forecasts averaged over the 4 QH
q["hk"] = q["ts_utc"].dt.floor("h")
mean_cols = [c for c in COV if c.endswith("__fc_d1") or c.startswith("da_")]
agg = {c: "first" for c in COV}
agg.update({c: "mean" for c in mean_cols})
g = q.groupby("hk")
H = g.agg(agg)
H["nqh"] = g.size()
H = H[H["nqh"] == 4].drop(columns="nqh").reset_index()
print(f"hourly rows: {len(H):,} | covariates: {len(COV)} | load {time.time() - t_load:.0f}s")
q = q[["ts_utc", "tgt_imb_vol_mwh", "tgt_price_short_eur_mwh"]]   # free memory: the hourly table has the features
del ep, g

# %% Swiss volume series, sign convention, targets
grid = pd.date_range(q.ts_utc.min(), q.ts_utc.max(), freq="15min", tz="UTC")
vol_ch = q.set_index("ts_utc")["tgt_imb_vol_mwh"].reindex(grid).to_numpy(float)
ps = q.set_index("ts_utc")["tgt_price_short_eur_mwh"].reindex(grid)
c_sign = pd.Series(vol_ch, index=grid).corr(ps)
SHORT_IS_LOW = bool(c_sign < 0)
print(f"corr(volume, short imbalance price) = {c_sign:+.3f} -> system short = {'NEGATIVE' if SHORT_IS_LOW else 'POSITIVE'} volume")

q_pre = CFG["q_pretrain"]
S_ch = build_series(grid, vol_ch, SHORT_IS_LOW, CFG["q_target"], q_pre, CFG)
Y_ch = hourly_targets(S_ch, "target")
H = H.merge(Y_ch, on="hk", how="inner")
H["date"] = H["hk"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
t0 = origin_times(H["hk"], CFG["origin"])
H["end_idx"] = last_published_index(grid, t0, CFG["pub_lag_min"])
H = H[(H["end_idx"] >= CFG["seq_len"] - 1) & t0.notna()].reset_index(drop=True)
for s in SIDES:
    print(f"CH {s}: event rate {np.nanmean(H[f'y_{s}']):.4f} ({int(np.nansum(H[f'y_{s}'])):,} hours)")

# persistence inputs from the published flags (share of target-threshold exceedances in the last 16 / 96 QH)
def published_share(S, end_idx, side, n):
    f = S["side_t"][side][0]
    f0 = np.where(np.isnan(f), 0, f)
    cs = np.r_[0.0, np.cumsum(f0)]
    a = np.clip(end_idx + 1 - n, 0, None)
    return (cs[end_idx + 1] - cs[a]) / np.maximum(end_idx + 1 - a, 1)

for s in SIDES:
    for n in (16, 96):
        H[f"pers_{s}_{n}"] = published_share(S_ch, H["end_idx"].to_numpy(), s, n)
        COV.append(f"pers_{s}_{n}")
H["daytype"] = np.where(H["hk"].dt.tz_convert(TZ).dt.dayofweek == 6, 2,
                        np.where(H["hk"].dt.tz_convert(TZ).dt.dayofweek == 5, 1, 0))
if "cal_holiday" in H:
    H.loc[H["cal_holiday"] == 1, "daytype"] = 2
H["cell"] = H["hk"].dt.tz_convert(TZ).dt.hour * 3 + H["daytype"]
CAL_CH = calendar_features(H["hk"])

# %% Pooled pretraining data (ENTSO-E 17.1.H)
def entsoe_net(long: pd.DataFrame) -> pd.DataFrame:
    """Signed net imbalance per area from the long ENTSO-E table. One variable -> used as is;
    a long/short (surplus/deficit, A01/A02) pair -> long minus short. Orientation is aligned to the
    Swissgrid volume in the view on the CH overlap."""
    long = long.copy()
    long["timestamp"] = pd.to_datetime(long["timestamp"], utc=True)
    piv = long.pivot_table(index=["area", "timestamp"], columns="variable", values="value", aggfunc="first")
    vars_ = [v for v in piv.columns if piv[v].notna().any()]
    print("ENTSO-E variables:", vars_)
    hi = [v for v in vars_ if re.search(r"long|surplus|a01|excess", v, re.I)]
    lo = [v for v in vars_ if re.search(r"short|deficit|a02|shortage", v, re.I)]
    if len(vars_) == 1:
        net = piv[vars_[0]]
    elif hi and lo:
        a, b = piv[hi[0]], piv[lo[0]]
        both_nan = a.isna() & b.isna()
        # some areas publish the deficit as a negative number, others as a positive magnitude
        b_mag = b.abs()
        net = a.fillna(0).abs() - b_mag.fillna(0)
        net[both_nan] = np.nan
    else:
        raise ValueError(f"cannot derive a net imbalance from {vars_}: set the formula in entsoe_net()")
    net = net.rename("net").reset_index()
    res = long.groupby(["area", "timestamp"])["resolution_min"].first().rename("res").reset_index()
    return net.merge(res, on=["area", "timestamp"], how="left")


def area_series(net_a: pd.DataFrame) -> tuple[pd.DatetimeIndex, np.ndarray]:
    s = net_a.set_index("timestamp")["net"].sort_index()
    s = s[~s.index.duplicated()]
    res = net_a.set_index("timestamp")["res"].sort_index()
    res = res[~res.index.duplicated()]
    gr = pd.date_range(s.index.min().floor("h"), s.index.max(), freq="15min", tz="UTC")
    x = s.reindex(gr)
    r = res.reindex(gr).ffill()
    # 30 / 60 min publications: hold the value over the covered quarter-hours (and nothing beyond)
    for rr, lim in ((30, 1), (60, 3)):
        m = (r == rr)
        if m.any():
            x = x.where(~m | x.notna(), x.ffill(limit=lim))
    return gr, x.to_numpy(float)


def composite(netdf: pd.DataFrame) -> pd.DataFrame:
    """Continuous national series from the ENTSO-E pieces (checks: ext_4b_probe_gaps.py, 4 Dec 2026).
    DE = DE_LU (published to Sep 2022), then the sum of the four TSO areas where all four report
         (Amprion from Jun 2022; in the Jun-Sep 2022 overlap the sum tracks DE_LU, corr 0.93, ratio 0.99).
    IT = national IT where published, else IT_MACRO_NORTH + IT_MACRO_SOUTH (national series empty
         Jul 2018 - Dec 2021, published by macro zone instead).
    NL stays with its real gap (Jan 2020 - Feb 2024 not on the Transparency Platform)."""
    w = netdf.pivot_table(index="timestamp", columns="area", values="net", aggfunc="first")
    pieces = {}
    tso = ["DE_50HZ", "DE_AMPRION", "DE_TENNET", "DE_TRANSNET"]
    if "DE_LU" in w:
        de = w["DE_LU"]
        if all(t in w for t in tso):
            s4 = w[tso].sum(axis=1, min_count=4)
            ov = pd.concat([de, s4], axis=1).dropna()
            if len(ov) > 96:
                print(f"  DE splice: DE_LU vs sum of TSOs corr {ov.corr().iloc[0, 1]:.3f} on {len(ov):,} QH")
            de = de.combine_first(s4)
        pieces["DE"] = de
    if "IT" in w or ("IT_MACRO_NORTH" in w and "IT_MACRO_SOUTH" in w):
        it = w["IT"] if "IT" in w else pd.Series(np.nan, index=w.index)
        if "IT_MACRO_NORTH" in w and "IT_MACRO_SOUTH" in w:
            mac = w["IT_MACRO_NORTH"] + w["IT_MACRO_SOUTH"]
            ov = pd.concat([it, mac], axis=1).dropna()
            if len(ov) > 96:
                print(f"  IT splice: national vs macro north + south corr {ov.corr().iloc[0, 1]:.3f} on {len(ov):,} QH")
            it = it.combine_first(mac)
        pieces["IT"] = it
    drop = set(tso) | {"DE_LU", "DE_AT_LU", "IT", "IT_NORD", "IT_MACRO_NORTH", "IT_MACRO_SOUTH"}
    keep = netdf[~netdf["area"].isin(drop)]
    add = []
    for a, srs in pieces.items():
        srs = srs.dropna()
        add.append(pd.DataFrame({"area": a, "timestamp": srs.index, "net": srs.values, "res": 15.0}))
    return pd.concat([keep] + add, ignore_index=True)


PRE = None
if CFG["use_pretrain"] and ENTSOE_FILE.exists():
    t_pre = time.time()
    longdf = pd.read_parquet(ENTSOE_FILE)
    netdf = entsoe_net(longdf)
    # orientation check on CH
    chn = netdf[netdf.area == "CH"].set_index("timestamp")["net"]
    ov = pd.concat([chn, pd.Series(vol_ch, index=grid)], axis=1, join="inner").dropna()
    cc = ov.corr().iloc[0, 1] if len(ov) > 1000 else np.nan
    flip = bool(cc < 0)
    print(f"ENTSO-E CH net vs Swissgrid volume: corr {cc:+.3f} on {len(ov):,} QH -> flip sign: {flip}")
    if np.isnan(cc) or abs(cc) < 0.5:
        print("WARNING: ENTSO-E CH series does not match the Swissgrid volume well; check entsoe_net()")
    if flip:
        netdf["net"] = -netdf["net"]
    netdf = composite(netdf)
    cut = pd.Timestamp(CFG["test_start"], tz=TZ).tz_convert("UTC") - EMB
    areas = [a for a in CFG["areas"] if a in set(netdf["area"])]
    seqs, samples, offset = [], [], 0
    for ai, a in enumerate(CFG["areas"]):
        if a not in areas:
            continue
        if a == "CH":   # use the Swissgrid series for CH (longer, it is the target series)
            gr, x = grid, vol_ch
        else:
            gr, x = area_series(netdf[netdf.area == a])
        keep = gr < cut
        gr, x = gr[keep], x[keep]
        if np.isfinite(x).sum() < 96 * 365:
            print(f"  {a}: too little data before the cutoff, skipped")
            continue
        S = build_series(gr, x, SHORT_IS_LOW, CFG["q_target"], q_pre, CFG)
        Yp = hourly_targets(S, "pretrain")
        Yp = Yp[Yp[[f"y_{s}" for s in SIDES]].notna().any(axis=1)]
        e = last_published_index(gr, origin_times(Yp["hk"], CFG["origin"]), CFG["pub_lag_min"])
        ok = (e >= CFG["seq_len"] - 1) & (Yp["hk"] < cut).to_numpy()
        Yp = Yp[ok]
        e = e[ok]
        samples.append(pd.DataFrame({"area": ai, "end": e + offset, "hk": pd.DatetimeIndex(Yp["hk"]),
                                     **{f"y_{s}": Yp[f"y_{s}"].values for s in SIDES},
                                     **{f"e_{s}": Yp[f"e_{s}"].values for s in SIDES}}))
        seqs.append(S["seq"])
        offset += len(S["seq"])
        print(f"  {a}: {len(Yp):,} hours, {gr.min().date()} -> {gr.max().date()}, "
              f"event rate short {np.nanmean(Yp['y_short']):.3f} long {np.nanmean(Yp['y_long']):.3f}")
    PRE = dict(seq=np.concatenate(seqs), samples=pd.concat(samples, ignore_index=True).sort_values("hk"))
    PRE["cal"] = calendar_features(PRE["samples"]["hk"])
    print(f"pretraining set: {len(PRE['samples']):,} hours from {PRE['samples']['area'].nunique()} areas "
          f"({time.time() - t_pre:.0f}s)")
elif CFG["use_pretrain"]:
    print(f"WARNING: {ENTSOE_FILE} not found: training without pretraining")

# %% Model: single-horizon TFT with exceedance + GPD heads
class GRN(nn.Module):
    def __init__(self, d_in, d_h, d_out, dropout, d_ctx=0):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_h)
        self.ctx = nn.Linear(d_ctx, d_h, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_h, d_h)
        self.drop = nn.Dropout(dropout)
        self.glu = nn.Linear(d_h, 2 * d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, c=None):
        h = self.fc1(x)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.drop(self.fc2(F.elu(h)))
        a, b = self.glu(h).chunk(2, -1)
        return self.norm(self.skip(x) + a * torch.sigmoid(b))


class VarEmbed(nn.Module):
    """Scalar variables -> d-dim embeddings; a learned vector replaces missing values."""
    def __init__(self, V, d):
        super().__init__()
        self.w = nn.Parameter(torch.randn(V, d) * 0.1)
        self.b = nn.Parameter(torch.zeros(V, d))
        self.miss = nn.Parameter(torch.zeros(V, d))

    def forward(self, x):
        nan = torch.isnan(x)
        e = torch.nan_to_num(x).unsqueeze(-1) * self.w + self.b
        return torch.where(nan.unsqueeze(-1), self.miss.expand_as(e), e)


class VSN(nn.Module):
    """Variable selection network (TFT): softmax weights over variables, shared per-variable GRN."""
    def __init__(self, V, d, dropout, d_ctx=0):
        super().__init__()
        self.emb = VarEmbed(V, d)
        self.sel = GRN(V * d, d, V, dropout, d_ctx)
        self.proc = GRN(d, d, d, dropout)

    def forward(self, x, c=None):
        e = self.emb(x)                                     # (..., V, d)
        w = torch.softmax(self.sel(e.flatten(-2), c), -1)   # (..., V)
        return (w.unsqueeze(-1) * self.proc(e)).sum(-2), w


class TFTRisk(nn.Module):
    def __init__(self, n_seq, n_cal, n_cov, n_areas, d=64, heads=4, dropout=0.15):
        super().__init__()
        self.area = nn.Embedding(n_areas, d)
        self.cal = VSN(n_cal, d, dropout)
        self.static = GRN(2 * d, d, d, dropout)
        self.c_sel, self.c_h, self.c_c, self.c_enr = (GRN(d, d, d, dropout) for _ in range(4))
        self.seq_vsn = VSN(n_seq, d, dropout, d_ctx=d)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.post_lstm = GRN(d, d, d, dropout)
        self.enrich = GRN(d, d, d, dropout, d_ctx=d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.n_cov = n_cov
        self.cov = VSN(n_cov, d, dropout, d_ctx=d) if n_cov else None
        self.fuse = GRN(4 * d, d, d, dropout)
        self.head = nn.Linear(d, 2)          # logits (short, long)
        self.gpd = nn.Linear(d, 4)           # (xi, log sigma) per side

    def forward(self, seq, cal, area, cov=None, weights=False):
        B = seq.shape[0]
        cal_e, w_cal = self.cal(cal)
        s = self.static(torch.cat([self.area(area), cal_e], -1))
        cs, ce = self.c_sel(s), self.c_enr(s)
        x, w_seq = self.seq_vsn(seq, cs.unsqueeze(1).expand(-1, seq.shape[1], -1))
        h, _ = self.lstm(x, (self.c_h(s).unsqueeze(0).contiguous(), self.c_c(s).unsqueeze(0).contiguous()))
        h = self.post_lstm(h + x)
        h = self.enrich(h, ce.unsqueeze(1).expand(-1, h.shape[1], -1))
        qv = self.query.expand(B, -1, -1) + s.unsqueeze(1)
        a, w_att = self.attn(qv, h, h, need_weights=weights, average_attn_weights=True)
        a = a.squeeze(1)
        if self.cov is not None and cov is not None:
            c, w_cov = self.cov(cov, s)
        else:
            c, w_cov = torch.zeros_like(s), None
        z = self.fuse(torch.cat([a, h[:, -1], s, c], -1))
        out = dict(logit=self.head(z), gpd=self.gpd(z))
        if weights:
            out.update(w_seq=w_seq.mean(1), w_att=w_att.squeeze(1) if w_att is not None else None, w_cov=w_cov, w_cal=w_cal)
        return out


def loss_fn(out, y, e, gamma, evt_w):
    """Focal BCE per side (missing labels masked) + GPD negative log-likelihood of the excess on events."""
    logit = out["logit"]
    m = ~torch.isnan(y)
    yt = torch.nan_to_num(y)
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, yt, reduction="none")
    pt = torch.where(yt == 1, p, 1 - p)
    focal = ((1 - pt) ** gamma * bce)[m].mean()
    xi = 0.5 * torch.tanh(out["gpd"][:, 0::2])           # shape parameter in (-0.5, 0.5)
    sig = F.softplus(out["gpd"][:, 1::2]) + 1e-3
    ev = m & (yt == 1) & (e > 0)
    if evt_w > 0 and ev.any():
        z = e[ev] / sig[ev]
        x_ = xi[ev]
        small = x_.abs() < 1e-3
        t = torch.where(small, z, torch.log1p(torch.clamp(x_ * z, min=-0.999)) * (1 + 1 / torch.where(small, torch.ones_like(x_), x_)))
        nll = (torch.log(sig[ev]) + t).mean()
        return focal + evt_w * nll
    return focal

# %% Data access: windows, scaling, batches
class Batcher:
    """Holds the concatenated sequence array on the device and builds encoder windows by index."""
    def __init__(self, seq: np.ndarray, L: int):
        self.seq = torch.as_tensor(seq, device=DEV)
        self.ar = torch.arange(-L + 1, 1, device=DEV)

    def windows(self, end: torch.Tensor):
        return self.seq[end.unsqueeze(1) + self.ar]


def robust_fit(X: np.ndarray):
    med = np.nanmedian(X, 0)
    iqr = np.nanpercentile(X, 75, 0) - np.nanpercentile(X, 25, 0)
    sd = np.nanstd(X, 0)
    sc = np.where(iqr > 1e-9, iqr / 1.349, np.where(sd > 1e-9, sd, 1.0))
    return np.nan_to_num(med), sc


def robust_apply(X, med, sc):
    return np.clip((X - med) / sc, -10, 10).astype(np.float32)   # NaN stays NaN (learned missing vector)


def to_t(a, dtype=torch.float32):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=DEV)


def make_tensors(end, area, cal, y, e, cov=None):
    return dict(end=to_t(end, torch.long), area=to_t(area, torch.long), cal=to_t(cal), y=to_t(y), e=to_t(e),
                cov=None if cov is None else to_t(cov))


def iterate(T, idx, bs, shuffle, rng=None, probs=None):
    n = len(idx)
    if probs is not None:
        order = rng.choice(idx, size=n, replace=True, p=probs)
    else:
        order = rng.permutation(idx) if shuffle else idx
    for i in range(0, n, bs):
        b = torch.as_tensor(order[i:i + bs], device=DEV)
        yield {k: (v[b] if v is not None else None) for k, v in T.items()}


def forward_batch(model, batcher, b, weights=False):
    return model(batcher.windows(b["end"]), b["cal"], b["area"], b["cov"], weights=weights)


@torch.no_grad()
def predict(model, batcher, T, idx, bs=1024, weights=False):
    model.eval()
    P, W = [], {"w_seq": [], "w_att": [], "w_cov": []}
    for b in iterate(T, idx, bs, False):
        with torch.autocast(DEV.type, enabled=DEV.type == "cuda"):
            o = forward_batch(model, batcher, b, weights)
        P.append(torch.sigmoid(o["logit"].float()).cpu().numpy())
        if weights:
            for k in W:
                if o.get(k) is not None:
                    W[k].append(o[k].float().sum(0).cpu().numpy())
    P = np.concatenate(P) if P else np.zeros((0, 2))
    if weights:
        W = {k: (np.sum(v, 0) / len(idx) if v else None) for k, v in W.items()}
        return P, W
    return P


def brier_val(P, y):
    return float(np.nanmean((P - y) ** 2))


def train(model, batcher, T, tr_idx, va_idx, epochs, lr, cfg, seed, probs=None, tag=""):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["wd"])
    scaler = torch.amp.GradScaler(enabled=DEV.type == "cuda")
    yv = T["y"][torch.as_tensor(va_idx, device=DEV)].cpu().numpy() if len(va_idx) else None
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        t = time.time()
        tot, nb = 0.0, 0
        for b in iterate(T, tr_idx, cfg["batch"], True, rng, probs):
            with torch.autocast(DEV.type, enabled=DEV.type == "cuda"):
                o = forward_batch(model, batcher, b)
            loss = loss_fn({k: v.float() for k, v in o.items()}, b["y"], b["e"], cfg["focal_gamma"], cfg["evt_weight"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        vb = brier_val(predict(model, batcher, T, va_idx), yv) if len(va_idx) else -ep
        print(f"    {tag} epoch {ep + 1}/{epochs}: train loss {tot / max(nb, 1):.4f}, val Brier {vb:.5f} ({time.time() - t:.0f}s)")
        if vb < best - 1e-6:
            best, bad = vb, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model

# %% Pretraining (once; ends before the first test fold)
OUT_DIR.mkdir(parents=True, exist_ok=True)
json.dump(CFG, open(OUT_DIR / "config.json", "w"), indent=2)
N_SEQ = S_ch["seq"].shape[1]
N_CAL = CAL_CH.shape[1]
N_AREAS = len(CFG["areas"])
CH_ID = CFG["areas"].index("CH")
pre_ckpt = {s: OUT_DIR / f"pretrain_{CFG['origin']}_seed{s}.pt" for s in CFG["seeds"]}
import shutil
for s, pth in pre_ckpt.items():                      # reuse the pretraining of rq3b_13 (ENTSO-E data before 2021)
    src = PRETRAIN_SRC / pth.name
    if not pth.exists() and src.exists():
        shutil.copy(src, pth)
        print(f"pretrain seed {s}: reused {src}")

if PRE is not None:
    pb = Batcher(PRE["seq"], CFG["seq_len"])
    sm = PRE["samples"]
    PT = make_tensors(sm["end"].values, sm["area"].values, PRE["cal"],
                      sm[[f"y_{s}" for s in SIDES]].values.astype(np.float32),
                      sm[[f"e_{s}" for s in SIDES]].fillna(0).values.astype(np.float32))
    n = len(sm)
    va_cut = sm["hk"].quantile(0.9)                    # last 10 % of time for early stopping
    tr = np.where(sm["hk"] < va_cut)[0]
    va = np.where(sm["hk"] >= va_cut)[0]
    if CFG["smoke"]:
        tr, va = tr[-20000:], va[:5000]
    for s in CFG["seeds"]:
        if pre_ckpt[s].exists():
            print(f"pretrain seed {s}: checkpoint found, skipped")
            continue
        torch.manual_seed(s)
        m = TFTRisk(N_SEQ, N_CAL, 0, N_AREAS, CFG["d_model"], CFG["heads"], CFG["dropout"]).to(DEV)
        print(f"pretrain seed {s}: {len(tr):,} train / {len(va):,} val hours")
        m = train(m, pb, PT, tr, va, CFG["pre_epochs"], CFG["lr"], CFG, s, tag="pre")
        OUT_DIR.mkdir(parents=True, exist_ok=True)   # folder may have been deleted since setup
        torch.save(m.state_dict(), pre_ckpt[s])
    del pb, PT
    if DEV.type == "cuda":
        torch.cuda.empty_cache()

# %% Folds: fine-tune on CH, ReFine, Platt, predict
def folds():
    st = pd.Timestamp(CFG["test_start"])
    end = pd.Timestamp(CFG["test_end"])
    out = []
    while st < end:
        en = min(st + pd.DateOffset(months=CFG["refit_months"]), end)
        out.append((st, en))
        st = en
    return out[:2] if CFG["smoke"] else out


def platt(p_fit, y_fit, p_apply):
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = ~np.isnan(y_fit)
    if m.sum() < 50 or len(np.unique(y_fit[m])) < 2:
        return p_apply
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg(p_fit[m]), y_fit[m].astype(int))
    return lr.predict_proba(lg(p_apply))[:, 1]


def baselines(Htr, Hte, side):
    """Climatology (hour x day type, Laplace-smoothed, training window) and persistence logistic."""
    y = Htr[f"y_{side}"]
    ok = y.notna()
    rate = (y[ok].groupby(Htr.loc[ok, "cell"]).sum() + 1) / (y[ok].groupby(Htr.loc[ok, "cell"]).count() + 2)
    clim = Hte["cell"].map(rate).fillna(y[ok].mean()).to_numpy()
    X = lambda d: d[[f"pers_{side}_16", f"pers_{side}_96"]].to_numpy()
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(X(Htr[ok]), y[ok].astype(int))
    return clim, lr.predict_proba(X(Hte))[:, 1]


cb = Batcher(S_ch["seq"], CFG["seq_len"])
HY = H[[f"y_{s}" for s in SIDES]].to_numpy(np.float32)
HE = H[[f"e_{s}" for s in SIDES]].fillna(0).to_numpy(np.float32)
cov_names = [c for c in COV if c in H.columns]
ch_from = pd.Timestamp(CFG["ch_train_from"])
EPEX_SET = set(epex_feats)


def fold_windows(fs, fe):
    """Index sets of one rolling-origin fold (identical for every model and variant)."""
    fs_utc = fs.tz_localize(TZ).tz_convert("UTC")
    cal_start = fs_utc - EMB - pd.DateOffset(months=CFG["calib_months"])
    hk = H["hk"]
    tr_all = np.where((H["date"] >= ch_from) & (hk < fs_utc - EMB))[0]           # everything before the embargo
    fit = np.where((H["date"] >= ch_from) & (hk < cal_start - EMB))[0]           # model fit
    cal = np.where((hk >= cal_start) & (hk < fs_utc - EMB))[0]                   # Platt window
    te = np.where((H["date"] >= fs) & (H["date"] < fe))[0]
    va_cut = hk.iloc[fit].max() - pd.DateOffset(months=2)
    va = fit[hk.iloc[fit] >= va_cut]                                             # early stopping
    fit_tr = fit[hk.iloc[fit] < va_cut]
    return tr_all, fit, fit_tr, va, cal, te


def run_variant(variant: str) -> pd.DataFrame:
    """full = main model; no_epex = without the 66 EPEX covariates; no_pretrain = no pooled pretraining.
    The full variant keeps the original file names, so the earlier run is reused."""
    tag = "" if variant == "full" else f"_{variant}"
    cols = [c for c in cov_names if not (variant == "no_epex" and c in EPEX_SET)]
    use_pre = variant != "no_pretrain"
    Xraw = H[cols].to_numpy(np.float64)
    out, wlog = [], []
    print(f"\n=== variant {variant}: {len(cols)} covariates, pretraining {'on' if use_pre else 'off'}")
    for k, (fs, fe) in enumerate(folds()):
        fpath = OUT_DIR / f"pred_{CFG['origin']}{tag}_fold{k:02d}.parquet"
        if fpath.exists():
            print(f"fold {k} ({fs.date()} -> {fe.date()}): done, loaded")
            out.append(pd.read_parquet(fpath))
            continue
        t_f = time.time()
        tr_all, fit, fit_tr, va, cal, te = fold_windows(fs, fe)
        med, sc = robust_fit(Xraw[fit])                                          # scaling from the fit window only
        CT = make_tensors(H["end_idx"].values, np.full(len(H), CH_ID), CAL_CH, HY, HE, robust_apply(Xraw, med, sc))
        print(f"fold {k} ({fs.date()} -> {fe.date()}): fit {len(fit_tr):,}, val {len(va):,}, calib {len(cal):,}, test {len(te):,}")
        P_seed = {"tft": [], "tft_p1": [], "tft_raw": []}
        for s in CFG["seeds"]:
            torch.manual_seed(s)
            m = TFTRisk(N_SEQ, N_CAL, len(cols), N_AREAS, CFG["d_model"], CFG["heads"], CFG["dropout"]).to(DEV)
            if use_pre and pre_ckpt.get(s) is not None and pre_ckpt[s].exists():
                missing, _ = m.load_state_dict(torch.load(pre_ckpt[s], map_location=DEV), strict=False)
                print(f"  seed {s}: pretrained weights loaded ({len(missing)} new tensors)")
            m = train(m, cb, CT, fit_tr, va, CFG["ft_epochs"], CFG["lr"] / 2, CFG, s, tag=f"ft s{s}")
            p1_cal, p1_te = predict(m, cb, CT, cal), predict(m, cb, CT, te)
            # ReFine: short fine-tuning with oversampled extreme hours
            pos = np.nan_to_num(HY[fit_tr]).max(1) > 0
            w = np.where(pos, CFG["refine_pos_share"] / max(pos.sum(), 1), (1 - CFG["refine_pos_share"]) / max((~pos).sum(), 1))
            m = train(m, cb, CT, fit_tr, va, CFG["refine_epochs"], CFG["refine_lr"], dict(CFG, patience=99), s + 100,
                      probs=w / w.sum(), tag=f"refine s{s}")
            p2_cal = predict(m, cb, CT, cal)
            p2_te, W = predict(m, cb, CT, te, weights=True)
            wlog.append(dict(fold=k, seed=s, **{kk: (vv.tolist() if vv is not None else None) for kk, vv in W.items()}))
            P_seed["tft_raw"].append(p2_te)
            P_seed["tft_p1"].append(np.stack([platt(p1_cal[:, j], HY[cal, j], p1_te[:, j]) for j in range(2)], 1))
            P_seed["tft"].append(np.stack([platt(p2_cal[:, j], HY[cal, j], p2_te[:, j]) for j in range(2)], 1))
        Htr, Hte = H.iloc[tr_all], H.iloc[te]
        rows = []
        for j, side in enumerate(SIDES):
            d = pd.DataFrame({"hk": Hte["hk"].values, "date": Hte["date"].values, "fold": k, "side": side,
                              "y": HY[te, j]})
            if variant == "full":
                d["clim"], d["persist"] = baselines(Htr, Hte, side)
            for name, lst in P_seed.items():
                d[name] = np.mean([p[:, j] for p in lst], 0)
            rows.append(d)
        pf = pd.concat(rows, ignore_index=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pf.to_parquet(fpath, index=False)
        out.append(pf)
        if variant == "full":
            old = json.load(open(OUT_DIR / f"weights_{CFG['origin']}.json")) if (OUT_DIR / f"weights_{CFG['origin']}.json").exists() else []
            json.dump(old + wlog[-len(CFG["seeds"]):], open(OUT_DIR / f"weights_{CFG['origin']}.json", "w"))
        print(f"fold {k} finished in {time.time() - t_f:.0f}s")
    return pd.concat(out, ignore_index=True)


PRED = run_variant("full")
for v in [v for v in CFG["variants"] if v != "full"]:
    pv = run_variant(v)
    sfx = "_" + v.replace("_", "")                       # tft_noepex, tft_nopretrain, ...
    pv = pv[["hk", "side", "tft", "tft_raw"]].rename(columns={"tft": f"tft{sfx}", "tft_raw": f"tft{sfx}_raw"})
    PRED = PRED.merge(pv, on=["hk", "side"], how="left", validate="one_to_one")

# %% Benchmark: LightGBM on the same target, folds, features and calibration
if CFG["lgbm"]:
    try:
        import lightgbm as lgb
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm"], check=True)
        import lightgbm as lgb
    # the TFT encoder sees the last 24 h of volume; give the trees the same information as summary columns
    seq = S_ch["seq"]
    e = H["end_idx"].to_numpy()
    cs = lambda col: np.r_[0.0, np.cumsum(seq[:, col])]
    c0, c1 = cs(0), cs(1)
    enc = {"enc_vol_last": seq[e, 0], "enc_vol_mean4": (c0[e + 1] - c0[e - 3]) / 4, "enc_vol_mean16": (c0[e + 1] - c0[e - 15]) / 16,
           "enc_vol_mean96": (c0[e + 1] - c0[e - 95]) / 96, "enc_absvol_mean16": (c1[e + 1] - c1[e - 15]) / 16,
           "enc_absvol_mean96": (c1[e + 1] - c1[e - 95]) / 96,
           "enc_vol_min16": np.array([seq[i - 15:i + 1, 0].min() for i in e]),
           "enc_vol_max16": np.array([seq[i - 15:i + 1, 0].max() for i in e])}
    cal_names = [f"cal_{i}" for i in range(CAL_CH.shape[1])]
    XL = pd.concat([H[cov_names].reset_index(drop=True), pd.DataFrame(enc), pd.DataFrame(CAL_CH, columns=cal_names)], axis=1)
    XL = XL.astype(np.float32)
    LGB_PAR = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.7,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=os.cpu_count())
    lg_out = []
    for k, (fs, fe) in enumerate(folds()):
        fpath = OUT_DIR / f"pred_{CFG['origin']}_lgbm_fold{k:02d}.parquet"
        if fpath.exists():
            print(f"lgbm fold {k}: done, loaded")
            lg_out.append(pd.read_parquet(fpath))
            continue
        t_f = time.time()
        tr_all, fit, fit_tr, va, cal, te = fold_windows(fs, fe)
        rows = []
        for j, side in enumerate(SIDES):
            y = HY[:, j]
            ftr, fva = fit_tr[~np.isnan(y[fit_tr])], va[~np.isnan(y[va])]
            dtr = lgb.Dataset(XL.iloc[ftr], y[ftr])
            dva = lgb.Dataset(XL.iloc[fva], y[fva], reference=dtr)
            bst = lgb.train(dict(LGB_PAR, seed=0), dtr, 3000, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
            p_cal, p_te = bst.predict(XL.iloc[cal]), bst.predict(XL.iloc[te])
            rows.append(pd.DataFrame({"hk": H["hk"].values[te], "side": side, "lgbm_raw": p_te,
                                      "lgbm": platt(p_cal, y[cal], p_te), "lgbm_iter": bst.best_iteration}))
        pf = pd.concat(rows, ignore_index=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pf.to_parquet(fpath, index=False)
        lg_out.append(pf)
        print(f"lgbm fold {k} ({fs.date()} -> {fe.date()}): {time.time() - t_f:.0f}s, "
              f"trees short/long {pf.groupby('side')['lgbm_iter'].first().to_dict()}")
    LG = pd.concat(lg_out, ignore_index=True).drop(columns="lgbm_iter")
    PRED = PRED.merge(LG, on=["hk", "side"], how="left", validate="one_to_one")

# %% Forgetting-factor calibration (ewp30): Platt refitted daily on test hours up to D-2, half-life 30 days
def ewp_calibrate(d: pd.DataFrame, raw: str, halflife: float, window_days=365, min_events=20, fallback: str | None = None):
    """For every test day D: weighted logistic recalibration of logit(raw) on the hours of days
    [D-2-window, D-2] (labels known by then), weights 0.5 ** (age_days / halflife). Before enough events
    have accumulated, the fold's Platt forecast (fallback) is used."""
    d = d.sort_values("hk")
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    x, y = lg(d[raw].to_numpy()), d["y"].to_numpy()
    day = d["date"].to_numpy()
    out = d[fallback].to_numpy().copy() if fallback else np.full(len(d), np.nan)
    udays = np.unique(day)
    for D in udays:
        hi = D - np.timedelta64(1, "D")                    # last usable day = D-2  ->  day < D-1
        lo = D - np.timedelta64(2 + window_days, "D")
        m = (day < hi) & (day >= lo) & ~np.isnan(y)
        if y[m].sum() < min_events or (y[m] == 0).all():
            continue
        age = (D - day[m]) / np.timedelta64(1, "D")
        wts = 0.5 ** (age / halflife)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(x[m].reshape(-1, 1), y[m].astype(int), sample_weight=wts)
        t = day == D
        out[t] = lr.predict_proba(x[t].reshape(-1, 1))[:, 1]
    return pd.Series(out, index=d.index)


hl = CFG["ewp_halflife_days"]
for raw, name, fb in [("tft_raw", f"tft_ewp{hl}", "tft"), ("lgbm_raw", f"lgbm_ewp{hl}", "lgbm")]:
    if raw in PRED:
        PRED[name] = pd.concat([ewp_calibrate(g, raw, hl, fallback=fb) for _, g in PRED.groupby("side")])
PRED.to_parquet(OUT_DIR / f"predictions_{CFG['origin']}.parquet", index=False)
print("models in PRED:", [c for c in PRED.columns if c not in ("hk", "date", "fold", "side", "y")])

# %% Combination: equal-weight ensemble and ML-Poly online weighting (as in the v5 price ladder)
def mlpoly(d: pd.DataFrame, experts: list[str], delay_days: int = 2) -> tuple[pd.Series, pd.DataFrame]:
    """ML-Poly (Gaillard, Stoltz & van Erven 2014), parameter-free, as in opera::MLpol. One round per day:
    linearised Brier loss of the day's hours, gradient g_k = sum 2 (p_mix - y) f_k. Instantaneous regret
    r_k = <w, g> - g_k, cumulative regret R_k, learning rate eta_k = 1 / (1 + sum r_k^2), weights
    w_k proportional to eta_k * max(R_k, 0) (uniform while all are <= 0). The weights for day D use only
    days up to D - delay_days (labels known), so the combination is ex ante."""
    d = d.sort_values("hk")
    F = d[experts].to_numpy()
    y = d["y"].to_numpy()
    day = d["date"].to_numpy()
    udays = np.unique(day)
    K = len(experts)
    R, S2 = np.zeros(K), np.zeros(K)
    hist = []                                   # (day, regret vector) waiting until labels are known
    out = np.full(len(d), np.nan)
    W = []
    w = np.full(K, 1 / K)
    for D in udays:
        while hist and hist[0][0] <= D - np.timedelta64(delay_days, "D"):
            _, r = hist.pop(0)
            R += r
            S2 += r ** 2
        eta = 1 / (1 + S2)
        pos = eta * np.maximum(R, 0)
        w = pos / pos.sum() if pos.sum() > 0 else np.full(K, 1 / K)
        t = day == D
        out[t] = F[t] @ w
        W.append([D, *w])
        m = t & ~np.isnan(y)
        if m.any():
            g = (2 * (F[m] @ w - y[m])[:, None] * F[m]).sum(0)
            hist.append((D, w @ g - g))
    return pd.Series(out, index=d.index), pd.DataFrame(W, columns=["date", *experts])


EXPERTS = [m for m in (f"tft_ewp{hl}", f"lgbm_ewp{hl}") if m in PRED]
if len(EXPERTS) == 2:
    PRED["ens"] = PRED[EXPERTS].mean(axis=1)
    wl = []
    parts = []
    for side, g in PRED.groupby("side"):
        p_, w_ = mlpoly(g, EXPERTS)
        parts.append(p_)
        wl.append(w_.assign(side=side))
    PRED["mlpoly"] = pd.concat(parts)
    MLW = pd.concat(wl, ignore_index=True)
    MLW.to_csv(OUT_DIR / f"mlpoly_weights_{CFG['origin']}.csv", index=False)
    yr = pd.DatetimeIndex(MLW["date"]).year
    print("ML-Poly mean weight per year (TFT share):")
    print(MLW.groupby([MLW["side"], yr])[EXPERTS[0]].mean().unstack(0).round(2).to_string())
    PRED.to_parquet(OUT_DIR / f"predictions_{CFG['origin']}.parquet", index=False)

# %% Evaluation: Brier skill vs best baseline, PR-AUC, ROC-AUC, calibration, day-block bootstrap
MODELS = [m for m in ["mlpoly", "ens", "tft", f"tft_ewp{hl}", "tft_p1", "tft_noepex", "tft_nopretrain", "lgbm", f"lgbm_ewp{hl}",
                      "tft_raw"] if m in PRED]
BASES = ["clim", "persist"]
cap = pd.Timestamp(CFG["cap_date"])
PERIODS = {"2026 holdout": ("2026-01-01", None), "2026 Jan-Jun": ("2026-01-01", "2026-07-01"),
           "2026 Jul-Aug": ("2026-07-01", None), "2025 burn-in": (None, "2026-01-01")}


def metrics(y, p):
    out = dict(brier=np.mean((p - y) ** 2), logloss=-np.mean(y * np.log(np.clip(p, 1e-6, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1))),
               mean_pred=p.mean(), obs=y.mean())
    out["O/E"] = out["obs"] / max(out["mean_pred"], 1e-9)
    if 0 < y.sum() < len(y):
        out.update(pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p))
    return out


def day_bootstrap(d, model, base, B, seed=0):
    g = d.assign(se_m=(d[model] - d["y"]) ** 2, se_b=(d[base] - d["y"]) ** 2).groupby("date")[["se_m", "se_b"]].agg(["sum", "count"])
    sm, sb, n = g[("se_m", "sum")].values, g[("se_b", "sum")].values, g[("se_m", "count")].values
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(n), size=(B, len(n)))
    bm, bb, bn = sm[ix].sum(1), sb[ix].sum(1), n[ix].sum(1)
    skill = 1 - (bm / bn) / (bb / bn)
    return np.percentile(skill, [2.5, 97.5])


res = []
for side in SIDES:
    for per, (a, b) in PERIODS.items():
        d = PRED[(PRED.side == side)].dropna(subset=["y"])
        if a:
            d = d[d["date"] >= pd.Timestamp(a)]
        if b:
            d = d[d["date"] < pd.Timestamp(b)]
        if d["y"].sum() == 0:
            continue
        mb = {bn: metrics(d["y"].values, d[bn].values) for bn in BASES}
        best = min(BASES, key=lambda bn: mb[bn]["brier"])
        for mn in MODELS + BASES:
            mm = metrics(d["y"].values, d[mn].values)
            row = dict(side=side, period=per, model=mn, n=len(d), events=int(d["y"].sum()), best_baseline=best,
                       bss_pct=100 * (1 - mm["brier"] / mb[best]["brier"]), **mm)
            if mn in MODELS:
                lo, hi = day_bootstrap(d, mn, best, CFG["bootstrap"])
                row.update(bss_ci_lo=100 * lo, bss_ci_hi=100 * hi)
            res.append(row)
RES = pd.DataFrame(res)
RES.to_csv(OUT_DIR / f"metrics_{CFG['origin']}.csv", index=False)
show = RES[RES.model.isin(MODELS + BASES)][["side", "period", "model", "events", "bss_pct", "bss_ci_lo", "bss_ci_hi", "pr_auc", "roc_auc", "O/E"]]
pd.set_option("display.width", 200)
print(show.round(3).to_string(index=False))

# reliability (deciles of the main model)
# paired comparisons: Brier skill of A over B with a day-block bootstrap CI (A better if > 0)
PAIRS = [(a, b) for a, b in [("mlpoly", "ens"), ("mlpoly", f"tft_ewp{hl}"), ("mlpoly", f"lgbm_ewp{hl}"),
                             ("ens", f"tft_ewp{hl}"), ("ens", f"lgbm_ewp{hl}"), ("tft", "lgbm"), (f"tft_ewp{hl}", f"lgbm_ewp{hl}"), (f"tft_ewp{hl}", "tft"),
                             ("tft", "tft_noepex"), ("tft", "tft_nopretrain"), ("tft", "tft_p1")]
         if a in PRED and b in PRED]
cmp = []
for side in SIDES:
    for per, (a_, b_) in PERIODS.items():
        d = PRED[(PRED.side == side)].dropna(subset=["y"])
        if a_:
            d = d[d["date"] >= pd.Timestamp(a_)]
        if b_:
            d = d[d["date"] < pd.Timestamp(b_)]
        for A, B in PAIRS:
            dd = d.dropna(subset=[A, B])
            if len(dd) == 0 or dd["y"].sum() == 0:
                continue
            bs_a, bs_b = np.mean((dd[A] - dd["y"]) ** 2), np.mean((dd[B] - dd["y"]) ** 2)
            lo, hi = day_bootstrap(dd, A, B, CFG["bootstrap"])
            cmp.append(dict(side=side, period=per, model=A, vs=B, skill_pct=100 * (1 - bs_a / bs_b),
                            ci_lo=100 * lo, ci_hi=100 * hi))
CMP = pd.DataFrame(cmp)
CMP.to_csv(OUT_DIR / f"comparisons_{CFG['origin']}.csv", index=False)
print("\nPaired Brier skill (model over vs, %; CI excludes 0 = significant):")
print(CMP.round(2).to_string(index=False))

rel = []
for side in SIDES:
    d = PRED[(PRED.side == side)].dropna(subset=["y"])
    d = d.assign(bin=pd.qcut(d["tft"].rank(method="first"), 10, labels=False))
    r = d.groupby("bin").agg(mean_pred=("tft", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index()
    r["side"] = side
    rel.append(r)
pd.concat(rel).to_csv(OUT_DIR / f"reliability_{CFG['origin']}.csv", index=False)

# %% Interpretability: variable selection weights and attention by lag (test hours, averaged over folds/seeds)
W = json.load(open(OUT_DIR / f"weights_{CFG['origin']}.json")) if (OUT_DIR / f"weights_{CFG['origin']}.json").exists() else []
if W:
    wc = np.mean([w["w_cov"] for w in W if w.get("w_cov")], 0)
    imp = pd.Series(wc, index=cov_names).sort_values(ascending=False)
    imp.to_csv(OUT_DIR / f"vsn_covariates_{CFG['origin']}.csv", header=["weight"])
    is_epex = imp.index.isin(epex_feats)
    print(f"EPEX share of covariate selection weight: {imp[is_epex].sum():.1%} ({is_epex.sum()} of {len(imp)} features)")
    print("top 25 covariates:\n" + imp.head(25).round(4).to_string())
    seq_names = ["vol_z", "abs_vol_z", "flag_short_t", "flag_long_t", "flag_short_p", "flag_long_p", "missing"]
    ws = np.mean([w["w_seq"] for w in W if w.get("w_seq")], 0)
    print("encoder variable weights:", dict(zip(seq_names, np.round(ws, 3))))
    wa = np.mean([w["w_att"] for w in W if w.get("w_att")], 0)
    pd.DataFrame({"qh_before_last": np.arange(CFG["seq_len"])[::-1], "attention": wa}).to_csv(
        OUT_DIR / f"attention_{CFG['origin']}.csv", index=False)
print("outputs in", OUT_DIR)
