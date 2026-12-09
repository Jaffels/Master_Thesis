# %% [markdown]
# # rq3b_15c: bigger Swiss model (exploratory)
#
# The thesis ablation showed that the neighbour nodes add nothing; the gain came from the sequence model on
# the raw Swiss series. This run makes that part bigger: the CH node alone with all Swiss series, plus a
# 7-day hourly encoder (2-layer GRU) next to the 24 h quarter-hour window, width 128 instead of 64, 5 seeds
# instead of 3. Folds 2021-01 -> 2026-08: 2021-25 compares with the thesis models (which also used the
# continuous-intraday features, dropped here), Jan-Aug 2026 is the fresh holdout (compare with B).
# ens3big = TFT + LightGBM + big model; ens4 = TFT + LightGBM + graph network + big model.
# Exploratory: designed after seeing the 2021-25 results, so only the 2026 numbers are a clean test.
# Outputs: `Modelling/Output/rq3b_15c_big_ch`.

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
    OUT_DIR = DRIVE_ROOT / "Output" / "rq3b_15c_big_ch"
    REF_DIR = DRIVE_ROOT / "Output" / "rq3b_14_stgnn"
    PREV_DIR = DRIVE_ROOT / "Output" / "rq3b_15b_h26_stgnn"
else:  # local run from Master_Thesis/Modelling (or override with environment variables)
    REPO = Path(os.environ.get("THESIS_REPO", Path.cwd().parent if Path.cwd().name == "Modelling" else Path.cwd()))
    DATA_DIR = Path(os.environ.get("TFT_DATA_DIR", REPO / "Clean" / "Data" / "views"))
    JC_DATA = Path(os.environ.get("JC_DATA", DATA_DIR))
    OUT_DIR = Path(os.environ.get("JC_OUT", REPO / "Modelling" / "Output")) / "rq3b_15c_big_ch"
    REF_DIR = Path(os.environ.get("GNN_REF_DIR", REPO / "Modelling" / "Output" / "rq3b_14_stgnn"))
    PREV_DIR = Path(os.environ.get("JC_OUT", REPO / "Modelling" / "Output")) / "rq3b_15b_h26_stgnn"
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
    origin="h1",                       # 1 h before the hour (the graph notebook implements h1)
    q_target=0.01,                     # events: below q01 / above q99 of the rolling 365-day distribution
    q_pretrain=0.05,                   # secondary flags (q05 / q95) used by the CH persistence inputs
    train_from="2016-04-01",           # graph model uses the whole history (EPEX features masked before 2019)
    test_start="2021-01-01",
    test_end="2026-09-01",             # exclusive; 2021-25 as in the thesis + the 2026 holdout
    epex_file="rq3_epex_2026.parquet",  # rq3b_15: EPEX features incl. 2026
    drop_prefix=["ch_idc_"],           # continuous intraday: no 2026 data -> dropped in every fold
    long_hours=168,                    # bigger model: 7-day hourly encoder of every Swiss series
    cap_date="2025-03-03",
    refit_months=6,
    embargo_days=2,
    calib_months=6,
    seq_len=96,                        # observed history: 24 h of quarter-hours (+ 12 QH known-future incl. target hour)
    pub_lag_min=60,                    # publication lag of every observed series
    thr_window_days=365,
    thr_delay_days=2,
    d_model=128, heads=4, dropout=0.15,   # bigger model: width 128 (thesis 64)
    batch=256, lr=1e-3, wd=1e-4,
    epochs=25, patience=4,
    focal_gamma=2.0,
    quantiles=[0.05, 0.25, 0.5, 0.75, 0.95],   # distribution head: hourly min / max volume of every node
    q_weight=0.5,                      # weight of the quantile loss
    ch_weight=2.0,                     # CH node weight in the loss (neighbours 1.0)
    seeds=[0, 1, 2, 3, 4],             # bigger model: 5 seeds (thesis 3)
    variants=["ch_big"],               # CH node + 7-day hourly encoder (the graph added nothing in the thesis)
    ewp_halflife_days=30,
    bootstrap=1000,
    smoke=False,                       # True: 2 folds, 1 epoch, 1 seed, 8k training hours
)
if CFG["smoke"]:
    CFG.update(epochs=1, seeds=[0], bootstrap=100, batch=64)
TZ = "Europe/Zurich"
EMB = pd.Timedelta(days=CFG["embargo_days"])
SIDES = ["short", "long"]
torch.backends.cudnn.benchmark = True

# %% Helpers: thresholds, calendar, publication lag, scaling, calibration, metrics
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


# %% Swiss volume series, sign convention, CH targets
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


# %% Graph inputs: node / CH / edge tensors (already scaled), node targets
GNN_DIR = next((p for p in (DATA_DIR, DATA_DIR / "Data_gnn", DATA_DIR.parent / "Data_gnn")
                if (p / "gnn_inputs.npz").exists()), None)
assert GNN_DIR is not None, f"gnn_inputs.npz not found in {DATA_DIR} or a Data_gnn subfolder"
G = np.load(GNN_DIR / "gnn_inputs.npz")
GMETA = json.load(open(GNN_DIR / "gnn_inputs_meta.json"))
print("graph inputs from", GNN_DIR)
XS, XCHS, ES = G["X"], G["XCH"], G["E"]                       # float16, robust-scaled: (T,N,C), (T,Cch), (T,Eg,Fe)
ggrid = pd.DatetimeIndex(pd.to_datetime(G["ts_utc"], utc=True))
NODES, CHANNELS, EDGES = GMETA["nodes"], GMETA["channels"], [tuple(e) for e in GMETA["edges"]]
N, C, CCH, NE, FE = len(NODES), len(CHANNELS), XCHS.shape[1], len(EDGES), ES.shape[2]
CH_ID = NODES.index("CH")
OBS_MASK = ~np.array(GMETA["channel_known"])
OBS_CH = ~np.array(GMETA["ch_channel_known"])
EDGE_OBS = np.array([not GMETA["edge_known"][f] for f in GMETA["edge_feats"]])
SCL = GMETA["scaling"]
assert ggrid[0].minute == 0 and len(ggrid) % 4 == 0, "graph grid must start on a full hour"
print(f"graph inputs: {len(ggrid):,} QH | {N} nodes x {C} channels, {CCH} CH channels, {NE} edges x {FE} features "
      f"= {N * C + CCH + NE * FE} series | {ggrid.min()} -> {ggrid.max()}")

# node targets: rolling past-only q01 / q99 of each node's own volume (scaling is monotone, so thresholds
# on the scaled series select the same quarter-hours), hourly any-QH; quantile targets = hourly min / max
iv = CHANNELS.index("imb_vol")
YN = np.full((len(ggrid) // 4, N, 2), np.nan, np.float32)
YQ = np.full((len(ggrid) // 4, N, 2), np.nan, np.float32)
qs = [CFG["q_target"], 1 - CFG["q_target"]]
for j in range(N):
    v = XS[:, j, iv].astype(np.float64)
    if not np.isfinite(v).any():
        print(f"  {NODES[j]}: no volume -> context node (no labels)")
        continue
    thr = daily_thresholds(ggrid, v, qs, CFG["thr_window_days"], CFG["thr_delay_days"])
    lo, hi = thr[qs[0]], thr[qs[1]]
    f_lo = np.where(np.isnan(v) | np.isnan(lo), np.nan, (v < lo).astype(float))
    f_hi = np.where(np.isnan(v) | np.isnan(hi), np.nan, (v > hi).astype(float))
    for k, f in enumerate((f_lo, f_hi) if SHORT_IS_LOW else (f_hi, f_lo)):
        h = f.reshape(-1, 4)
        YN[:, j, k] = np.where(np.isnan(h).any(1), np.nan, h.max(1))
    z = v.reshape(-1, 4)
    bad = np.isnan(z).any(1)
    YQ[:, j, 0] = np.where(bad, np.nan, np.min(np.nan_to_num(z, nan=np.inf), 1))
    YQ[:, j, 1] = np.where(bad, np.nan, np.max(np.nan_to_num(z, nan=-np.inf), 1))
    print(f"  {NODES[j]}: event rate short {np.nanmean(YN[:, j, 0]):.4f} long {np.nanmean(YN[:, j, 1]):.4f}, "
          f"labelled hours {np.isfinite(YN[:, j, 0]).sum():,}")
VMED, VSC = SCL["CH:imb_vol"]                       # turn CH volume quantiles back into MWh

# sample index: every CH hour of the view table H, aligned to the graph grid
hk_ns = pd.DatetimeIndex(H["hk"]).asi8
i0 = np.searchsorted(ggrid.asi8, hk_ns)
ok = (i0 < len(ggrid)) & (ggrid.asi8[np.clip(i0, 0, len(ggrid) - 1)] == hk_ns)
e_g = last_published_index(ggrid, origin_times(H["hk"], CFG["origin"]), CFG["pub_lag_min"])
assert CFG["origin"] == "h1", "the graph notebook implements the h1 origin (12 future QH incl. the target hour)"
FUT = 12
ok &= (e_g - CFG["seq_len"] + 1 >= 0) & (e_g + FUT < len(ggrid)) & (i0 + 3 == e_g + FUT)
H = H[ok].reset_index(drop=True)
CAL_CH = CAL_CH[ok]
i0, e_g = i0[ok], e_g[ok]
HIDX = i0 // 4
YNS = YN[HIDX].copy()
agree = (np.nanmean(YNS[:, CH_ID, 0] == H["y_short"].to_numpy()), np.nanmean(YNS[:, CH_ID, 1] == H["y_long"].to_numpy()))
print(f"CH labels graph grid vs view: agreement short {agree[0]:.4f}, long {agree[1]:.4f} "
      "(differences only where the rolling window history differs)")
YNS[:, CH_ID, 0], YNS[:, CH_ID, 1] = H["y_short"].to_numpy(), H["y_long"].to_numpy()   # train / evaluate on view labels
YQS = YQ[HIDX]
print(f"samples: {len(H):,} hours, {H['hk'].min()} -> {H['hk'].max()}")

# %% Model: spatio-temporal graph network (graph attention per step -> GRU -> graph attention -> heads)
class GraphAttn(nn.Module):
    """Multi-head attention over the nodes of the grid graph: a node attends to itself and to the nodes it
    shares an interconnector with; edge features (NTC, schedules, flows) and a learned edge-type bias
    shift the attention scores."""
    def __init__(self, d, heads, fe_in, n_edges, src, dst, n_nodes, dropout):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.edge = nn.Linear(fe_in, heads)
        self.etype = nn.Parameter(torch.zeros(n_edges, heads))
        self.selfb = nn.Parameter(torch.zeros(heads))
        self.register_buffer("src", torch.as_tensor(src, dtype=torch.long))
        self.register_buffer("dst", torch.as_tensor(dst, dtype=torch.long))
        self.n = n_nodes
        self.drop = nn.Dropout(dropout)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))

    def forward(self, h, ef):                              # h (M, N, d), ef (M, E, fe_in)
        M, Nn, d = h.shape
        q = self.q(h).view(M, Nn, self.h, self.dh)
        k = self.k(h).view(M, Nn, self.h, self.dh)
        v = self.v(h).view(M, Nn, self.h, self.dh)
        s = torch.einsum("mihd,mjhd->mhij", q, k) / math.sqrt(self.dh)      # i = receiving node, j = sender
        bias = torch.full_like(s, float("-inf"))
        bias[:, :, self.dst, self.src] = (self.edge(ef) + self.etype).permute(0, 2, 1).to(s.dtype)
        dg = torch.arange(Nn, device=h.device)
        bias[:, :, dg, dg] = self.selfb.to(s.dtype)[None, :, None]
        a = torch.softmax(s + bias, -1)
        out = torch.einsum("mhij,mjhd->mihd", self.drop(a), v).reshape(M, Nn, d)
        h = self.n1(h + self.drop(self.o(out)))
        return self.n2(h + self.drop(self.ff(h))), a


class STGNN(nn.Module):
    def __init__(self, C, cch, fe, n_cal, n_cov, N, src, dst, d=64, heads=4, dropout=0.15, n_q=5):
        super().__init__()
        self.inp = nn.Linear(2 * C, d)
        self.inp_ch = nn.Linear(2 * cch, d)            # every other Swiss series, added to the CH node
        self.node = nn.Embedding(N, d)
        self.cal = nn.Linear(n_cal, d)
        self.sp1 = GraphAttn(d, heads, 2 * fe, len(src), src, dst, N, dropout)
        self.gru = nn.GRU(d, d, batch_first=True)
        self.tq = nn.Linear(d, d)
        self.cov = VSN(n_cov, d, dropout) if n_cov else None
        self.sp2 = GraphAttn(d, heads, 2 * fe, len(src), src, dst, N, dropout)
        self.sp3 = GraphAttn(d, heads, 2 * fe, len(src), src, dst, N, dropout)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Dropout(dropout), nn.Linear(d, 2))
        self.qhead = nn.Linear(d, 2 * n_q)
        self.n_q, self.d = n_q, d
        self.long_gru = None

    def add_long(self, f_long, dropout):
        """7-day hourly encoder: hourly means of every Swiss series (+ missing shares) -> 2-layer GRU."""
        d = self.d
        self.long_inp = nn.Linear(f_long, d)
        self.long_gru = nn.GRU(d, d, num_layers=2, batch_first=True, dropout=dropout)
        self.long_out = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout))
        return self

    def forward(self, x, xch, ef, cal, cov=None, ch_id=0, weights=False, xl=None):
        B, L, Nn, _ = x.shape
        h = self.inp(x) + self.node.weight[None, None] + self.cal(cal)[:, None, None, :]
        onehot = torch.zeros(1, 1, Nn, 1, device=h.device, dtype=h.dtype)
        onehot[0, 0, ch_id, 0] = 1
        h = h + onehot * self.inp_ch(xch).unsqueeze(2)
        h, _ = self.sp1(h.reshape(B * L, Nn, self.d), ef.reshape(B * L, ef.shape[2], ef.shape[3]))
        g = h.view(B, L, Nn, self.d).permute(0, 2, 1, 3).reshape(B * Nn, L, self.d)
        out, _ = self.gru(g)
        last = out[:, -1]
        a = torch.softmax((out @ self.tq(last).unsqueeze(-1)).squeeze(-1) / math.sqrt(self.d), -1)
        z = (last + (a.unsqueeze(-1) * out).sum(1)).view(B, Nn, self.d)
        if self.long_gru is not None and xl is not None:
            lo, _ = self.long_gru(self.long_inp(xl))
            lz = self.long_out(torch.cat([lo[:, -1], lo.mean(1)], -1))
            ohl = torch.zeros(1, Nn, 1, device=z.device, dtype=z.dtype)
            ohl[0, ch_id, 0] = 1
            z = z + ohl * lz.unsqueeze(1)
        w_cov = None
        if self.cov is not None and cov is not None:
            c, w_cov = self.cov(cov)
            oh = torch.zeros(1, Nn, 1, device=z.device, dtype=z.dtype)
            oh[0, ch_id, 0] = 1
            z = z + oh * c.unsqueeze(1)
        ef_t = ef[:, -4]                                   # edge state at the first target quarter-hour
        z, _ = self.sp2(z, ef_t)
        z, att = self.sp3(z, ef_t)
        logit = self.head(z)                               # (B, N, 2)
        qr = self.qhead(z).view(B, Nn, 2, self.n_q)
        qv = torch.cat([qr[..., :1], qr[..., :1] + torch.cumsum(F.softplus(qr[..., 1:]), -1)], -1)  # monotone
        out = dict(logit=logit, q=qv)
        if weights:
            out.update(att_ch=att[:, :, ch_id, :].mean(1), w_cov=w_cov)   # attention of CH over senders
        return out


def gnn_loss(o, y, yq, node_w, gamma, qw, levels):
    logit = o["logit"].float()
    m = ~torch.isnan(y)
    yt = torch.nan_to_num(y)
    p = torch.sigmoid(logit)
    bce = F.binary_cross_entropy_with_logits(logit, yt, reduction="none")
    pt = torch.where(yt == 1, p, 1 - p)
    w = node_w[None, :, None].expand_as(y)
    focal = (((1 - pt) ** gamma * bce) * w)[m].sum() / w[m].sum()
    q = o["q"].float()
    mq = ~torch.isnan(yq)
    err = torch.nan_to_num(yq).unsqueeze(-1) - q
    pin = torch.maximum(levels * err, (levels - 1) * err).mean(-1)
    wq = node_w[None, :, None].expand_as(yq)
    pinball = (pin * wq)[mq].sum() / wq[mq].sum()
    return focal + qw * pinball

# %% Data access on the GPU and training loop
XS_full = torch.as_tensor(XS, device=DEV)              # float16 on the GPU, cast per batch
XCH_t = torch.as_tensor(XCHS, device=DEV)
ES_full = torch.as_tensor(ES, device=DEV)
OBSCH_t = torch.as_tensor(OBS_CH, device=DEV)
AR = torch.arange(-CFG["seq_len"] + 1, FUT + 1, device=DEV)            # window offsets around e
FUTPOS = (AR > 0)
OBS_t = torch.as_tensor(OBS_MASK, device=DEV)
EOBS_t = torch.as_tensor(EDGE_OBS, device=DEV)
LEVELS = torch.as_tensor(CFG["quantiles"], device=DEV, dtype=torch.float32)
YNS_full, YQS_full = YNS, YQS


def set_variant(variant: str):
    """full: all nodes and edges. ch_only: the CH node alone (its own series, the Swiss extra channels and the
    293 covariates), no neighbour nodes, no edges -> isolates what the graph adds."""
    global XS_t, ES_t, SRC, DST, CH_ID, NODE_W, YNS, YQS, N_ACT, NAMES_ACT
    global BIG
    BIG = variant == "ch_big"
    nsel = list(range(N)) if variant == "full" else [NODES.index("CH")]
    NAMES_ACT = [NODES[i] for i in nsel]
    esel = [k for k, (a, b) in enumerate(EDGES) if a in NAMES_ACT and b in NAMES_ACT]
    XS_t = XS_full if variant == "full" else XS_full[:, nsel]
    ES_t = ES_full if variant == "full" else ES_full[:, esel]
    SRC = [NAMES_ACT.index(EDGES[k][0]) for k in esel]
    DST = [NAMES_ACT.index(EDGES[k][1]) for k in esel]
    CH_ID = NAMES_ACT.index("CH")
    N_ACT = len(nsel)
    NODE_W = torch.as_tensor([CFG["ch_weight"] if n == "CH" else 1.0 for n in NAMES_ACT], device=DEV)
    YNS, YQS = YNS_full[:, nsel], YQS_full[:, nsel]
    print(f"variant {variant}: nodes {NAMES_ACT}, {len(esel)} edges")


set_variant("full")


def gather(e):
    """Windows for a batch: node channels (B, L, N, 2C), CH channels (B, L, 2Cch), edge features (B, L, E, 2Fe),
    each value + missing indicator; observed series are blanked after the last published quarter-hour."""
    win = e.unsqueeze(1) + AR
    nan = float("nan")
    x = XS_t[win].float().masked_fill(FUTPOS[None, :, None, None] & OBS_t[None, None, None, :], nan)
    xc = XCH_t[win].float().masked_fill(FUTPOS[None, :, None] & OBSCH_t[None, None, :], nan)
    ef = ES_t[win].float().masked_fill(FUTPOS[None, :, None, None] & EOBS_t[None, None, None, :], nan)
    pack = lambda t: torch.cat([torch.nan_to_num(t), torch.isnan(t).float()], -1)
    return pack(x), pack(xc), pack(ef)


L_LONG = CFG["long_hours"] * 4
ARL = torch.arange(-L_LONG + 1, 1, device=DEV)
BIG = False


def gather_long(e):
    """Hourly means of the CH node series and the Swiss extra channels over the last 7 days up to the last
    published quarter-hour (all observed, nothing after e) + share of missing quarter-hours."""
    win = (e.unsqueeze(1) + ARL).clamp(min=0)
    x = torch.cat([XS_t[win][:, :, CH_ID].float(), XCH_t[win].float()], -1)          # (B, 4L, C + Cch)
    B, Lq, Fd = x.shape
    x = x.view(B, Lq // 4, 4, Fd)
    miss = torch.isnan(x).float().mean(2)
    mean = torch.nan_to_num(x).sum(2) / (4 - 4 * miss).clamp(min=1)
    return torch.cat([mean, miss], -1)


def make_T(cov):
    return dict(e=to_t(e_g, torch.long), cal=to_t(CAL_CH), y=to_t(YNS), yq=to_t(YQS), cov=None if cov is None else to_t(cov))


def batches(T, idx, bs, rng=None, probs=None):
    order = rng.choice(idx, size=len(idx), replace=True, p=probs) if probs is not None else (rng.permutation(idx) if rng is not None else idx)
    for i in range(0, len(order), bs):
        b = torch.as_tensor(order[i:i + bs], device=DEV)
        yield {k: (v[b] if v is not None else None) for k, v in T.items()}


def fwd(model, b, weights=False):
    x, xc, ef = gather(b["e"])
    return model(x, xc, ef, b["cal"], b["cov"], CH_ID, weights=weights, xl=gather_long(b["e"]) if BIG else None)


@torch.no_grad()
def predict_gnn(model, T, idx, bs=512, weights=False):
    model.eval()
    P, Q, A, W = [], [], [], []
    for b in batches(T, idx, bs):
        with torch.autocast(DEV.type, enabled=DEV.type == "cuda"):
            o = fwd(model, b, weights)
        P.append(torch.sigmoid(o["logit"][:, CH_ID].float()).cpu().numpy())
        Q.append(o["q"][:, CH_ID].float().cpu().numpy())
        if weights:
            A.append(o["att_ch"].float().sum(0).cpu().numpy())
            if o["w_cov"] is not None:
                W.append(o["w_cov"].float().sum(0).cpu().numpy())
    P, Q = np.concatenate(P), np.concatenate(Q)
    if weights:
        return P, Q, np.sum(A, 0) / len(idx), (np.sum(W, 0) / len(idx) if W else None)
    return P, Q


def train_gnn(model, T, tr, va, epochs, lr, seed, tag=""):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CFG["wd"])
    scaler = torch.amp.GradScaler(enabled=DEV.type == "cuda")
    yv = YNS[va, CH_ID]
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        t = time.time()
        tot, nb = 0.0, 0
        for b in batches(T, tr, CFG["batch"], rng):
            with torch.autocast(DEV.type, enabled=DEV.type == "cuda"):
                o = fwd(model, b)
            loss = gnn_loss(o, b["y"], b["yq"], NODE_W, CFG["focal_gamma"], CFG["q_weight"], LEVELS)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        pv, _ = predict_gnn(model, T, va)
        vb = float(np.nanmean((pv - yv) ** 2))
        print(f"    {tag} epoch {ep + 1}/{epochs}: train loss {tot / max(nb, 1):.4f}, val CH Brier {vb:.5f} ({time.time() - t:.0f}s)")
        if vb < best - 1e-6:
            best, bad = vb, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break
    if state is not None:
        model.load_state_dict(state)
    return model

# %% Folds: train the graph network, Platt on the CH calibration window, predict CH test hours
cov_names = [c for c in COV if c in H.columns]
Xcov_raw = H[cov_names].to_numpy(np.float64)
ch_from = pd.Timestamp(CFG["train_from"])
HY = H[[f"y_{s}" for s in SIDES]].to_numpy(np.float32)
OUT_DIR.mkdir(parents=True, exist_ok=True)
json.dump(CFG, open(OUT_DIR / "config.json", "w"), indent=2)
def run_variant(variant: str) -> pd.DataFrame:
    set_variant(variant)
    tag = "" if variant == "full" else f"_{variant}"
    col = "gnn" if variant == "full" else "gnn_" + variant.replace("_", "")
    preds, att_log, wcov_log = [], [], []
    for k, (fs, fe) in enumerate(folds()):
        fpath = OUT_DIR / f"pred_{CFG['origin']}{tag}_fold{k:02d}.parquet"
        if fpath.exists():
            print(f"fold {k} ({fs.date()} -> {fe.date()}): done, loaded")
            preds.append(pd.read_parquet(fpath))
            continue
        t_f = time.time()
        fs_utc = fs.tz_localize(TZ).tz_convert("UTC")
        cal_start = fs_utc - EMB - pd.DateOffset(months=CFG["calib_months"])
        hk = H["hk"]
        ch_from_v = max(ch_from, pd.Timestamp(ggrid[L_LONG].tz_convert(TZ).date()) + pd.Timedelta(days=1)) if BIG else ch_from
        tr_all = np.where((H["date"] >= ch_from_v) & (hk < fs_utc - EMB))[0]
        fit = np.where((H["date"] >= ch_from_v) & (hk < cal_start - EMB))[0]
        cal = np.where((hk >= cal_start) & (hk < fs_utc - EMB))[0]
        te = np.where((H["date"] >= fs) & (H["date"] < fe))[0]
        va_cut = hk.iloc[fit].max() - pd.DateOffset(months=2)
        va, fit_tr = fit[hk.iloc[fit] >= va_cut], fit[hk.iloc[fit] < va_cut]
        if CFG["smoke"]:
            fit_tr = fit_tr[-8000:]
        med, sc = robust_fit(Xcov_raw[fit])
        T = make_T(robust_apply(Xcov_raw, med, sc))
        print(f"fold {k} ({fs.date()} -> {fe.date()}): fit {len(fit_tr):,}, val {len(va):,}, calib {len(cal):,}, test {len(te):,}")
        P_raw, P_cal, Qs = [], [], []
        for s in CFG["seeds"]:
            torch.manual_seed(s)
            m = STGNN(C, CCH, FE, CAL_CH.shape[1], len(cov_names), N_ACT, SRC, DST, CFG["d_model"], CFG["heads"],
                      CFG["dropout"], len(CFG["quantiles"]))
            if BIG:
                m.add_long(2 * (C + CCH), CFG["dropout"])
            m = m.to(DEV)
            m = train_gnn(m, T, fit_tr, va, CFG["epochs"], CFG["lr"], s, tag=f"{variant} s{s}")
            pc, _ = predict_gnn(m, T, cal)
            pt, qt, att, wcov = predict_gnn(m, T, te, weights=True)
            att_log.append(att)
            if wcov is not None:
                wcov_log.append(wcov)
            P_raw.append(pt)
            Qs.append(qt)
            P_cal.append(np.stack([platt(pc[:, j], HY[cal, j], pt[:, j]) for j in range(2)], 1))
        Htr, Hte = H.iloc[tr_all], H.iloc[te]
        Qm = np.mean(Qs, 0) * VSC + VMED                                   # CH quantiles in MWh, (n, 2, Q)
        rows = []
        for j, side in enumerate(SIDES):
            d = pd.DataFrame({"hk": Hte["hk"].values, "date": Hte["date"].values, "fold": k, "side": side,
                              "y": HY[te, j], col: np.mean([p[:, j] for p in P_cal], 0),
                              f"{col}_raw": np.mean([p[:, j] for p in P_raw], 0)})
            if variant in ("full", "ch_big"):
                d["clim"], d["persist"] = baselines(Htr, Hte, side)
                for qi, lv in enumerate(CFG["quantiles"]):
                    d[f"gnn_vmin_q{int(lv * 100):02d}"] = Qm[:, 0, qi]
                    d[f"gnn_vmax_q{int(lv * 100):02d}"] = Qm[:, 1, qi]
            rows.append(d)
        pf = pd.concat(rows, ignore_index=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pf.to_parquet(fpath, index=False)
        preds.append(pf)
        if variant == "full":
            np.save(OUT_DIR / f"att_{CFG['origin']}_fold{k:02d}.npy", np.mean(att_log[-len(CFG['seeds']):], 0))
            if wcov_log:
                np.save(OUT_DIR / f"wcov_{CFG['origin']}_fold{k:02d}.npy", np.mean(wcov_log[-len(CFG['seeds']):], 0))
        print(f"fold {k} finished in {time.time() - t_f:.0f}s")
    return pd.concat(preds, ignore_index=True)


PRED = run_variant(CFG["variants"][0])
for v in CFG["variants"][1:]:
    pv = run_variant(v)
    c = "gnn_" + v.replace("_", "")
    PRED = PRED.merge(pv[["hk", "side", c, f"{c}_raw"]], on=["hk", "side"], how="left", validate="one_to_one")
set_variant("full")

# %% Calibration (ewp30) and combination with the rq3b_13 models
hl = CFG["ewp_halflife_days"]
for c in [c[:-4] for c in PRED.columns if c.startswith("gnn") and c.endswith("_raw")]:
    PRED[f"{c}_ewp{hl}"] = pd.concat([ewp_calibrate(g, f"{c}_raw", hl, fallback=c) for _, g in PRED.groupby("side")])
prev = PREV_DIR / f"predictions_{CFG['origin']}.parquet"
ref = REF_DIR / f"predictions_{CFG['origin']}.parquet"
if prev.exists() or ref.exists():
    parts = []
    if ref.exists():                                  # thesis models (with continuous-intraday features), 2021-25
        r_ = pd.read_parquet(ref)
        r_["hk"] = pd.to_datetime(r_["hk"], utc=True)
        parts.append(r_[r_["hk"] < pd.Timestamp("2025-12-31 23:00", tz="UTC")])
    if prev.exists():                                 # rq3b_15b (without them), 2026 holdout
        p_ = pd.read_parquet(prev)
        p_["hk"] = pd.to_datetime(p_["hk"], utc=True)
        parts.append(p_[p_["hk"] >= pd.Timestamp("2025-12-31 23:00", tz="UTC")])
    P13 = pd.concat(parts, ignore_index=True).rename(columns={f"gnn_ewp{CFG['ewp_halflife_days']}": "gnn_ewp30_ref"})
    P13 = P13.drop_duplicates(["hk", "side"], keep="last")
    keep = [c for c in ["tft_ewp30", "lgbm_ewp30", "gnn_ewp30_ref", "ens3"] if c in P13]
    P13["hk"] = pd.to_datetime(P13["hk"], utc=True)
    PRED["hk"] = pd.to_datetime(PRED["hk"], utc=True)
    PRED = PRED.merge(P13[["hk", "side"] + keep], on=["hk", "side"], how="left", validate="one_to_one")
    if {"tft_ewp30", "lgbm_ewp30"} <= set(PRED.columns):
        PRED["ens3big"] = PRED[["tft_ewp30", "lgbm_ewp30", f"gnn_chbig_ewp{hl}"]].mean(axis=1)        # big model replaces the graph
        if "gnn_ewp30_ref" in PRED:
            PRED["ens4"] = PRED[["tft_ewp30", "lgbm_ewp30", "gnn_ewp30_ref", f"gnn_chbig_ewp{hl}"]].mean(axis=1)
    print("merged rq3b_13 predictions:", keep, "| missing after merge:", int(PRED[keep].isna().any(axis=1).sum()))
else:
    print(f"notice: {prev} not found - comparison with the TFT / LightGBM ensemble skipped")
PRED.to_parquet(OUT_DIR / f"predictions_{CFG['origin']}.parquet", index=False)

# %% Evaluation: Brier skill vs best baseline, paired tests, safe hours
MODELS = [m for m in ["ens4", "ens3big", "ens3", f"gnn_chbig_ewp{hl}", "gnn_ewp30_ref", "gnn_chbig", "tft_ewp30", "lgbm_ewp30"]
          if m in PRED]
BASES = ["clim", "persist"]
PERIODS = {"2021-25": (None, "2026-01-01"), "2021-22": (None, "2023-01-01"), "2023-25": ("2023-01-01", "2026-01-01"),
           "post-cap 2025": (CFG["cap_date"], "2026-01-01"), "2026 holdout": ("2026-01-01", None)}


def period(d, a, b):
    if a:
        d = d[d["date"] >= pd.Timestamp(a)]
    if b:
        d = d[d["date"] < pd.Timestamp(b)]
    return d


res, cmp, safe = [], [], []
PAIRS = [(a, b) for a, b in [(f"gnn_chbig_ewp{hl}", "gnn_ewp30_ref"), (f"gnn_chbig_ewp{hl}", "ens3"),
                             ("ens3big", "ens3"), ("ens4", "ens3"), (f"gnn_chbig_ewp{hl}", "tft_ewp30"),
                             (f"gnn_chbig_ewp{hl}", "gnn_chbig")] if a in PRED and b in PRED]
for side in SIDES:
    for per, (a, b) in PERIODS.items():
        d = period(PRED[PRED.side == side].dropna(subset=["y"]), a, b)
        if len(d) == 0 or d["y"].sum() == 0:
            continue
        mb = {bn: metrics(d["y"].values, d[bn].values) for bn in BASES}
        best = min(BASES, key=lambda bn: mb[bn]["brier"])
        for mn in MODELS + BASES:
            dd = d.dropna(subset=[mn])
            mm = metrics(dd["y"].values, dd[mn].values)
            row = dict(side=side, period=per, model=mn, n=len(dd), events=int(dd["y"].sum()), best_baseline=best,
                       bss_pct=100 * (1 - mm["brier"] / np.mean((dd[best] - dd["y"]) ** 2)), **mm)
            if mn in MODELS:
                lo, hi_ = day_bootstrap(dd, mn, best, CFG["bootstrap"])
                row.update(bss_ci_lo=100 * lo, bss_ci_hi=100 * hi_)
            res.append(row)
            if per in ("2021-25", "2026 holdout"):
                r = dd[mn].rank(method="first") / len(dd)
                for f in (0.5, 0.8):
                    low = r <= f
                    safe.append(dict(side=side, period=per, model=mn, safe_share=f,
                                     events_in_safe_pct=100 * dd.loc[low, "y"].sum() / dd["y"].sum(),
                                     event_rate_safe_pct=100 * dd.loc[low, "y"].mean(),
                                     event_rate_all_pct=100 * dd["y"].mean()))
        for A, B in PAIRS:
            dd = d.dropna(subset=[A, B])
            if len(dd) == 0:
                continue
            lo, hi_ = day_bootstrap(dd, A, B, CFG["bootstrap"])
            cmp.append(dict(side=side, period=per, model=A, vs=B,
                            skill_pct=100 * (1 - np.mean((dd[A] - dd["y"]) ** 2) / np.mean((dd[B] - dd["y"]) ** 2)),
                            ci_lo=100 * lo, ci_hi=100 * hi_))
RES, CMP, SAFE = pd.DataFrame(res), pd.DataFrame(cmp), pd.DataFrame(safe)
RES.to_csv(OUT_DIR / f"metrics_{CFG['origin']}.csv", index=False)
CMP.to_csv(OUT_DIR / f"comparisons_{CFG['origin']}.csv", index=False)
SAFE.to_csv(OUT_DIR / f"safe_hours_{CFG['origin']}.csv", index=False)
pd.set_option("display.width", 220)
print(RES[["side", "period", "model", "events", "bss_pct", "bss_ci_lo", "bss_ci_hi", "pr_auc", "roc_auc", "O/E"]].round(3).to_string(index=False))
print("\nPaired Brier skill (model over vs, %; CI excludes 0 = significant):")
print(CMP.round(2).to_string(index=False))
print("\nSafe hours: share of events inside the lowest-risk X % of hours (lower = better):")
print(SAFE.pivot_table(index=["side", "period", "model"], columns="safe_share", values="events_in_safe_pct").round(1).to_string())

# %% Interpretability: which neighbours the CH node attends to, which Swiss covariates it selects
att_files = sorted(OUT_DIR.glob(f"att_{CFG['origin']}_fold*.npy"))
if att_files:
    A = np.mean([np.load(f) for f in att_files], 0)
    print("final graph layer, attention of the CH node over senders (mean over test hours):")
    print(pd.Series(A, index=NODES).round(3).to_string())
w_files = sorted(OUT_DIR.glob(f"wcov_{CFG['origin']}_fold*.npy"))
if w_files:
    Wc = pd.Series(np.mean([np.load(f) for f in w_files], 0), index=cov_names).sort_values(ascending=False)
    Wc.to_csv(OUT_DIR / f"vsn_covariates_{CFG['origin']}.csv", header=["weight"])
    print(f"EPEX share of the CH covariate selection weight: {Wc[Wc.index.isin(epex_feats)].sum():.1%}")
    print("top 20 CH covariates:\n" + Wc.head(20).round(4).to_string())
print("outputs in", OUT_DIR)

# %% Stop the Colab runtime when everything has finished (saves compute units, e.g. overnight)
STOP_RUNTIME_AT_END = False                  # the driver notebook stops the runtime
if IN_COLAB and STOP_RUNTIME_AT_END:
    print("all cells done - outputs are on Drive; stopping the runtime in 60 s")
    time.sleep(60)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as e:                                       # e.g. not supported by the client
        print("could not stop the runtime automatically:", e)
