"""External data 2: aFRR activation prices and volumes of the neighbouring control areas (ENTSO-E 17.1.F / 17.1.E).

For PICASSO members (DE from Oct 2021, AT from Jun 2022, FR, IT later) the 17.1.F aFRR price is the cross-border
marginal price (CBMP) of the area, i.e. a real-time scarcity signal for continental Europe. Published shortly after
each quarter-hour (Transparency Regulation Art. 17: at most 1 h), so usable at the h1 origin with a 1 h lag.

Needs the ENTSO-E key:   export ENTSOE_API_KEY=...
Run from Master_Thesis:  pip install entsoe-py
                         python Modelling/ext_2_entsoe_neighbour_afrr.py --start 2019-01-01 --end 2026-09-01
Writes Clean/Data/external/entsoe_afrr_<zone>.parquet. Re-running skips finished months.

The area code that ENTSO-E accepts for balancing data differs by country (bidding zone vs control area), so each
zone tries a list of candidates on one probe month and logs which one worked.
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Clean" / "Data" / "external"
CANDIDATES = {
    "de": ["DE_LU", "DE_AMPRION", "DE_TENNET", "DE_TRANSNET", "DE_50HZ"],
    "at": ["AT"],
    "fr": ["FR"],
    "it_nord": ["IT_NORD", "IT"],
}


def flat(x, zone):
    """entsoe-py returns a DataFrame (or Series) with columns per direction / product; flatten to ts_utc + cols."""
    df = x.to_frame() if isinstance(x, pd.Series) else x.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(c) for c in col if str(c) != "") for col in df.columns]
    df.columns = [f"{zone}_afrr_{str(c).strip().lower().replace(' ', '_').replace('[', '').replace(']', '')}" for c in df.columns]
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC"); df.index.name = "ts_utc"
    return df.reset_index()


def fetch(cl, area, t0, t1):
    out = []
    try:  # 17.1.F prices of activated balancing energy, aFRR
        p = cl.query_activated_balancing_energy_prices(area, start=t0, end=t1, process_type="A16", business_type="A96")
        out.append(("price", p))
    except Exception as e:
        out.append(("price_err", str(e)[:150]))
    try:  # 17.1.E activated balancing energy volumes, aFRR (method name differs between entsoe-py versions)
        fn = getattr(cl, "query_activated_balancing_energy", None)
        if fn is not None:
            v = fn(area, start=t0, end=t1, business_type="A96")
            out.append(("vol", v))
    except Exception as e:
        out.append(("vol_err", str(e)[:150]))
    return out


def main():
    try:
        from entsoe import EntsoePandasClient
    except ImportError:
        sys.exit("pip install entsoe-py")
    key = os.environ.get("ENTSOE_API_KEY") or sys.exit("Set ENTSOE_API_KEY.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01"); ap.add_argument("--end", default="2026-09-01")
    ap.add_argument("--zones", default=",".join(CANDIDATES)); ap.add_argument("--probe", default="2024-03-01")
    a = ap.parse_args()
    cl = EntsoePandasClient(api_key=key)
    OUT.mkdir(parents=True, exist_ok=True); logf = open(OUT / "entsoe_afrr.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    for zone in a.zones.split(","):
        p0 = pd.Timestamp(a.probe, tz="UTC"); area = None
        for cand in CANDIDATES[zone]:
            res = dict(fetch(cl, cand, p0, p0 + pd.Timedelta(days=3)))
            ok = "price" in res and len(res["price"]) > 0
            log(f"{zone} probe {cand}: {'OK' if ok else res.get('price_err', 'empty')}")
            if ok:
                area = cand; break
        if area is None:
            log(f"{zone}: no area code worked, skipped"); continue
        part = OUT / f"_parts_afrr_{zone}"; part.mkdir(exist_ok=True)
        for m0 in pd.date_range(a.start, a.end, freq="MS", tz="UTC"):
            fp = part / f"{m0:%Y-%m}.parquet"
            if fp.exists():
                continue
            m1 = min(m0 + pd.offsets.MonthBegin(1), pd.Timestamp(a.end, tz="UTC"))
            res = fetch(cl, area, m0, m1); frames = []
            for kind, x in res:
                if kind in ("price", "vol") and len(x):
                    f = flat(x, zone); f.columns = ["ts_utc"] + [c + ("_vol" if kind == "vol" else "") for c in f.columns[1:]]
                    frames.append(f.set_index("ts_utc"))
                elif kind.endswith("_err"):
                    log(f"{zone} {m0:%Y-%m} {kind}: {x}")
            if frames:
                pd.concat(frames, axis=1).reset_index().to_parquet(fp)
                log(f"{zone} {m0:%Y-%m}: {sum(len(f) for f in frames)} rows")
            time.sleep(0.3)
        files = sorted(part.glob("*.parquet"))
        if files:
            D = pd.concat([pd.read_parquet(f) for f in files]).groupby("ts_utc").first().reset_index()
            D.to_parquet(OUT / f"entsoe_afrr_{zone}.parquet")
            log(f"== {zone} ({area}): {len(D):,} rows, cols {list(D.columns)[1:8]}")


if __name__ == "__main__":
    main()
