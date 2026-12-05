"""External data 2: aFRR activation prices and volumes of the neighbouring control areas (ENTSO-E).

For PICASSO members the aFRR price is the cross-border marginal price (CBMP) of the area, a real-time scarcity signal
for continental Europe. Accession: DE and AT 22 Jun 2022, IT 24 Jul 2023 (series from 19 Jul 2023), FR mid 2024.
Published shortly after each quarter-hour, so usable at the h1 origin with a 1 h lag.

Needs the ENTSO-E key:   export ENTSOE_API_KEY=...
Run from Master_Thesis:  pip install entsoe-py requests
                         python Modelling/ext_2_entsoe_neighbour_afrr.py --start 2019-01-01 --end 2026-09-01
Writes Clean/Data/external/entsoe_afrr_<zone>.parquet. Re-running skips finished months.

Sources (checked with Modelling/check_entsoe_afrr_series.py on 3 Dec 2026, report in Clean/Data/external/_check_afrr/)
  Prices   TR 17.1.F / IF aFRR 3.16, documentType A84, controlArea_Domain
           a16: processType A16, businessType A96, 15 min. Ends for FR on 29 May 2024 and for AT on 30 Jun 2026.
           a67: processType A67, 4-second CBMP. Asked for only in months where a16 has no data (FR from Jun 2024,
                AT from Jul 2026); aggregated here to the quarter-hour mean and max.
  Volumes  GL EB 12.3.E aggregated balancing energy bids, documentType A24, area_Domain; quantity = offered,
           secondaryQuantity = activated. a51 (processType A51, aFRR) and a67 (A67, central selection) are both
           asked for every month. (TR 17.1.E, documentType A83, is no longer served by the API.)
  Products Each series carries its market product: std = standard product (A01, the PICASSO product),
           orig = original product (A02), none = no product given (local series before accession).

Columns
  Raw, one per source x product x direction: price_<src>_<prod>_<up|down>, price_a67_std_<dir>_max,
  vol_<src>_<prod>_<activated|offered>_<dir>.
  Main series, chosen per day (rule in choose_daily):
    price_up/down, price_up_max/down_max (4-s max, only on a67 days), price_src
      priority a16_std > a16_none > a67_std > a16_orig; a source counts if it covers >= 50 % of the day,
      otherwise the most complete source. orig is used only when nothing else covers the day (IT North
      Apr 2024 - Nov 2025, where the standard product is not published).
    vol_activated_up/down, vol_offered_up/down, vol_src
      priority a51_std > a51_none > a67_std > a51_orig > a67_none; a source counts if activated_up covers >= 90 %
      of the day, otherwise the most complete source is taken. (AT from Jul 2026: a51 still has offered but no
      activated volumes, a67 has both.)

History: v1 used entsoe-py, whose 17.1.F parser reads only the first <Period> (about 24 rows a month) and which
drops the reason text of HTTP 400 answers. v2-v5 send and parse the requests here, moved volumes to 12.3.E and
pinned DE to the Amprion LU control area. v7: series coarser than 15 min (FR PT30M until Nov 2023) are
forward-filled to the quarter-hour, A67 is also asked for when a16 covers < 50 % of a month, prices use a 50 %
day-coverage rule with orig as last fallback; price parts in _parts_v7_*. v6 labels series by source and product instead of _2/_3 by arrival order
(the old suffixes meant different products in different months), adds the A67 sources and the main series.
See BruteForce/ENTSOE_neighbour_aFRR_Germany_area_note.md.
"""
from __future__ import annotations
import argparse, os, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Clean" / "Data" / "external"
URL = "https://web-api.tp.entsoe.eu/api"
CANDIDATES = {
    "de": ["DE_LU", "DE", "DE_AMPRION", "DE_AMP_LU", "DE_TENNET", "DE_TRANSNET", "DE_50HZ"],
    "at": ["AT"],
    "fr": ["FR"],
    "it_nord": ["IT_NORD", "IT"],
}
# Area code per zone found by the probe on 2026-12-03 (probe month 2024-03). Germany: data only under the Amprion
# LU control area (no data for DE_LU, DE, Amprion; TenneT has prices but no volumes).
PINNED = {"de": "DE_AMP_LU", "at": "AT", "fr": "FR", "it_nord": "IT_NORD"}
DIRECTION = {"A01": "up", "A02": "down"}
PRODUCT = {"standard_MarketProduct": "std", "original_MarketProduct": "orig"}
MAX_SAME_ERR = 3
PRICE_PRIORITY = ["a16_std", "a16_none", "a67_std", "a16_orig"]
PRICE_MIN_COVER = 0.5
VOL_PRIORITY = ["a51_std", "a51_none", "a67_std", "a51_orig", "a67_none"]
VOL_MIN_COVER = 0.9


class NoData(Exception):
    pass


def area_code(name):
    from entsoe.mappings import lookup_area
    return lookup_area(name).code


def request(key, params, t0, t1):
    """GET one document. Returns XML root; raises NoData for 'no matching data', RuntimeError with reason otherwise."""
    p = dict(params, securityToken=key, periodStart=f"{t0:%Y%m%d%H%M}", periodEnd=f"{t1:%Y%m%d%H%M}")
    for attempt in range(3):
        r = requests.get(URL, params=p, timeout=180)
        if r.status_code in (429, 503, 599) and attempt < 2:
            time.sleep(10 * (attempt + 1)); continue
        break
    root = ET.fromstring(r.content) if r.content.strip().startswith(b"<") else None
    if root is not None and root.tag.endswith("Acknowledgement_MarketDocument"):
        reason = " | ".join(e.text or "" for e in root.iter() if e.tag.endswith("text"))
        if "No matching data" in reason:
            raise NoData(reason)
        raise RuntimeError(f"HTTP {r.status_code}: {reason[:300]}")
    if r.status_code != 200 or root is None:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return root


def _local(e):
    return e.tag.split("}")[-1]


def parse(root, value_tags, prefix, business_type=None):
    """All TimeSeries x all Periods -> wide frame on the UTC quarter-hour.

    value_tags: {xml tag: column label}. Columns: <prefix>_<product>[_<label>]_<direction>.
    Sub-15-min series (the 4-s CBMP) become the quarter-hour mean and an extra <col>_max column.
    Curve type A03: an absent position repeats the previous point; a point without the value stays NaN.
    """
    pieces = {}
    for ts in (e for e in root if _local(e) == "TimeSeries"):
        meta = {_local(e): (e.text or "").strip() for e in ts if len(e) == 0}  # direct children only
        bt = meta.get("businessType")
        if business_type and bt and bt != business_type:
            continue
        dcode = meta.get("flowDirection.direction", "na")
        d = DIRECTION.get(dcode, dcode)
        prod = next((v for k, v in PRODUCT.items() if any(t.startswith(k) for t in meta)), "none")
        for per in (e for e in ts if _local(e) == "Period"):
            ti = next(e for e in per if _local(e) == "timeInterval")
            start = pd.Timestamp(next(e.text for e in ti if _local(e) == "start"))
            end = pd.Timestamp(next(e.text for e in ti if _local(e) == "end"))
            res = pd.Timedelta(next(e.text for e in per if _local(e) == "resolution"))
            idx = pd.date_range(start, end, freq=res, inclusive="left")
            pos, vals = [], {t: [] for t in value_tags}
            for pt in (e for e in per if _local(e) == "Point"):
                kids = {_local(c): c.text for c in pt}
                p = int(kids["position"])
                if p > len(idx):
                    continue
                pos.append(p - 1)
                for t in value_tags:
                    vals[t].append(float(kids[t]) if kids.get(t) is not None else np.nan)
            if not pos:
                continue
            order = np.argsort(pos); at = idx[np.asarray(pos)[order]]
            for t, label in value_tags.items():
                s = pd.Series(np.asarray(vals[t])[order], index=at).reindex(idx, method="ffill")
                col = f"{prefix}_{prod}" + (f"_{label}" if label else "") + f"_{d}"
                if res > pd.Timedelta("15min"):    # e.g. FR PT30M until Nov 2023: each value holds for its interval
                    q = pd.date_range(start, end, freq="15min", inclusive="left")
                    pieces.setdefault(col, []).append(s.reindex(q, method="ffill"))
                elif res < pd.Timedelta("15min"):
                    g = s.resample("15min")
                    pieces.setdefault(col, []).append(g.mean())
                    pieces.setdefault(col + "_max", []).append(g.max())
                else:
                    pieces.setdefault(col, []).append(s)
    if not pieces:
        raise NoData("document without matching TimeSeries")
    df = pd.DataFrame({c: pd.concat(v).groupby(level=0).first() for c, v in pieces.items()}).sort_index()
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC"); df.index.name = "ts_utc"
    return df


def fetch_price(key, code, t0, t1):
    """a16 15-min price; the 4-s A67 CBMP in addition when a16 covers less than half of the period
    (AT July 2026: a16 has 30 quarter-hours, then stops)."""
    a16 = None
    try:
        root = request(key, {"documentType": "A84", "processType": "A16", "businessType": "A96",
                             "controlArea_Domain": code}, t0, t1)
        a16 = parse(root, {"activation_Price.amount": ""}, "price_a16", business_type="A96")
        if len(a16) >= 0.5 * (t1 - t0) / pd.Timedelta("15min"):
            return "data", a16
    except NoData:
        pass
    except Exception as e:
        return "err", f"a16 {type(e).__name__}: {e}"[:400]
    # the 4-s CBMP is large (about 2.4 MB per day), so ask for it a week at a time
    frames = []
    for c0 in pd.date_range(t0, t1, freq="7D", inclusive="left"):
        c1 = min(c0 + pd.Timedelta(days=7), t1)
        try:
            root = request(key, {"documentType": "A84", "processType": "A67", "controlArea_Domain": code}, c0, c1)
            frames.append(parse(root, {"activation_Price.amount": ""}, "price_a67", business_type="A96"))
        except NoData:
            continue
        except Exception as e:
            return "err", f"a67 {c0:%Y-%m-%d} {type(e).__name__}: {e}"[:400]
    if frames:
        D = pd.concat(frames); D = D[~D.index.duplicated()]
        return "data", (D if a16 is None else pd.concat([a16, D], axis=1, sort=True))
    if a16 is not None:
        return "data", a16
    return "nodata", "a16 and a67 no data"


def fetch_vol(key, code, t0, t1):
    """12.3.E aggregated bids under A51 and A67; data if either has any."""
    frames, notes = [], []
    for pt in ("A51", "A67"):
        try:
            root = request(key, {"documentType": "A24", "processType": pt, "area_Domain": code}, t0, t1)
            frames.append(parse(root, {"secondaryQuantity": "activated", "quantity": "offered"}, f"vol_{pt.lower()}"))
        except NoData:
            notes.append(f"{pt} no data")
        except Exception as e:
            return "err", f"{pt} {type(e).__name__}: {e}"[:400]
    if frames:
        return "data", pd.concat(frames, axis=1)
    return "nodata", "; ".join(notes)


def pull(log, zone, label, part, months, end, fetch_month, retry_nodata=False):
    """Monthly loop with one part file per month; months on disk (data or .nodata marker) are skipped."""
    part.mkdir(exist_ok=True); last_err, same, skipped = None, 0, 0
    for m0 in months:
        fp = part / f"{m0:%Y-%m}.parquet"; fn = part / f"{m0:%Y-%m}.nodata"
        if fp.exists() or (fn.exists() and not retry_nodata):
            skipped += 1
            continue
        m1 = min(m0 + pd.offsets.MonthBegin(1), end)
        kind, x = fetch_month(m0, m1)
        if kind == "data":
            x.reset_index().to_parquet(fp); same, last_err = 0, None
            log(f"{zone} {label} {m0:%Y-%m}: {len(x)} rows, {sorted(x.columns)}")
        elif kind == "nodata":
            same, last_err = 0, None
            if m1 < pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=60):  # only mark months that are long past
                fn.write_text(x + "\n")
            log(f"{zone} {label} {m0:%Y-%m}: no data")
        else:
            same = same + 1 if x == last_err else 1; last_err = x
            log(f"{zone} {label} {m0:%Y-%m}: {x}")
            if same >= MAX_SAME_ERR:
                log(f"{zone} {label}: same error {same}x, stopped"); break
        time.sleep(0.3)
    if skipped:
        log(f"{zone} {label}: {skipped} months already on disk, skipped")
    files = sorted(part.glob("*.parquet"))
    if not files:
        return None
    D = pd.concat([pd.read_parquet(f) for f in files]).set_index("ts_utc")
    return D.groupby(level=0).first()


def choose_daily(D, kind, priority, fields, ref, min_cover):
    """Per local (Europe/Zurich) day, pick one source and copy its columns into the main columns.

    A source qualifies if its reference column covers >= min_cover of that day's quarter-hours
    (min_cover=0: any value). The first qualifying source in priority order wins; if none qualifies, the most
    complete source (ties: priority order). Returns main columns and a <kind>_src column.
    """
    srcs = [s for s in priority if f"{kind}_{s}_{ref}" in D.columns]
    out = pd.DataFrame(index=D.index)
    for f in fields:
        out[f"{kind}_{f}"] = np.nan
    out[f"{kind}_src"] = None
    if not srcs:
        return out
    day = D.index.tz_convert("Europe/Zurich").normalize()
    cover = pd.DataFrame({s: D[f"{kind}_{s}_{ref}"].notna().groupby(day).mean() for s in srcs})
    ok = (cover >= min_cover) if min_cover > 0 else (cover > 0)
    first_ok = ok.idxmax(axis=1).where(ok.any(axis=1))                 # first qualifying source in priority order
    most = cover.idxmax(axis=1).where(cover.max(axis=1) > 0)          # fallback: most complete
    best = first_ok.fillna(most)
    row_best = best.reindex(day).to_numpy()
    for s in srcs:
        m = row_best == s
        for f in fields:
            c = f"{kind}_{s}_{f}"
            if c in D.columns:
                out.loc[m, f"{kind}_{f}"] = D.loc[m, c].to_numpy()
    out[f"{kind}_src"] = row_best
    return out


def main():
    key = os.environ.get("ENTSOE_API_KEY") or sys.exit("Set ENTSOE_API_KEY.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01"); ap.add_argument("--end", default="2026-09-01")
    ap.add_argument("--zones", default=",".join(CANDIDATES)); ap.add_argument("--probe", default="2024-03-01")
    ap.add_argument("--reprobe", action="store_true", help="ignore PINNED and probe the area candidates")
    ap.add_argument("--retry-nodata", action="store_true", help="ask again for months marked .nodata")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); logf = open(OUT / "entsoe_afrr.log", "a")
    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()
    log(f"=== run v7 {pd.Timestamp.now():%Y-%m-%d %H:%M} {a.start}..{a.end} zones={a.zones}")
    end = pd.Timestamp(a.end, tz="UTC")
    months = pd.date_range(a.start, a.end, freq="MS", tz="UTC", inclusive="left")
    for zone in a.zones.split(","):
        area = None if a.reprobe else PINNED.get(zone)
        if area:
            log(f"{zone}: pinned area {area} (--reprobe to search again)")
        else:
            p0 = pd.Timestamp(a.probe, tz="UTC"); p1 = p0 + pd.Timedelta(days=3)
            for cand in CANDIDATES[zone]:
                kp, xp = fetch_price(key, area_code(cand), p0, p1)
                kv, xv = fetch_vol(key, area_code(cand), p0, p1)
                log(f"{zone} probe {cand}: price {kp if kp != 'data' else list(xp.columns)}; "
                    f"vol {kv if kv != 'data' else list(xv.columns)}")
                if kp == "data" and kv == "data":
                    area = cand; break
            if not area:
                log(f"{zone}: no area code has both prices and volumes, skipped"); continue
        code = area_code(area)
        P = pull(log, zone, "price", OUT / f"_parts_v7_afrr_price_{zone}", months, end,
                 lambda t0, t1: fetch_price(key, code, t0, t1), a.retry_nodata)
        V = pull(log, zone, "vol", OUT / f"_parts_v6_afrr_vol_{zone}", months, end,
                 lambda t0, t1: fetch_vol(key, code, t0, t1), a.retry_nodata)
        raw = [x for x in (P, V) if x is not None]
        if not raw:
            log(f"{zone}: nothing on disk"); continue
        D = pd.concat(raw, axis=1, sort=True)
        main_p = choose_daily(D, "price", PRICE_PRIORITY, ["up", "down", "up_max", "down_max"], "up",
                              PRICE_MIN_COVER)
        main_v = choose_daily(D, "vol", VOL_PRIORITY, ["activated_up", "activated_down", "offered_up", "offered_down"],
                              "activated_up", VOL_MIN_COVER)
        D = pd.concat([main_p, main_v, D], axis=1).reset_index()
        D.to_parquet(OUT / f"entsoe_afrr_{zone}.parquet")
        for k in ("price", "vol"):
            src = D.groupby(D[f"{k}_src"].fillna("-"))["ts_utc"].agg(["min", "max", "count"])
            for s, r in src.iterrows():
                if s != "-":
                    log(f"   {zone} {k} from {s}: {r['min']:%Y-%m-%d} .. {r['max']:%Y-%m-%d} ({r['count']:,} qh)")
        log(f"== {zone} ({area}): {len(D):,} rows {D.ts_utc.min()} .. {D.ts_utc.max()}, {len(D.columns) - 1} columns")


if __name__ == "__main__":
    main()
