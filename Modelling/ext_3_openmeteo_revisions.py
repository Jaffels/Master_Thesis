"""External data 3: archived weather forecasts and forecast revisions from Open-Meteo (Previous Runs API).

For each point and hour the API returns the forecast valid at that hour from the run ~0, 1 and 2 days earlier
(variables x, x_previous_day1, x_previous_day2). The revision x - x_previous_day1 is the weather news that arrived
after the day-ahead auction, a proxy for the forecast errors that balance groups had not hedged on day-ahead
(Hirth & Ziegenhagen, 2015).

Ex-ante caveat: "previous_day0" is the latest run, which can be issued up to ~6 h before the hour plus the
publication delay. At the h1 origin use only x_previous_day1 (issued >= 24 h earlier) and the revision of
x_previous_day1 vs x_previous_day2, or shift the day0 value by >= 6 h when building features.

No key needed (free for non-commercial use, CC BY 4.0).
Run from Master_Thesis:   python Modelling/ext_3_openmeteo_revisions.py --start 2021-01-01 --end 2026-08-31
Writes Clean/Data/external/openmeteo_prevruns.parquet (one row per hour and point).
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Clean" / "Data" / "external"
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
POINTS = {                       # solar, wind and load centres that drive CH and neighbour imbalances
    "ch_plateau": (47.05, 7.60), "ch_zurich": (47.38, 8.54), "ch_valais": (46.23, 7.36), "ch_ticino": (46.20, 8.95),
    "de_north_wind": (54.10, 9.00), "de_east_wind": (52.80, 13.00), "de_south_solar": (48.40, 10.90),
    "fr_centre": (47.00, 2.50), "it_po_valley": (45.30, 10.00), "at_east": (48.10, 16.40),
}
VARS = ["temperature_2m", "shortwave_radiation", "wind_speed_100m", "cloud_cover"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01"); ap.add_argument("--end", default="2026-08-31")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); part = OUT / "_parts_openmeteo"; part.mkdir(exist_ok=True)
    hourly = ",".join(v + s for v in VARS for s in ("", "_previous_day1", "_previous_day2"))
    for name, (lat, lon) in POINTS.items():
        for y0 in pd.date_range(a.start, a.end, freq="QS"):          # one request per point and quarter
            fp = part / f"{name}_{y0:%Y-%m}.parquet"
            if fp.exists():
                continue
            y1 = min(y0 + pd.offsets.QuarterBegin(1, startingMonth=1) - pd.Timedelta(days=1), pd.Timestamp(a.end))
            p = dict(latitude=lat, longitude=lon, hourly=hourly, start_date=f"{y0:%Y-%m-%d}", end_date=f"{y1:%Y-%m-%d}",
                     timezone="UTC", wind_speed_unit="ms")
            for att in range(5):
                r = requests.get(URL, params=p, timeout=120)
                if r.status_code == 429:
                    time.sleep(60 * (att + 1)); continue
                break
            if r.status_code != 200:
                print(f"{name} {y0:%Y-%m}: FAILED {r.status_code} {r.text[:200]}"); continue
            h = r.json()["hourly"]
            df = pd.DataFrame(h).rename(columns={"time": "ts_utc"})
            df["ts_utc"] = pd.to_datetime(df["ts_utc"]).dt.tz_localize("UTC"); df.insert(1, "point", name)
            df.to_parquet(fp); print(f"{name} {y0:%Y-%m}: {len(df)} h, non-null d1 share "
                                     f"{df['wind_speed_100m_previous_day1'].notna().mean():.2f}", flush=True)
            time.sleep(1.0)
    D = pd.concat([pd.read_parquet(f) for f in sorted(part.glob("*.parquet"))], ignore_index=True)
    D.to_parquet(OUT / "openmeteo_prevruns.parquet")
    print(f"== {len(D):,} rows, {D['ts_utc'].min()} .. {D['ts_utc'].max()}, points {D['point'].nunique()}")


if __name__ == "__main__":
    main()
