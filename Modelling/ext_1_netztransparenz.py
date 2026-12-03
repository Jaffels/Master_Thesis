"""External data 1: German grid-control balance (NRV-Saldo) and imbalance prices from netztransparenz.de.

Series (15 min, UTC):
  NRV-Saldo betrieblich        operational balance, published a few minutes after each quarter-hour  -> h1 feature
  NRV-Saldo qualitaetsgesichert quality-checked balance (later revision, for checking only)
  reBAP qualitaetsgesichert     German imbalance price (published with a long delay -> d1 lag features only)
  ID-AEP                        German intraday price index used for reBAP

Needs a free API client from https://api-portal.netztransparenz.de (WebApi-Portal -> register -> create client):
    export NTP_CLIENT_ID=...   export NTP_CLIENT_SECRET=...

Run from Master_Thesis:
    python Modelling/ext_1_netztransparenz.py --start 2016-01-01 --end 2026-09-01
Writes Clean/Data/external/netztransparenz_<series>.parquet and a log next to it. Re-running skips finished months.
"""
from __future__ import annotations
import argparse, io, os, sys, time
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Clean" / "Data" / "external"
TOKEN_URL = "https://identity.netztransparenz.de/users/connect/token"
BASE = "https://ds.netztransparenz.de/api/v1/data"
SERIES = {
    "nrv_saldo_betrieblich": "NrvSaldo/NRVSaldo/Betrieblich",
    "nrv_saldo_qs": "NrvSaldo/NRVSaldo/Qualitaetsgesichert",
    "rebap_qs": "NrvSaldo/reBAP/Qualitaetsgesichert",
    "id_aep": "IdAep",
}


class Client:
    def __init__(self):
        self.cid, self.sec = os.environ.get("NTP_CLIENT_ID"), os.environ.get("NTP_CLIENT_SECRET")
        if not (self.cid and self.sec):
            sys.exit("Set NTP_CLIENT_ID and NTP_CLIENT_SECRET (api-portal.netztransparenz.de).")
        self.tok, self.t_exp = None, 0

    def token(self):
        if time.time() > self.t_exp - 120:
            r = requests.post(TOKEN_URL, data={"grant_type": "client_credentials", "client_id": self.cid,
                                               "client_secret": self.sec}, timeout=60)
            r.raise_for_status()
            j = r.json(); self.tok = j["access_token"]; self.t_exp = time.time() + int(j.get("expires_in", 3600))
        return self.tok

    def get(self, path, d0, d1):
        """The documentation gives dateFrom/dateTo but not whether they are path segments or query parameters;
        try the path form first (used by the other netztransparenz endpoints), then the query form."""
        h = {"Authorization": f"Bearer {self.token()}"}
        f = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S")
        for url, params in ((f"{BASE}/{path}/{f(d0)}/{f(d1)}", None),
                            (f"{BASE}/{path}", {"dateFrom": f(d0), "dateTo": f(d1)})):
            for attempt in range(4):
                r = requests.get(url, headers=h, params=params, timeout=120)
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(5 * (attempt + 1)); continue
                break
            if r.status_code == 200 and r.text.strip():
                return r.text
            last = f"{r.status_code} {r.text[:200]!r} ({url})"
        raise RuntimeError(last)


def parse(txt: str) -> pd.DataFrame:
    """CSV with ';' separator and German decimal commas. Builds ts_utc from Datum + von + Zeitzone."""
    df = pd.read_csv(io.StringIO(txt), sep=";", decimal=",", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    dcol = next(c for c in df.columns if c.lower().startswith("datum"))
    vcol = next(c for c in df.columns if "von" in c.lower() and c != dcol)
    zcol = next((c for c in df.columns if c.lower().startswith("zeitzone")), None)
    ts = pd.to_datetime(df[dcol].str.strip() + " " + df[vcol].str.strip(), dayfirst=True, errors="coerce")
    tz = df[zcol].str.strip().str.upper() if zcol else pd.Series("UTC", index=df.index)
    # UTC rows directly; CET/CEST rows shifted by their fixed offset (avoids DST ambiguity)
    off = tz.map({"UTC": 0, "CET": 1, "MEZ": 1, "CEST": 2, "MESZ": 2}).fillna(0).astype(int)
    df.insert(0, "ts_utc", (ts - pd.to_timedelta(off, unit="h")).dt.tz_localize("UTC"))
    for c in df.columns[1:]:
        x = pd.to_numeric(df[c].str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
        if x.notna().mean() > 0.5:
            df[c] = x
    return df.dropna(subset=["ts_utc"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01"); ap.add_argument("--end", default="2026-09-01")
    ap.add_argument("--series", default=",".join(SERIES))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cl, logf = Client(), open(OUT / "netztransparenz.log", "a")
    months = pd.date_range(a.start, a.end, freq="MS")
    for name in a.series.split(","):
        part = OUT / f"_parts_{name}"; part.mkdir(exist_ok=True)
        for m0 in months:
            fp = part / f"{m0:%Y-%m}.parquet"
            if fp.exists():
                continue
            m1 = min(m0 + pd.offsets.MonthBegin(1), pd.Timestamp(a.end))
            try:
                df = parse(cl.get(SERIES[name], m0, m1))
                df.to_parquet(fp)
                msg = f"{name} {m0:%Y-%m}: {len(df)} rows"
            except Exception as e:
                msg = f"{name} {m0:%Y-%m}: FAILED {e}"
            print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
            time.sleep(0.5)
        files = sorted(part.glob("*.parquet"))
        if files:
            D = pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates("ts_utc").sort_values("ts_utc")
            D.to_parquet(OUT / f"netztransparenz_{name}.parquet")
            print(f"== {name}: {len(D):,} rows, {D['ts_utc'].min()} .. {D['ts_utc'].max()}")


if __name__ == "__main__":
    main()
