#!/usr/bin/env python3
"""ext_4b_probe_gaps.py - why are ENTSO-E 17.1.H imbalance volumes empty for NL (Jan 2020 - Feb 2024)
and IT (Jul 2018 - Dec 2021)?

For one week in each gap it asks ENTSO-E twice:
  raw    : the raw API response (EntsoeRawClient) -> is there any XML with data points at all?
  parsed : the pandas client used by ext_4 -> does entsoe-py turn it into rows?
and tries alternative area codes (Italian bidding zones / macro zones). Outcomes:
  raw has points, parsed empty  -> parser problem: data exists, ext_4 needs a raw fallback
  raw empty for every code      -> genuinely not published on the Transparency Platform
  another code has data         -> pull that code instead
Writes Clean/Data/external/entsoe_imbalance_volumes/probe_gaps.csv. Needs ENTSOE_API_KEY.

Run from the repo root:  python Modelling/ext_4b_probe_gaps.py
"""
from __future__ import annotations

import io
import os
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient, EntsoeRawClient
from entsoe.exceptions import NoMatchingDataError

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Clean" / "Data" / "external" / "entsoe_imbalance_volumes" / "probe_gaps.csv"
TZ = "Europe/Zurich"
WEEKS = {
    "NL": ["2019-11-04", "2020-06-01", "2022-03-07", "2023-06-05", "2024-04-01"],   # first/last = known good
    "IT": ["2018-05-07", "2019-03-04", "2020-06-01", "2021-06-07", "2022-03-07"],
}
CODES = {
    "NL": ["NL"],
    "IT": ["IT", "IT_NORD", "IT_CNOR", "IT_CSUD", "IT_SUD", "IT_CALA", "IT_SICI", "IT_SARD",
           "IT_MACRO_NORTH", "IT_MACRO_SOUTH"],
}


def raw_points(raw) -> tuple[int, int, str]:
    """(number of XML documents, number of <Point> elements, first 120 chars) of a raw response."""
    if raw is None:
        return 0, 0, ""
    if isinstance(raw, (bytes, bytearray)) and raw[:2] == b"PK":
        docs = []
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for n in z.namelist():
                docs.append(z.read(n).decode("utf-8", "replace"))
    else:
        docs = [raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)]
    pts = sum(d.count("<Point>") for d in docs)
    return len(docs), pts, docs[0][:120].replace("\n", " ") if docs else ""


def main() -> None:
    key = os.environ.get("ENTSOE_API_KEY")
    if not key:
        sys.exit("Set ENTSOE_API_KEY in the environment first.")
    rc = EntsoeRawClient(api_key=key, timeout=60)      # no timeout by default: a stuck request blocks forever
    pc = EntsoePandasClient(api_key=key, timeout=60)
    done = set()
    if OUT.exists():                                   # resume: skip combinations already probed
        prev = pd.read_csv(OUT, dtype=str)
        done = set(zip(prev["code"], prev["week"]))
    rows = []
    for country, weeks in WEEKS.items():
        for code in CODES[country]:
            for w in weeks:
                if (code, w) in done:
                    continue
                start = pd.Timestamp(w, tz=TZ)
                end = start + pd.Timedelta(days=7)
                r = dict(country=country, code=code, week=w)
                try:
                    raw = rc.query_imbalance_volumes(code, start=start, end=end)
                    r["raw_docs"], r["raw_points"], r["raw_head"] = raw_points(raw)
                except NoMatchingDataError:
                    r.update(raw_docs=0, raw_points=0, raw_head="no matching data")
                except Exception as e:  # noqa: BLE001  (invalid code, HTTP error, ...)
                    r.update(raw_docs=-1, raw_points=-1, raw_head=repr(e)[:120])
                try:
                    df = pc.query_imbalance_volumes(code, start=start, end=end)
                    r["parsed_rows"] = 0 if df is None else len(df)
                except NoMatchingDataError:
                    r["parsed_rows"] = 0
                except Exception as e:  # noqa: BLE001
                    r["parsed_rows"] = -1
                    r["parsed_err"] = repr(e)[:120]
                rows.append(r)
                print(f"{country} {code:15s} {w}: raw points {r['raw_points']:>6}, parsed rows {r['parsed_rows']:>5}"
                      + (f"  [{r['raw_head']}]" if r["raw_points"] in (0, -1) else ""), flush=True)
                OUT.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([r]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                time.sleep(0.5)
    res = pd.read_csv(OUT)
    print("\nraw <Point> count per code and week (-1 = request error):")
    print(res.pivot_table(index=["country", "code"], columns="week", values="raw_points", aggfunc="first").to_string())
    print(f"\nwritten: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
