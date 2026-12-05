"""Check script for the open items of ext_2_entsoe_neighbour_afrr.py (3 December 2026).

For each case it asks ENTSO-E for a few days of raw XML, saves the answer to Clean/Data/external/_check_afrr/ and
prints one line per TimeSeries: direction, mRID, businessType, market products, psrType, period range and points.
Read-only: it writes nothing else.

  1. FR: 17.1.F prices stop on 29 May 2024, no 12.3.E volumes at all.
  2. AT: prices stop on 1 Jul 2026, activated volumes on 30 Jun 2026.
  3. AT / IT North: several series per direction (the _2 / _3 columns).

Run from Master_Thesis:  python Modelling/check_entsoe_afrr_series.py
"""
from __future__ import annotations
import os, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Clean" / "Data" / "external" / "_check_afrr"
URL = "https://web-api.tp.entsoe.eu/api"
FR, AT, IT_NORD = "10YFR-RTE------C", "10YAT-APG------L", "10Y1001A1001A73I"

PRICE = {"documentType": "A84", "processType": "A16", "businessType": "A96"}
PRICE_NO_BT = {"documentType": "A84", "processType": "A16"}


def vol(pt):
    return {"documentType": "A24", "processType": pt}


CASES = [
    # 1. France after May 2024
    ("fr_price_2024-05_last_ok", PRICE, FR, "controlArea_Domain", "2024-05-27", "2024-05-30"),
    ("fr_price_2024-07", PRICE, FR, "controlArea_Domain", "2024-07-01", "2024-07-04"),
    ("fr_price_2025-06", PRICE, FR, "controlArea_Domain", "2025-06-02", "2025-06-05"),
    ("fr_price_2025-06_no_bt", PRICE_NO_BT, FR, "controlArea_Domain", "2025-06-02", "2025-06-05"),
    ("fr_price_2025-06_A67", {"documentType": "A84", "processType": "A67"}, FR, "controlArea_Domain", "2025-06-02", "2025-06-05"),
    ("fr_price_2025-06_A51", {"documentType": "A84", "processType": "A51"}, FR, "controlArea_Domain", "2025-06-02", "2025-06-05"),
    ("fr_vol_2025-06_A51", vol("A51"), FR, "area_Domain", "2025-06-02", "2025-06-05"),
    ("fr_vol_2025-06_A67", vol("A67"), FR, "area_Domain", "2025-06-02", "2025-06-05"),
    ("fr_vol_2025-06_A68", vol("A68"), FR, "area_Domain", "2025-06-02", "2025-06-05"),
    ("fr_vol_2025-06_A51_ctrl", vol("A51"), FR, "controlArea_Domain", "2025-06-02", "2025-06-05"),
    # 2. Austria from July 2026
    ("at_price_2026-06_last_ok", PRICE, AT, "controlArea_Domain", "2026-06-28", "2026-07-01"),
    ("at_price_2026-07", PRICE, AT, "controlArea_Domain", "2026-07-06", "2026-07-09"),
    ("at_price_2026-07_no_bt", PRICE_NO_BT, AT, "controlArea_Domain", "2026-07-06", "2026-07-09"),
    ("at_vol_2026-07_A51", vol("A51"), AT, "area_Domain", "2026-07-06", "2026-07-09"),
    ("at_vol_2026-07_A67", vol("A67"), AT, "area_Domain", "2026-07-06", "2026-07-09"),
    ("at_vol_2026-07_A68", vol("A68"), AT, "area_Domain", "2026-07-06", "2026-07-09"),
    # 3. Several series per direction
    ("at_price_2025-08", PRICE, AT, "controlArea_Domain", "2025-08-04", "2025-08-07"),
    ("at_vol_2022-06", vol("A51"), AT, "area_Domain", "2022-06-19", "2022-06-24"),
    ("it_price_2023-07", PRICE, IT_NORD, "controlArea_Domain", "2023-07-17", "2023-07-21"),
    ("it_price_2024-03", PRICE, IT_NORD, "controlArea_Domain", "2024-03-04", "2024-03-07"),
    ("it_vol_2024-03", vol("A51"), IT_NORD, "area_Domain", "2024-03-04", "2024-03-07"),
]


def local(e):
    return e.tag.split("}")[-1]


def child(e, name):
    return next((c.text for c in e.iter() if local(c) == name), "")


def describe(root):
    lines = [f"  doc: type={child(root, 'type')} process={child(root, 'process.processType')}"]
    for ts in (e for e in root if local(e) == "TimeSeries"):
        pers = [p for p in ts if local(p) == "Period"]
        starts = [child(p, "start") for p in pers]; ends = [child(p, "end") for p in pers]
        npts = sum(1 for p in pers for q in p if local(q) == "Point")
        meta = {k: child(ts, k) for k in ["mRID", "businessType", "flowDirection.direction", "standard_MarketProduct.marketProductType",
                                          "original_MarketProduct.marketProductType", "mktPSRType.psrType", "acquiring_Domain.mRID",
                                          "connecting_Domain.mRID", "type_MarketAgreement.type"]}
        meta = {k.split(".")[0]: v for k, v in meta.items() if v}
        res = child(pers[0], "resolution") if pers else ""
        lines.append(f"  ts {meta} | {len(pers)} periods {min(starts, default='')}..{max(ends, default='')} {res} | {npts} points")
    return lines


def main():
    key = os.environ.get("ENTSOE_API_KEY") or sys.exit("Set ENTSOE_API_KEY.")
    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    for name, params, code, dom, t0, t1 in CASES:
        p = dict(params, **{dom: code}, securityToken=key,
                 periodStart=t0.replace("-", "") + "0000", periodEnd=t1.replace("-", "") + "0000")
        r = requests.get(URL, params=p, timeout=120)
        (OUT / f"{name}.xml").write_bytes(r.content)
        head = f"{name}: HTTP {r.status_code}"
        try:
            root = ET.fromstring(r.content)
            if local(root) == "Acknowledgement_MarketDocument":
                lines = [f"{head} | {child(root, 'text')[:200]}"]
            else:
                lines = [head] + describe(root)
        except ET.ParseError:
            lines = [f"{head} | not XML: {r.text[:200]}"]
        for s in lines:
            print(s, flush=True)
        report += lines
        time.sleep(0.5)
    (OUT / "report.txt").write_text("\n".join(report) + "\n")
    print(f"\nReport: {OUT / 'report.txt'}")


if __name__ == "__main__":
    main()
