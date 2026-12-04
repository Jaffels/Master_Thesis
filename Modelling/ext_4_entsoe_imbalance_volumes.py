#!/usr/bin/env python3
"""ext_4_entsoe_imbalance_volumes.py

ENTSO-E 17.1.H imbalance volumes for Switzerland and neighbouring control areas,
native resolution (15 min where published), from 2015 onwards. Feeds the pooled
multi-country TFT pretraining for RQ3b.

Steps (run from the repo root):
    python Modelling/ext_4_entsoe_imbalance_volumes.py probe
    python Modelling/ext_4_entsoe_imbalance_volumes.py pull  [--areas CH AT ...] [--start 2015-01] [--end 2026-12] [--force]
    python Modelling/ext_4_entsoe_imbalance_volumes.py build

probe : tests every candidate area code on one week in 2015/2017/2019/2022/2025 and
        records rows, resolution and columns -> probe.csv. Use it to pick the areas.
pull  : downloads month by month into raw/<area>/<YYYY-MM>.parquet. Every request is
        logged in manifest.csv (ok / empty / error), so an empty series can be told
        apart from a failed request. Existing month files are never overwritten
        unless --force is given; re-running only fetches what is missing or failed.
build : combines the raw files into one long table (timestamp, area, variable, value,
        resolution_min), timestamps as interval start in Europe/Zurich. No resampling:
        some areas publish 30/60 min in early years; that is handled in the model views.

Needs the ENTSO-E key in the environment variable ENTSOE_API_KEY (never hard-code it).
Check the sign convention and units (MWh per period vs MW) of each area against the
Swissgrid Energy Overview before using the values as a target.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Clean" / "Data" / "external" / "entsoe_imbalance_volumes"
RAW = OUT / "raw"
MANIFEST = OUT / "manifest.csv"
PROBE = OUT / "probe.csv"
TZ = "Europe/Zurich"

# Germany is published per TSO control area and/or for the bidding zone, depending on
# the period (bidding-zone split on 1 Oct 2018) -> probe all variants and keep what has data.
CANDIDATES = [
    "CH", "AT", "FR", "BE", "NL",
    "DE_LU", "DE_AT_LU", "DE_50HZ", "DE_AMPRION", "DE_TENNET", "DE_TRANSNET",
    "IT", "IT_NORD",
    # Italy publishes 17.1.H by macro zone from Jul 2018 to Dec 2021 (national 'IT' is empty then;
    # ext_4b_probe_gaps.py, 4 Dec 2026)
    "IT_MACRO_NORTH", "IT_MACRO_SOUTH",
]
DEFAULT_AREAS = ["CH", "AT", "FR", "BE", "NL", "DE_LU", "DE_AT_LU"]
PROBE_WEEKS = ["2015-03-02", "2017-03-06", "2019-03-04", "2022-03-07", "2025-03-03"]
MANIFEST_FIELDS = ["requested_at", "area", "month", "status", "rows", "resolution_min", "error"]


# ----------------------------------------------------------------------------- helpers
def log(msg: str, fh=None) -> None:
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def get_client() -> EntsoePandasClient:
    key = os.environ.get("ENTSOE_API_KEY")
    if not key:
        sys.exit("Set ENTSOE_API_KEY in the environment first.")
    return EntsoePandasClient(api_key=key, timeout=60)   # a hung request raises after 60 s and is retried


def query(client, area: str, start: pd.Timestamp, end: pd.Timestamp, retries: int = 4):
    """Return a DataFrame, or None if ENTSO-E has no data. Raises after the last retry."""
    for attempt in range(retries):
        try:
            df = client.query_imbalance_volumes(area, start=start, end=end)
            if df is None or len(df) == 0:
                return None
            if isinstance(df, pd.Series):
                df = df.to_frame()
            df.columns = [
                " | ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns
            ]
            return df
        except NoMatchingDataError:
            return None
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * 2 ** attempt)  # 5, 10, 20 s; ENTSO-E limit is 400 requests/min


def resolution_min(index: pd.DatetimeIndex) -> float | None:
    if len(index) < 2:
        return None
    diffs = pd.Series(index.sort_values()).diff().dropna().dt.total_seconds() / 60
    return float(diffs.mode().iloc[0])


def read_manifest() -> pd.DataFrame:
    if MANIFEST.exists():
        return pd.read_csv(MANIFEST, dtype=str)
    return pd.DataFrame(columns=MANIFEST_FIELDS)


def append_manifest(row: dict) -> None:
    new = not MANIFEST.exists()
    with MANIFEST.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def write_metadata(step: str, args: argparse.Namespace, started: dt.datetime) -> None:
    import entsoe

    meta = {
        "script": Path(__file__).name,
        "step": step,
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "started": started.isoformat(timespec="seconds"),
        "finished": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "entsoe_py": getattr(entsoe, "__version__", "unknown"),
    }
    (OUT / f"metadata_{step}_{started:%Y%m%d_%H%M%S}.json").write_text(json.dumps(meta, indent=2))


# ----------------------------------------------------------------------------- steps
def probe(args, fh) -> None:
    client = get_client()
    rows = []
    for area in CANDIDATES:
        for week in PROBE_WEEKS:
            start = pd.Timestamp(week, tz=TZ)
            end = start + pd.Timedelta(days=7)
            try:
                df = query(client, area, start, end)
                status = "ok" if df is not None else "empty"
                err = ""
            except Exception as e:  # noqa: BLE001
                df, status, err = None, "error", repr(e)[:300]
            rows.append({
                "area": area,
                "week": week,
                "status": status,
                "rows": 0 if df is None else len(df),
                "resolution_min": None if df is None else resolution_min(df.index),
                "columns": "" if df is None else "; ".join(df.columns),
                "error": err,
            })
            log(f"probe {area:12s} {week}: {status} ({rows[-1]['rows']} rows)", fh)
    res = pd.DataFrame(rows)
    res.to_csv(PROBE, index=False)
    summary = res.pivot(index="area", columns="week", values="rows")
    log("Rows per probe week (0 = no data):\n" + summary.to_string(), fh)


def pull(args, fh) -> None:
    client = get_client()
    manifest = read_manifest()
    done = set()
    if not args.force and len(manifest):
        last = manifest.groupby(["area", "month"]).tail(1)
        done = {(a, m) for a, m, s in zip(last.area, last.month, last.status) if s in ("ok", "empty")}

    now = pd.Timestamp.now(tz=TZ)
    months = pd.period_range(args.start, args.end, freq="M")
    for area in args.areas:
        (RAW / area).mkdir(parents=True, exist_ok=True)
        for m in months:
            key = (area, str(m))
            path = RAW / area / f"{m}.parquet"
            if not args.force and (path.exists() or key in done):
                continue
            start = pd.Timestamp(m.start_time).tz_localize(TZ)
            end = min(pd.Timestamp((m + 1).start_time).tz_localize(TZ), now.floor("D"))
            if start >= end:
                continue
            row = {"requested_at": dt.datetime.now().isoformat(timespec="seconds"),
                   "area": area, "month": str(m), "rows": 0, "resolution_min": "", "error": ""}
            try:
                df = query(client, area, start, end)
                if df is None:
                    row["status"] = "empty"
                else:
                    df = df[(df.index >= start) & (df.index < end)]
                    df.to_parquet(path)
                    row.update(status="ok", rows=len(df), resolution_min=resolution_min(df.index))
            except Exception as e:  # noqa: BLE001
                row.update(status="error", error=repr(e)[:300])
            append_manifest(row)
            log(f"pull {area:10s} {m}: {row['status']} ({row['rows']} rows)", fh)


def build(args, fh) -> None:
    frames = []
    for area_dir in sorted(p for p in RAW.iterdir() if p.is_dir()):
        files = sorted(area_dir.glob("*.parquet"))
        if not files:
            continue
        df = pd.concat([pd.read_parquet(f) for f in files])
        df.index = pd.DatetimeIndex(df.index).tz_convert(TZ)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        # resolution per calendar month (areas switch from 60/30 to 15 min over time)
        diffs = pd.Series(df.index, index=df.index).diff().dt.total_seconds() / 60
        res = diffs.groupby(df.index.to_period("M")).transform(
            lambda s: s.mode().iloc[0] if s.notna().any() else float("nan")
        )
        long = (
            df.rename_axis("timestamp")
            .reset_index()
            .melt(id_vars="timestamp", var_name="variable", value_name="value")
        )
        long["area"] = area_dir.name
        long["resolution_min"] = long["timestamp"].map(res.groupby(level=0).first())
        frames.append(long)
        log(f"build {area_dir.name}: {len(df)} timestamps, {df.index.min()} to {df.index.max()}", fh)
    if not frames:
        sys.exit("No raw files found; run 'pull' first.")
    out = pd.concat(frames, ignore_index=True)[
        ["timestamp", "area", "variable", "value", "resolution_min"]
    ]
    target = OUT / "imbalance_volumes_long.parquet"
    out.to_parquet(target, index=False)
    log(f"Wrote {len(out):,} rows to {target.relative_to(ROOT)}", fh)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("probe").set_defaults(func=probe)
    p = sub.add_parser("pull")
    p.add_argument("--areas", nargs="+", default=DEFAULT_AREAS, choices=CANDIDATES)
    p.add_argument("--start", default="2015-01")
    p.add_argument("--end", default=f"{dt.date.today():%Y-%m}")
    p.add_argument("--force", action="store_true", help="re-download months already on disk")
    p.set_defaults(func=pull)
    sub.add_parser("build").set_defaults(func=build)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now()
    with (OUT / f"log_{args.step}_{started:%Y%m%d_%H%M%S}.txt").open("w") as fh:
        log(f"{Path(__file__).name} {args.step}", fh)
        args.func(args, fh)
    write_metadata(args.step, args, started)


if __name__ == "__main__":
    main()
