import pandas as pd, numpy as np, glob, os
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



base=os.path.expanduser("~/mnt/Master_Thesis/Clean/Data/external/entsoe_imbalance_volumes/raw")
rows=[]
for a in ["CH","DE_LU","DE_50HZ","DE_AMPRION","DE_TENNET","DE_TRANSNET","IT","NL"]:
    fs=sorted(glob.glob(f"{base}/{a}/*.parquet"))
    d=pd.concat([pd.read_parquet(f) for f in fs])["Imbalance Volume"]
    d.index=pd.DatetimeIndex(d.index).tz_convert("UTC")
    rows.append(pd.DataFrame({"area":a,"timestamp":d.index,"net":d.values,"res":15.0}))
net=pd.concat(rows,ignore_index=True)
out=composite(net)
for a,g in out.groupby("area"):
    y=g.timestamp.dt.year.value_counts().sort_index()
    print(a, g.timestamp.min().date(), g.timestamp.max().date(), "QH per year:", dict(y))
