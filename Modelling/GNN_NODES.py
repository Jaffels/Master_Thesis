"""GNN_NODES: draw the RQ3b STGNN control-area graph (nodes, interconnector edges, CH attention).

Reads the graph definition written by Clean/build_gnn_inputs.py and the CH attention weights saved by
rq3b_14_stgnn.ipynb, and draws the network on approximate geographic positions:
  * nodes   = control areas from gnn_inputs_meta.json (CH = target, nodes with imbalance volume = labelled,
              nodes without = context, read from gnn_inputs.npz when available)
  * edges   = interconnectors (directed pairs in the meta file are merged into undirected edges)
  * CH edges are coloured and scaled by the final-layer attention of the CH node, mean over the folds
    (att_<origin>_fold*.npy); CH's self-attention is shown next to the node.

Output (in --out, default Modelling/Output/rq3b_14_stgnn):
  gnn_nodes_<origin>.svg / .png / .pdf    the figure
  gnn_nodes_<origin>_attention.csv        CH attention per node: mean, std, min, max over the folds
  gnn_nodes_<origin>_edges.csv            undirected edge list
plus a printed summary and a macOS notification at the end.

Note: CH can only attend to itself and its direct neighbours (non-neighbours are masked in GraphAttn), so
the zero weights of non-neighbours are by design, not learned.

Run from Master_Thesis with .venv active:
    python Modelling/GNN_NODES.py
    python Modelling/GNN_NODES.py --origin h1 --no-attention      # graph only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import run_utils as RU
except Exception:                                   # notification is optional
    RU = None

# approximate centroids of the control areas (lon, lat); IT = northern Italy (the zone bordering CH)
POS = {
    "CH": (8.2, 46.8), "DE": (10.4, 51.1), "FR": (2.6, 46.6), "IT": (10.8, 44.9), "AT": (14.3, 47.6),
    "BE": (4.6, 50.6), "NL": (5.5, 52.3), "CZ": (15.5, 49.8), "SI": (14.9, 46.1), "DK1": (9.2, 56.0),
}
C_TARGET = ("#FAEEDA", "#854F0B", "#633806")       # fill, edge, text
C_LABEL = ("#E1F5EE", "#0F6E56", "#085041")
C_CTX = ("#F1EFE8", "#5F5E5A", "#444441")
C_EDGE, C_ATT = "#C8C7C0", "#EF9F27"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--meta", type=Path, default=ROOT / "Clean/Data/views/gnn_inputs_meta.json")
    ap.add_argument("--npz", type=Path, default=None, help="gnn_inputs.npz (default: next to --meta)")
    ap.add_argument("--att-dir", type=Path, default=ROOT / "Modelling/Output/rq3b_14_stgnn")
    ap.add_argument("--out", type=Path, default=ROOT / "Modelling/Output/rq3b_14_stgnn")
    ap.add_argument("--origin", default="h1")
    ap.add_argument("--target", default="CH")
    ap.add_argument("--no-attention", action="store_true", help="draw the graph without attention weights")
    ap.add_argument("--dpi", type=int, default=300)
    return ap.parse_args()


def node_roles(nodes, meta, npz_path, target):
    """target / labelled (has imbalance volume) / context (no volume). Falls back to 'labelled' for all."""
    roles = {n: "labelled" for n in nodes}
    if npz_path and npz_path.exists() and "imb_vol" in meta.get("channels", []):
        iv = meta["channels"].index("imb_vol")
        X = np.load(npz_path, mmap_mode="r")["X"]
        for j, n in enumerate(nodes):
            col = np.asarray(X[:, j, iv], dtype=np.float32)
            roles[n] = "labelled" if np.isfinite(col).any() else "context"
    else:
        print(f"  note: {npz_path} not found -> node roles not checked (all drawn as labelled)")
    roles[target] = "target"
    return roles


def load_attention(att_dir, origin, nodes):
    files = sorted(att_dir.glob(f"att_{origin}_fold*.npy"))
    if not files:
        return None, 0
    A = np.stack([np.load(f) for f in files])
    if A.shape[1] != len(nodes):
        raise ValueError(f"attention has {A.shape[1]} entries, meta has {len(nodes)} nodes")
    return A, len(files)


def xy(n):
    lon, lat = POS[n]
    return lon * math.cos(math.radians(49.0)), lat         # equirectangular, scaled at ~49 N


def main():
    a = parse_args()
    meta = json.load(open(a.meta))
    nodes = meta["nodes"]
    missing = [n for n in nodes if n not in POS]
    if missing:
        sys.exit(f"no position for nodes {missing}: add them to POS")
    edges = sorted({tuple(sorted(e)) for e in meta["edges"]})
    npz = a.npz or a.meta.with_name("gnn_inputs.npz")
    roles = node_roles(nodes, meta, npz, a.target)

    A, nf = (None, 0) if a.no_attention else load_attention(a.att_dir, a.origin, nodes)
    att = dict(zip(nodes, A.mean(0))) if A is not None else None

    print(f"graph: {len(nodes)} nodes, {len(edges)} undirected edges ({len(meta['edges'])} directed in meta)")
    for r in ("target", "labelled", "context"):
        print(f"  {r:9s}: {', '.join(n for n in nodes if roles[n] == r) or '-'}")
    nb = sorted({b for e in edges for b in e if a.target in e and b != a.target})
    print(f"  {a.target} neighbours: {', '.join(nb)}")

    # ---------- figure
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    for u, v in edges:
        if att is not None and a.target in (u, v):
            continue
        (x1, y1), (x2, y2) = xy(u), xy(v)
        ax.plot([x1, x2], [y1, y2], color=C_EDGE, lw=1.0, zorder=1)
    if att is not None:
        wmax = max(att[n] for n in nb) or 1.0
        for n in nb:
            (x1, y1), (x2, y2) = xy(a.target), xy(n)
            ax.plot([x1, x2], [y1, y2], color=C_ATT, lw=1.5 + 3.5 * att[n] / wmax,
                    solid_capstyle="round", zorder=2)
            ax.annotate(f"{att[n]:.2f}", ((x1 + x2) / 2, (y1 + y2) / 2), xytext=(6, 4),
                        textcoords="offset points", fontsize=9, color="#5F5E5A", zorder=5)
    else:
        for n in nb:
            (x1, y1), (x2, y2) = xy(a.target), xy(n)
            ax.plot([x1, x2], [y1, y2], color=C_EDGE, lw=1.0, zorder=1)

    style = {"target": C_TARGET, "labelled": C_LABEL, "context": C_CTX}
    for n in nodes:
        f, e, t = style[roles[n]]
        x, y = xy(n)
        ax.scatter([x], [y], s=1400 if roles[n] == "target" else 1000, c=f, edgecolors=e,
                   linewidths=1.2, linestyle="--" if roles[n] == "context" else "-", zorder=3)
        ax.text(x, y, n, ha="center", va="center", fontsize=11, fontweight="medium", color=t, zorder=4)
    if att is not None:
        x, y = xy(a.target)
        ax.annotate(f"self {att[a.target]:.2f}", (x, y), xytext=(-24, -26), textcoords="offset points",
                    ha="right", fontsize=9, color="#5F5E5A")

    handles = [Line2D([], [], marker="o", ls="", ms=10, mfc=C_TARGET[0], mec=C_TARGET[1], label="Target node"),
               Line2D([], [], marker="o", ls="", ms=10, mfc=C_LABEL[0], mec=C_LABEL[1], label="Labelled node"),
               Line2D([], [], marker="o", ls="", ms=10, mfc=C_CTX[0], mec=C_CTX[1], label="Context node")]
    if att is not None:
        handles.append(Line2D([], [], color=C_ATT, lw=4, label=f"{a.target} attention weight"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=len(handles),
              frameon=False, fontsize=9)
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.axis("off")
    fig.tight_layout()

    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.out / f"gnn_nodes_{a.origin}{'_noatt' if att is None else ''}"
    for ext in ("svg", "png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=a.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    with open(f"{stem}_edges.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node_a", "node_b", "touches_target"])
        w.writerows([(u, v, a.target in (u, v)) for u, v in edges])
    if A is not None:
        with open(f"{stem}_attention.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["node", "role", "mean", "std", "min", "max", "n_folds"])
            for j, n in enumerate(nodes):
                w.writerow([n, roles[n], *(f"{v:.4f}" for v in (A[:, j].mean(), A[:, j].std(),
                                                             A[:, j].min(), A[:, j].max())), nf])
        print(f"\n{a.target} attention (final graph layer, {nf} folds, origin {a.origin}):")
        for j in np.argsort(-A.mean(0)):
            if A[:, j].mean() > 0:
                print(f"  {nodes[j]:4s} {A[:, j].mean():.3f}  (std {A[:, j].std():.3f}, "
                      f"range {A[:, j].min():.3f}-{A[:, j].max():.3f})")
        k = len(nb) + 1
        print(f"  uniform reference over self + {len(nb)} neighbours: {1 / k:.3f}")
    elif not a.no_attention:
        print(f"\n  no att_{a.origin}_fold*.npy in {a.att_dir} -> graph drawn without attention")

    print(f"\nsaved: {stem}.svg/.png/.pdf + csv")
    if RU is not None:
        RU.notify_mac("GNN_NODES", f"graph saved: {stem.name}", sound="Glass")


if __name__ == "__main__":
    main()
