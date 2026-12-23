"""
clustering_referencia.py

Reproduces, from the raw .txt files, the two temporal clusterings of
Figs. 5 and 6 (panels c and d) and stores what is needed to:
  (1) compare them with the published ones;
  (2) feed the Mantel test (mantel_linguistico.py).

It reuses dendrogramas_dos_normalizaciones.py (tensor, block mask,
normalisations and Ward linkage) so that the computation is EXACTLY the
same and there are no two definitions that could diverge.

Correspondence with the manuscript:
    mode "timing"       -> panels (c), timing only
    mode "composition"  -> panels (d), composition + timing

Input:
    dendrogramas_dos_normalizaciones.py   in the PARENT folder of this script
                                          (the same module used for the main
                                          figures, imported as it is)
    the .txt files of the 11 editions, or the cache tensor_cat_<metric>.csv,
    in the same folder as that module (the parent folder), because the
    module looks for them there

Output (the folder of THIS script, so that the Mantel scripts find them):
    figuras/clustering_referencia.pdf      the 4 dendrograms, with fusion heights
    dist_clustering_<metric>_<mode>.csv    Euclidean distances (11x11)
    linkage_<metric>_<mode>.csv            Ward fusions, with their members
    clustering_referencia.txt              text log (no need to read it)

Usage:
    python3 clustering_referencia.py
    python3 clustering_referencia.py --recompute     (rebuilds the tensor from the .txt files)
"""

import sys
from pathlib import Path

# The module with the tensor and the normalisations lives in the parent folder.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster
from scipy.spatial.distance import pdist, squareform

from dendrogramas_dos_normalizaciones import (
    LANGUAGES, METRICS, KS, load_tensor, block_mask, normalise, ward,
)

# Outputs go next to this script (not next to the imported module).
DATA_DIR = HERE
OUT_DIR = HERE / "figuras"

MODES = [("timing", "(c) timing only"),
         ("composition", "(d) composition + timing")]
LABELS = [lang.upper() for lang in LANGUAGES]


def merges_table(Z):
    """Convert scipy's linkage matrix into a readable table: for each
    fusion, which editions lie on each side and at what height they join."""
    n = len(LABELS)
    members = {i: [LABELS[i]] for i in range(n)}
    rows = []
    for step, (a, b, height, size) in enumerate(Z):
        left, right = members[int(a)], members[int(b)]
        members[n + step] = left + right
        rows.append(dict(step=step + 1, left="+".join(left),
                         right="+".join(right), height=float(height),
                         size=int(size)))
    return pd.DataFrame(rows)


def describe(metric, title, Z, D):
    """Text description of one clustering, to compare with the published one."""
    table = merges_table(Z)
    root = table["height"].iloc[-1]
    leaves = dendrogram(Z, labels=LABELS, no_plot=True,
                        distance_sort="descending")["ivl"]
    lines = [f"=== {metric} - {title} ===",
             f"  leaf order (as in the dendrogram): {' '.join(leaves)}",
             f"  root height: {root:.4g}",
             "  -- fusions (from lowest to highest height) --"]
    for _, r in table.iterrows():
        lines.append(f"     {r['step']:>2}  {r['left']} | {r['right']}"
                     f"   height {r['height']:.4g}   ({r['height'] / root:.2f} of the root)")
    # Pairs that join directly (two single editions): this is what is
    # compared in Fig. 7.
    pairs = table[~table["left"].str.contains(r"\+") & ~table["right"].str.contains(r"\+")]
    lines.append("  -- pairs that join directly (height relative to the root) --")
    for _, r in pairs.iterrows():
        lines.append(f"     {r['left']}-{r['right']}: {r['height'] / root:.2f}")
    for k in KS:
        lab = fcluster(Z, k, criterion="maxclust")
        groups = [" ".join(l for l, c in zip(LABELS, lab) if c == g)
                  for g in sorted(set(lab))]
        lines.append(f"  -- cuts at k={k}: " + " | ".join(groups))
    # Internal check: the first Ward fusion between two leaves must equal
    # their Euclidean distance.
    a, b = int(Z[0, 0]), int(Z[0, 1])
    assert np.isclose(Z[0, 2], D[a, b]), "The first fusion does not match the Euclidean distance"
    lines.append("")
    return lines


def plot_dendrograms(all_Z):
    """Draw the 4 dendrograms with the fusion heights annotated, as in
    panels (c) and (d) of Figs. 5 and 6, so they can be compared by eye.
    Rows: edits and editors. Columns: (c) timing only and (d) composition + timing."""
    fig, axes = plt.subplots(len(METRICS), len(MODES), figsize=(14, 4.6 * len(METRICS)),
                             squeeze=False)
    for r, metric in enumerate(METRICS):
        for c, (mode, title) in enumerate(MODES):
            ax = axes[r][c]
            d = dendrogram(all_Z[(metric, mode)], labels=LANGUAGES, ax=ax,
                           distance_sort="descending", leaf_rotation=90,
                           leaf_font_size=9)
            for ic, dc, col in zip(d["icoord"], d["dcoord"], d["color_list"]):
                x, y = 0.5 * sum(ic[1:3]), dc[1]
                if y > 0:
                    ax.plot(x, y, "o", ms=3, c=col)
                    ax.annotate(f"{y:.3g}", (x, y), xytext=(0, -8),
                                textcoords="offset points", va="top",
                                ha="center", fontsize=6)
            ax.set_title(f"{metric} - {title}", fontsize=10, loc="left")
            ax.set_ylabel("Distance", fontsize=9)
    fig.tight_layout()
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "clustering_referencia.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    recompute = "--recompute" in sys.argv[1:]
    report = ["REFERENCE CLUSTERINGS - tensor 11 x 13 x 168, Ward + Euclidean", ""]
    all_Z = {}
    for metric in METRICS:
        T = load_tensor(metric, recompute=recompute)
        mask = block_mask(T)
        report.append(f"[{metric}] (edition, category) blocks excluded or empty: "
                      f"{int((~mask).sum())} of {mask.size}")
        report.append("")
        for mode, title in MODES:
            X = normalise(T, mode, mask)
            Z = ward(X)
            all_Z[(metric, mode)] = Z
            D = squareform(pdist(X, "euclidean"))
            pd.DataFrame(D, index=LABELS, columns=LABELS).to_csv(
                DATA_DIR / f"dist_clustering_{metric}_{mode}.csv",
                float_format="%.10g")
            merges_table(Z).to_csv(DATA_DIR / f"linkage_{metric}_{mode}.csv",
                                   index=False, float_format="%.10g")
            report += describe(metric, title, Z, D)

    plot_dendrograms(all_Z)
    # The text is kept only as a log; the comparison is done with the PDF.
    (DATA_DIR / "clustering_referencia.txt").write_text("\n".join(report),
                                                         encoding="utf-8")


if __name__ == "__main__":
    main()
