"""
mantel_linguistico.py

Mantel test between the temporal-clustering distance of the 11 Wikipedia
editions and their linguistic distance (lexical and genealogical, from ASJP).

Question: are the linguistically closest editions also the closest in their
editing rhythm? Null hypothesis: there is no association.

Input (same folder as this script; the first group is produced by
clustering_referencia.py from the .txt files, the second by ling_distances.py):
    dist_clustering_<metric>_<mode>.csv
    ling_dist_lexical.csv, ling_dist_genealogical.csv

Output (same folder):
    mantel_resultados.csv        one test per row
    mantel_leave_one_out.csv     the same test dropping one edition at a time
    mantel_resumen.txt           text summary of all tests
    figuras/mantel_dispersion.pdf

Method:
  - Statistic: Spearman correlation between the 55 pairwise distances
    (Pearson is given as a reference). Spearman because the genealogical
    distances have many ties and the clustering distances are skewed.
  - Significance: permutation of the edition labels in one of the two
    matrices. The 55 pairs are NOT independent (each edition appears in 10),
    so an ordinary correlation test is not valid.
  - One-sided p-value (positive association) as the main result, because the
    hypothesis has a direction: closer in language <-> closer in rhythm.
    The two-sided p-value is also given.
  - With 11 editions the power is low: a non-significant result does NOT
    prove the absence of a relationship.

Usage:
    python3 mantel_linguistico.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = DATA_DIR / "figuras"

# =================================================================
# Parameters
# =================================================================
METRICS = ["edits", "editors"]
MODES = [("timing", "timing only (c)"),
         ("composition", "composition + timing (d)")]
LING = [("lexical", "ling_dist_lexical.csv", "Lexical (LDND)"),
        ("genealogical", "ling_dist_genealogical.csv", "Genealogical")]

N_PERM = 99_999          # permutations of the main test
N_PERM_LOO = 9_999       # permutations when one edition is dropped
SEED = 2026
NOTABLE = [("ES", "PT"), ("DE", "FR"), ("RU", "ZH")]   # pairs that are labelled


# =================================================================
# Mantel test
# =================================================================

def _prepare(M, ranks):
    """Symmetric matrix with its values replaced by ranks if requested.
    Permuting the labels of a rank matrix is equivalent to permuting the
    labels of the original one, so Spearman is obtained with the same
    machinery as Pearson."""
    if not ranks:
        return M.copy()
    n = M.shape[0]
    iu = np.triu_indices(n, 1)
    R = np.zeros((n, n))
    R[iu] = rankdata(M[iu])          # ties -> average rank
    return R + R.T


def mantel(A, B, n_perm, rng, ranks=True):
    """Mantel test between two n x n distance matrices.

    Args:
        A, B: symmetric distance matrices with the same label order.
        n_perm: number of random permutations of the edition labels.
        rng: numpy random Generator.
        ranks: if True the statistic is Spearman, otherwise Pearson.

    Returns:
        (r, p_one_sided, p_two_sided): observed correlation and permutation
        p-values (with the correction (1 + k) / (1 + n_perm)).
    """
    n = A.shape[0]
    iu = np.triu_indices(n, 1)
    Ar, Br = _prepare(A, ranks), _prepare(B, ranks)
    a = Ar[iu] - Ar[iu].mean()
    r_obs = _corr(a, Br[iu])
    # Each row of perms is one permutation of the labels.
    perms = np.argsort(rng.random((n_perm, n)), axis=1)
    vals = Br[perms[:, iu[0]], perms[:, iu[1]]]      # (n_perm, n_pairs)
    r_perm = _corr(a, vals)
    p_one = (1 + np.sum(r_perm >= r_obs)) / (1 + n_perm)
    p_two = (1 + np.sum(np.abs(r_perm) >= abs(r_obs))) / (1 + n_perm)
    return float(r_obs), float(p_one), float(p_two)


def _corr(a_centered, v):
    """Correlation of an already centred vector with one or several vectors v."""
    v = np.atleast_2d(v)
    vc = v - v.mean(axis=1, keepdims=True)
    num = vc @ a_centered
    den = np.sqrt((vc ** 2).sum(axis=1)) * np.sqrt((a_centered ** 2).sum())
    out = num / den
    return out if out.size > 1 else float(out[0])


# =================================================================
# Data reading
# =================================================================

def read_matrix(path, labels=None):
    """Read a distance matrix with headers; reorder it to `labels` if given."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path.name} in {DATA_DIR}. "
            "The clustering matrices are created by clustering_referencia.py; "
            "the linguistic ones by ling_distances.py.")
    M = pd.read_csv(path, index_col=0)
    if labels is not None:
        M = M.loc[labels, labels]
    A = M.values.astype(float)
    if not np.allclose(A, A.T):
        raise ValueError(f"{path.name} is not symmetric")
    return list(M.index), A


# =================================================================
# Analysis
# =================================================================

def main():
    rng = np.random.default_rng(SEED)
    rows, loo_rows, panels = [], [], {}

    for metric in METRICS:
        for mode, mode_title in MODES:
            labels, C = read_matrix(DATA_DIR / f"dist_clustering_{metric}_{mode}.csv")
            for ling, fname, ling_title in LING:
                _, L = read_matrix(DATA_DIR / fname, labels)
                rho, p1, p2 = mantel(C, L, N_PERM, rng, ranks=True)
                r, pr1, _ = mantel(C, L, N_PERM, rng, ranks=False)
                rows.append(dict(metric=metric, clustering=mode, linguistic=ling,
                                 n_pairs=len(labels) * (len(labels) - 1) // 2,
                                 spearman=rho, p_one_sided=p1, p_two_sided=p2,
                                 pearson=r, pearson_p_one_sided=pr1))
                panels[(metric, mode, ling)] = (C, L, labels, rho, p1)

                # Sensitivity: drop one edition at a time
                for i, dropped in enumerate(labels):
                    keep = [j for j in range(len(labels)) if j != i]
                    rho_i, p1_i, _ = mantel(C[np.ix_(keep, keep)],
                                            L[np.ix_(keep, keep)],
                                            N_PERM_LOO, rng, ranks=True)
                    loo_rows.append(dict(metric=metric, clustering=mode,
                                         linguistic=ling, dropped=dropped,
                                         spearman=rho_i, p_one_sided=p1_i))

    res = pd.DataFrame(rows)
    loo = pd.DataFrame(loo_rows)
    res.to_csv(DATA_DIR / "mantel_resultados.csv", index=False, float_format="%.6g")
    loo.to_csv(DATA_DIR / "mantel_leave_one_out.csv", index=False, float_format="%.6g")

    # ---- text summary
    lines = ["MANTEL TEST: temporal clustering distance vs linguistic distance",
             f"Spearman over 55 pairs; {N_PERM:,} permutations; seed {SEED}", ""]
    for _, r in res.iterrows():
        sub = loo[(loo.metric == r.metric) & (loo.clustering == r.clustering)
                  & (loo.linguistic == r.linguistic)]
        lines.append(
            f"{r.metric:<8} {r.clustering:<12} {r.linguistic:<13} "
            f"rho={r.spearman:+.3f}  p(one-sided)={r.p_one_sided:.4f}  "
            f"p(two-sided)={r.p_two_sided:.4f}  | Pearson={r.pearson:+.3f}  "
            f"| dropping one edition: rho {sub.spearman.min():+.3f}..{sub.spearman.max():+.3f}, "
            f"p {sub.p_one_sided.min():.3f}..{sub.p_one_sided.max():.3f}")
    text = "\n".join(lines)
    (DATA_DIR / "mantel_resumen.txt").write_text(text, encoding="utf-8")
    print(text)

    # ---- figure: scatter plots of the 55 distances
    OUT_DIR.mkdir(exist_ok=True)
    nrow, ncol = len(METRICS) * len(MODES), len(LING)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow),
                             squeeze=False)
    k = 0
    for metric in METRICS:
        for mode, mode_title in MODES:
            for c, (ling, _, ling_title) in enumerate(LING):
                ax = axes[k][c]
                C, L, labels, rho, p1 = panels[(metric, mode, ling)]
                iu = np.triu_indices(len(labels), 1)
                ax.scatter(L[iu], C[iu], s=14, alpha=0.7)
                for a, b in NOTABLE:
                    i, j = labels.index(a), labels.index(b)
                    ax.scatter(L[i, j], C[i, j], s=30, c="red", zorder=3)
                    ax.annotate(f"{a}-{b}", (L[i, j], C[i, j]), fontsize=7,
                                xytext=(3, 3), textcoords="offset points")
                ax.set_title(f"{metric}, {mode_title}\n{ling_title}: "
                             f"rho={rho:+.2f}, p={p1:.3f}", fontsize=8)
                ax.set_xlabel(f"{ling_title} distance", fontsize=8)
                ax.set_ylabel("Clustering distance", fontsize=8)
                ax.tick_params(labelsize=7)
            k += 1
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mantel_dispersion.pdf")
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'mantel_dispersion.pdf'}")


if __name__ == "__main__":
    main()
