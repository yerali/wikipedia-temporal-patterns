"""
mantel_horas.py

Mantel test between the temporal-clustering distance of the 11 Wikipedia
editions and the difference in average weekly working hours between their
reference countries (ILO modelled estimates).

Working-hours distance between two editions = absolute difference, in hours
per week, of the average weekly hours actually worked per employed person
(sex = Total), averaged over 2005-2010. The source is the ILOSTAT indicator
"Average weekly hours actually worked per employed person by sex". Only the
ILO modelled series covers all 11 countries; some of its yearly values are
observed (flag "Real value") and the rest are estimated by the model.

Two raw ILOSTAT exports are read (CSV with labels, downloaded unchanged):
    modelised_HOW_2EMP_SEX_NB_A-filtered-2026-12-21.csv
        dataset "... -- ILO modelled estimates - Annual" (HOW_2EMP_SEX_NB_A).
        Used for the Mantel test.
    surveys_HOW_TEMP_SEX_NB_A-20261221T2321.csv
        dataset "... by sex - Annual" (HOW_TEMP_SEX_NB_A), survey based, one
        (latest) year per country. Not used in the test; it only fills the
        reference table. China, Japan and Saudi Arabia are not in it.

Question: do editions whose countries work similar hours also have similar
editing rhythms? Null hypothesis: there is no association.

The test is the same as the one used for the linguistic and geographic
distances (Spearman correlation over the 55 pairs, significance by
permutation of the edition labels, one-sided p-value as the main result,
two-sided and Pearson given as a reference). The functions `_prepare`,
`mantel`, `_corr` and `read_matrix` are copied unchanged from
mantel_linguistico.py so that this script is self-contained.

Input (same folder as this script):
    dist_clustering_<metric>_<mode>.csv    (produced by clustering_referencia.py)
    modelised_HOW_2EMP_SEX_NB_A-filtered-2026-12-21.csv
    surveys_HOW_TEMP_SEX_NB_A-20261221T2321.csv

Output (same folder):
    horas_trabajo.csv                      hours per edition used in the test
    tabla_horas_referencia.csv             modelled vs survey values (table)
    horas_dist.csv                         |difference in hours| (11x11)
    mantel_horas_resultados.csv            one test per row
    mantel_horas_resumen.txt               text summary
    figuras/mantel_horas_dispersion.pdf

Usage:
    python3 mantel_horas.py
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

N_PERM = 99_999          # permutations of the main test
SEED = 2026
NOTABLE = [("ES", "PT"), ("DE", "FR"), ("RU", "ZH")]   # pairs that are labelled

MODELLED_FILE = "modelised_HOW_2EMP_SEX_NB_A-filtered-2026-12-21.csv"
SURVEY_FILE = "surveys_HOW_TEMP_SEX_NB_A-20261221T2321.csv"
YEAR_FROM, YEAR_TO = 2005, 2010          # period averaged in the modelled series

# Edition -> country name as written in ILOSTAT. Editions are language
# communities; the country is the primary region of the language (Table 1).
EDITION_COUNTRY = {
    "AR": "Saudi Arabia", "DE": "Germany", "ES": "Spain", "FR": "France",
    "HU": "Hungary", "IT": "Italy", "JA": "Japan", "PT": "Portugal",
    "RU": "Russian Federation", "VI": "Viet Nam", "ZH": "China",
}


# =================================================================
# Mantel test (same code as in mantel_linguistico.py)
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
            "The clustering matrices are created by clustering_referencia.py.")
    M = pd.read_csv(path, index_col=0)
    if labels is not None:
        M = M.loc[labels, labels]
    A = M.values.astype(float)
    if not np.allclose(A, A.T):
        raise ValueError(f"{path.name} is not symmetric")
    return list(M.index), A


def _read_ilo(filename):
    """Read an ILOSTAT export (CSV with labels) keeping sex = Total."""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing {filename} in {DATA_DIR}.")
    d = pd.read_csv(path, encoding="utf-8-sig")
    d = d[d["sex.label"] == "Total"]
    return d[d["ref_area.label"].isin(EDITION_COUNTRY.values())]


def load_hours():
    """Weekly hours per edition: modelled mean 2005-2010 and latest survey.

    Returns a DataFrame indexed by edition with the columns country,
    hours_per_week (modelled mean, used in the test), period, n_years_real
    (years of the period flagged "Real value"), survey_hours, survey_year.
    """
    mod = _read_ilo(MODELLED_FILE)
    mod = mod[mod["time"].between(YEAR_FROM, YEAR_TO)]

    srv = _read_ilo(SURVEY_FILE)
    srv = srv[~srv["source.label"].str.startswith("ILO - Modelled")]

    rows = []
    for ed, country in EDITION_COUNTRY.items():
        m = mod[mod["ref_area.label"] == country]
        n_years = YEAR_TO - YEAR_FROM + 1
        if len(m) != n_years or m["time"].nunique() != n_years:
            raise ValueError(f"{country}: expected {n_years} modelled years, "
                             f"found {len(m)}")
        s = srv[srv["ref_area.label"] == country]
        if len(s) > 1:
            raise ValueError(f"{country}: more than one survey row")
        rows.append(dict(
            edition=ed, country=country,
            hours_per_week=round(m["obs_value"].mean(), 2),
            period=f"{YEAR_FROM}-{YEAR_TO}",
            n_years_real=int((m["obs_status.label"] == "Real value").sum()),
            survey_hours=float(s["obs_value"].iloc[0]) if len(s) else np.nan,
            survey_year=int(s["time"].iloc[0]) if len(s) else np.nan))
    return pd.DataFrame(rows).set_index("edition")


def main():
    rng = np.random.default_rng(SEED)

    # ---- working-hours distance matrix, in the label order of the clustering files
    table = load_hours()
    table[["country", "hours_per_week", "period", "n_years_real"]].to_csv(
        DATA_DIR / "horas_trabajo.csv")
    table[["country", "hours_per_week", "n_years_real",
           "survey_hours", "survey_year"]].rename(
        columns={"hours_per_week": "modelled_2005_2010"}).to_csv(
        DATA_DIR / "tabla_horas_referencia.csv")
    labels, _ = read_matrix(DATA_DIR / f"dist_clustering_{METRICS[0]}_{MODES[0][0]}.csv")
    hours = table.loc[labels, "hours_per_week"].astype(float)
    G = np.abs(hours.values[:, None] - hours.values[None, :])
    pd.DataFrame(G, index=labels, columns=labels).to_csv(
        DATA_DIR / "horas_dist.csv", float_format="%.2f")

    # ---- Mantel tests
    rows, panels = [], {}
    for metric in METRICS:
        for mode, mode_title in MODES:
            lab, C = read_matrix(DATA_DIR / f"dist_clustering_{metric}_{mode}.csv", labels)
            rho, p1, p2 = mantel(C, G, N_PERM, rng, ranks=True)
            r, pr1, _ = mantel(C, G, N_PERM, rng, ranks=False)
            rows.append(dict(metric=metric, clustering=mode,
                             n_pairs=len(lab) * (len(lab) - 1) // 2,
                             spearman=rho, p_one_sided=p1, p_two_sided=p2,
                             pearson=r, pearson_p_one_sided=pr1))
            panels[(metric, mode)] = (C, rho, p1)

    res = pd.DataFrame(rows)
    res.to_csv(DATA_DIR / "mantel_horas_resultados.csv", index=False,
               float_format="%.6g")

    # ---- text summary
    lines = ["MANTEL TEST: temporal clustering distance vs working-hours distance",
             f"Spearman over 55 pairs; {N_PERM:,} permutations; seed {SEED}", ""]
    for _, r in res.iterrows():
        lines.append(f"{r.metric:<8} {r.clustering:<12} "
                     f"rho={r.spearman:+.3f}  p(one-sided)={r.p_one_sided:.4f}  "
                     f"p(two-sided)={r.p_two_sided:.4f}  | Pearson={r.pearson:+.3f}")
    lines += ["", "Difference in weekly hours (h) of the highlighted pairs:"]
    for a, b in NOTABLE:
        lines.append(f"  {a}-{b}: {G[labels.index(a), labels.index(b)]:.2f}")
    text = "\n".join(lines)
    (DATA_DIR / "mantel_horas_resumen.txt").write_text(text, encoding="utf-8")
    print(text)

    # ---- figure: scatter plots of the 55 distances
    OUT_DIR.mkdir(exist_ok=True)
    nrow, ncol = 2, 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow),
                             squeeze=False)
    iu = np.triu_indices(len(labels), 1)
    k = 0
    for metric in METRICS:
        for mode, mode_title in MODES:
            ax = axes[k // ncol][k % ncol]
            C, rho, p1 = panels[(metric, mode)]
            ax.scatter(G[iu], C[iu], s=14, alpha=0.7)
            for a, b in NOTABLE:
                i, j = labels.index(a), labels.index(b)
                ax.scatter(G[i, j], C[i, j], s=30, c="red", zorder=3)
                ax.annotate(f"{a}-{b}", (G[i, j], C[i, j]), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
            ax.set_title(f"{metric}, {mode_title}\nrho={rho:+.2f}, p={p1:.3f}",
                         fontsize=8)
            ax.set_xlabel("Difference in weekly working hours (h)", fontsize=8)
            ax.set_ylabel("Clustering distance", fontsize=8)
            ax.tick_params(labelsize=7)
            k += 1
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mantel_horas_dispersion.pdf")
    plt.close(fig)
    print(f"Saved: {OUT_DIR / 'mantel_horas_dispersion.pdf'}")


if __name__ == "__main__":
    main()
