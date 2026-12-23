# Mantel tests for temporal Wikipedia editing patterns

Code to test whether the temporal clustering of 11 Wikipedia language editions
is associated with three external distances between the editions: linguistic,
geographic and working hours. It accompanies the Supplementary Information of
the manuscript on temporal patterns of Wikipedia editing across languages.

This folder sits inside the main repository. The clustering is not
reimplemented here: `clustering_referencia.py` imports
`dendrogramas_dos_normalizaciones.py` from the parent folder, so that the
tensor, the normalisations and the Ward linkage are exactly those used for the
figures of the manuscript.

## What it does

1. Reproduces the two temporal clusterings of the main text (Ward linkage on
   Euclidean distances; timing only, and composition plus timing) and saves
   their 11 x 11 distance matrices, for edits and for editors.
2. Builds three external distances between the 11 editions:
   - **linguistic**: a lexical distance (simplified LDND) and a genealogical
     distance, from the ASJP database;
   - **geographic**: great-circle distance between the centroids of the
     countries associated with each language;
   - **working hours**: absolute difference in average weekly hours worked per
     employed person between those countries (ILO).
3. Runs a Mantel test (Spearman correlation, permutation p-values) between
   each clustering distance matrix and each external distance over the 55
   pairs of editions.

## Files

| File | Role |
|---|---|
| `ling_distances.py` | Lexical and genealogical distances from ASJP |
| `clustering_referencia.py` | Reference clusterings and their distance matrices (imports the module of the parent folder) |
| `mantel_linguistico.py` | Mantel test, linguistic distances |
| `mapa_paises.py` | Country centroids and the map of the geographic reference |
| `mantel_geografico.py` | Mantel test, geographic distances |
| `mantel_horas.py` | Mantel test, working hours (ILO) |
| `lists.txt` | ASJP v21 database, input of `ling_distances.py` |
| `countries_110m.geojson` | The 11 countries, from Natural Earth 1:110m admin-0 countries (public domain) |
| `centroides_paises.csv` | Country centroids, output of `mapa_paises.py` |
| `modelised_HOW_2EMP_SEX_NB_A-...csv`, `surveys_HOW_TEMP_SEX_NB_A-...csv` | ILOSTAT exports used by `mantel_horas.py` |

`mantel_linguistico.py`, `mantel_geografico.py` and `mantel_horas.py` are
independent of each other. Each needs the `dist_clustering_*.csv` files
produced by `clustering_referencia.py`. The statistical functions (`_prepare`,
`mantel`, `_corr`, `read_matrix`) are the same in the three, copied unchanged,
so that each script can be run on its own.

## Requirements

Python 3.9 or later and the packages `numpy`, `pandas`, `scipy`, `matplotlib`
and `scikit-learn`:

```
python3 -m pip install numpy pandas scipy matplotlib scikit-learn
```

`mapa_paises.py` also needs `shapely`, `pyproj` and `basemap`:

```
python3 -m pip install shapely pyproj basemap
```

## Input data

Inputs are read from the **same folder as each script**, with two exceptions
that come from the parent folder: the module `dendrogramas_dos_normalizaciones.py`
and the data it reads (the editing `.txt` files or the cached tensors
`tensor_cat_<metric>.csv`).

- **Editing data** (parent folder): one text file per edition, named
  `<code>.txt` or `<code>_*.txt`, with one edit per line:
  `title user <unix_timestamp> ['category1', 'category2', ...]`.
  These files are not included in this repository.
  <!-- TODO: add where to obtain them -->
- **ASJP database v21** (this folder): `lists.txt`, included unchanged. It is
  the file `raw/lists.txt` of the Zenodo archive, DOI
  [10.5281/zenodo.16736409](https://doi.org/10.5281/zenodo.16736409).
- **Country polygons** (this folder): `countries_110m.geojson`, included.
- **Centroids** (this folder): `centroides_paises.csv`, included. It is the
  output of `mapa_paises.py`, so `mantel_geografico.py` can be run without it.
- **ILOSTAT exports** (this folder), two CSV files with labels, included
  unchanged as downloaded from ILOSTAT on 21 December 2026:
  - `modelised_HOW_2EMP_SEX_NB_A-filtered-2026-12-21.csv`: ILOSTAT
    dataset `HOW_2EMP_SEX_NB_A` (average weekly hours actually worked per
    employed person by sex, ILO modelled estimates, annual). Used for the test.
  - `surveys_HOW_TEMP_SEX_NB_A-20261221T2321.csv`: ILOSTAT dataset
    `HOW_TEMP_SEX_NB_A` (average weekly hours actually worked per employed
    person by sex, annual), survey-based. Only used to fill a reference table.
    It does not cover China, Japan or Saudi Arabia.

## Usage

Run the scripts from this folder:

```
python3 ling_distances.py
python3 clustering_referencia.py
python3 mantel_linguistico.py

python3 mapa_paises.py        # optional: regenerates the centroids and the map
python3 mantel_geografico.py

python3 mantel_horas.py
```

`ling_distances.py` and `clustering_referencia.py` are independent of each
other, and the three Mantel scripts need the files they produce.
`mantel_geografico.py` also needs `centroides_paises.csv`, which is included and
can be regenerated with `mapa_paises.py`. `clustering_referencia.py` builds the temporal tensor from the
`.txt` files the first time and caches it in the parent folder. Use
`--recompute` to rebuild it:

```
python3 clustering_referencia.py --recompute
```

## Outputs

| Script | Output |
|---|---|
| `ling_distances.py` | `ling_lists_used.csv`, `ling_dist_lexical.csv`, `ling_dist_genealogical.csv`, `figuras/ling_distancias.pdf` |
| `clustering_referencia.py` | `dist_clustering_<metric>_<mode>.csv`, `linkage_<metric>_<mode>.csv`, `clustering_referencia.txt`, `figuras/clustering_referencia.pdf` |
| `mantel_linguistico.py` | `mantel_resultados.csv`, `mantel_leave_one_out.csv`, `mantel_resumen.txt`, `figuras/mantel_dispersion.pdf` |
| `mapa_paises.py` | `centroides_paises.csv`, `figuras/mapa_paises.pdf` |
| `mantel_geografico.py` | `geo_dist_km.csv`, `mantel_geografico_resultados.csv`, `mantel_geografico_resumen.txt`, `figuras/mantel_geografico_dispersion.pdf` |
| `mantel_horas.py` | `horas_trabajo.csv`, `tabla_horas_referencia.csv`, `horas_dist.csv`, `mantel_horas_resultados.csv`, `mantel_horas_resumen.txt`, `figuras/mantel_horas_dispersion.pdf` |

Here `<metric>` is `edits` or `editors`, and `<mode>` is `timing` (timing only)
or `composition` (composition plus timing).

## Method notes

- **Lexical distance.** 40-item ASJP lists, unsuffixed list of each standard
  language. LDND is our own simplified implementation, not the original ASJP
  programme: normalised Levenshtein distance, minimum over synonyms, divided by
  the mean distance between words with different meanings. Values can slightly
  exceed 1.
- **Genealogical distance.** One minus the fraction of classification levels
  shared from the root, relative to the deeper lineage. Most pairs take the
  value 1, so its resolution is low.
- **Geographic distance.** Each edition is represented by one country, and the
  distance is the great-circle distance between the centroids of the
  countries. The centroid is computed in an equal-area projection (Lambert
  azimuthal equal area centred on the country) and transformed back to
  longitude and latitude. French Guiana is excluded from France.
- **Working hours.** Average over 2005-2010 of the ILO modelled series
  (sex = Total). Some yearly values of that series are observed and the rest
  are estimated by the ILO model, so the distance depends on those estimates.
- **Mantel test.** Spearman correlation over the 55 pairs; significance by
  permuting the edition labels (99,999 permutations, fixed seed); one-sided
  p-value (positive association) as the main result, two-sided and Pearson also
  reported. With 11 editions the power is low, so a non-significant result does
  not prove the absence of an association.

## References

ASJP database, version 21. S. Wichmann, E. W. Holman, C. H. Brown,
M. S. Dryer and Z. Ran (eds.). Zenodo, 2025.
DOI: 10.5281/zenodo.16736409.

Natural Earth, 1:110m Cultural Vectors, Admin 0 - Countries. Public domain.
https://www.naturalearthdata.com

ILOSTAT, International Labour Organization. https://ilostat.ilo.org
