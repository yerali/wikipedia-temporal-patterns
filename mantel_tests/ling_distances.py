"""
ling_distances.py

Linguistic distances between the 11 Wikipedia language editions, computed
from the ASJP database (Automated Similarity Judgment Program).

Two distances are computed for every pair of editions:
  - lexical: a simplified LDND (Levenshtein distance, normalised and divided)
    over the 40-item ASJP basic-vocabulary lists;
  - genealogical: based on the ASJP language classification (family tree).

Input (same folder as this script):
    lists.txt   -> ASJP v21 database (raw/lists.txt inside the Zenodo zip)

Output (same folder; the PDF goes to figuras/):
    ling_lists_used.csv          ASJP list used for each edition
    ling_dist_lexical.csv        lexical LDND distance (11x11)
    ling_dist_genealogical.csv   genealogical distance (11x11)
    figuras/ling_distancias.pdf  heat maps of both matrices

Design decisions (documented so that they can be justified):
  - One list per language: the unsuffixed ASJP list.
  - Only the 40 ASJP items shared by all lists (the 100-item lists contain
    them), so that all languages are compared on the same words.
  - LDN/LDND is our own simplified implementation of the ASJP programme,
    not the original programme (see comments in `segments`).

Usage:
    python3 ling_distances.py
"""
import csv
import re
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent
FIG_DIR = DATA_DIR / "figuras"

# Wikipedia edition -> ASJP list (the unsuffixed list of each language)
ASJP_LIST = {
    "AR": "STANDARD_ARABIC",
    "DE": "STANDARD_GERMAN",
    "ES": "SPANISH",
    "FR": "FRENCH",
    "HU": "HUNGARIAN",
    "IT": "ITALIAN",
    "JA": "JAPANESE",
    "PT": "PORTUGUESE",
    "RU": "RUSSIAN",
    "VI": "VIETNAMESE",
    "ZH": "MANDARIN",
}
EDITIONS = sorted(ASJP_LIST)  # same alphabetical order as in the manuscript


def find_file(pattern):
    """Locate the input file in the script's folder (exactly one match expected)."""
    hits = sorted(DATA_DIR.glob(pattern))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"Expected exactly one file '{pattern}' in {DATA_DIR}; "
            f"found: {[h.name for h in hits]}"
        )
    return hits[0]


def read_asjp(path, wanted):
    """Read only the requested lists.

    Returns {name: (classification, {item: [words]})}, where `classification`
    is the comma-separated family path and `item` is the ASJP item number.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    wanted = set(wanted)
    out = {}
    for i, line in enumerate(lines):
        if "{" not in line or not line.endswith("}"):
            continue  # not a list header
        name = line.split("{")[0]
        if name not in wanted:
            continue
        # Genealogical classification: first chain (before '@'), after '|'
        classification = line.split("{")[1][:-1].split("|")[1].split("@")[0]
        items = {}
        j = i + 2  # line i+1 holds the list metadata
        while j < len(lines) and re.match(r"^\d+\s", lines[j]):
            num, rest = lines[j].split(None, 1)
            if "\t" in rest:
                words = rest.split("\t", 1)[1].replace("//", "")
                items[int(num)] = [w.strip() for w in words.split(",") if w.strip()]
            j += 1
        out[name] = (classification, items)
    missing = wanted - set(out)
    if missing:
        raise ValueError(f"Lists not found in ASJP: {sorted(missing)}")
    return out


def segments(word):
    """Split a word written in ASJP code into segments.

    '~' joins the two preceding symbols into one segment and '$' joins the
    three preceding ones. '*' and '%' are modifiers and are discarded: this
    is our own simplification, not necessarily identical to the original
    ASJP programme.
    """
    segs = []
    for ch in word:
        if ch in '*%"':
            continue
        if ch == "~" and len(segs) >= 2:
            segs[-2:] = ["".join(segs[-2:])]
        elif ch == "$" and len(segs) >= 3:
            segs[-3:] = ["".join(segs[-3:])]
        else:
            segs.append(ch)
    return segs


def levenshtein(a, b):
    """Edit distance with cost 1 for insertion, deletion and substitution."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def ldn(a, b):
    """Levenshtein distance normalised by the length (in segments) of the longer word."""
    sa, sb = segments(a), segments(b)
    return levenshtein(sa, sb) / max(len(sa), len(sb))


def ldn_best(words_a, words_b):
    """With synonyms, take the most similar pair of words (our own choice)."""
    return min(ldn(a, b) for a in words_a for b in words_b)


def ldnd(items_a, items_b, core):
    """LDND: mean LDN over items with the same meaning, divided by the mean LDN
    over items with different meanings (this discounts chance similarities)."""
    same = [ldn_best(items_a[k], items_b[k]) for k in core]
    diff = [
        ldn_best(items_a[k], items_b[m])
        for k in core
        for m in core
        if k != m
    ]
    return float(np.mean(same) / np.mean(diff))


def genealogical(path_a, path_b):
    """1 - (nodes shared from the root) / (depth of the deeper lineage)."""
    pa, pb = path_a.split(","), path_b.split(",")
    shared = 0
    for x, y in zip(pa, pb):
        if x != y:
            break
        shared += 1
    return 1.0 - shared / max(len(pa), len(pb))


def save_matrix(mat, path):
    """Write a square matrix as CSV with the edition codes as row/column labels."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + EDITIONS)
        for ed, row in zip(EDITIONS, mat):
            w.writerow([ed] + [f"{v:.6f}" for v in row])


def main():
    data = read_asjp(find_file("*lists.txt"), ASJP_LIST.values())

    # Items shared by the 11 lists (they must be the 40 ASJP items)
    core = sorted(set.intersection(*[set(data[n][1]) for n in ASJP_LIST.values()]))
    print(f"Common items: {len(core)}")
    if len(core) != 40:
        raise ValueError("Expected 40 common items; check the chosen lists")

    with open(DATA_DIR / "ling_lists_used.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["edition", "asjp_list", "classification"])
        for ed in EDITIONS:
            w.writerow([ed, ASJP_LIST[ed], data[ASJP_LIST[ed]][0]])

    n = len(EDITIONS)
    lex = np.zeros((n, n))
    gen = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            ia, ib = data[ASJP_LIST[EDITIONS[i]]], data[ASJP_LIST[EDITIONS[j]]]
            lex[i, j] = lex[j, i] = ldnd(ia[1], ib[1], core)
            gen[i, j] = gen[j, i] = genealogical(ia[0], ib[0])

    save_matrix(lex, DATA_DIR / "ling_dist_lexical.csv")
    save_matrix(gen, DATA_DIR / "ling_dist_genealogical.csv")

    # Heat maps of both matrices (PDF by default)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, mat, title in zip(axes, (lex, gen), ("Lexical (LDND)", "Genealogical")):
        im = ax.imshow(mat, cmap="viridis")
        ax.set_xticks(range(n), EDITIONS)
        ax.set_yticks(range(n), EDITIONS)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ling_distancias.pdf")
    print("Done: CSV files and figuras/ling_distancias.pdf")


if __name__ == "__main__":
    main()
