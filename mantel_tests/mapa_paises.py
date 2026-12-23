"""
mapa_paises.py

Map of the geographic reference used for each Wikipedia edition: the country
associated with its language, represented as a circle that roughly covers the
country. The centre of the circle is the centroid of the country's territory,
and the geographic distance between two editions is the great-circle distance
between the centres.

How the circle is built:
  - Centre: centroid of the country's territory, computed in an equal-area
    projection (Lambert azimuthal equal area centred on the country) and
    transformed back to longitude/latitude.
  - Radius: that of a circle with the same area as the country,
    r = sqrt(area / pi). It is used only for drawing.
  - Territory: all the polygons of the country in the input file, except
    French Guiana (overseas territory). The 110 m Natural Earth polygons
    contain no other distant territories of these countries.

Input (same folder as this script):
    countries_110m.geojson   the 11 countries, from Natural Earth 1:110m
                             admin-0 countries (public domain)

Output:
    figuras/mapa_paises.pdf
    centroides_paises.csv    edition, country, centroid lat/lon, area, radius

Requires: numpy, matplotlib, shapely, pyproj and basemap
    python3 -m pip install numpy matplotlib shapely pyproj basemap

Usage:
    python3 mapa_paises.py
"""
import csv
import json
from math import pi, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.basemap import Basemap
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform, unary_union

DATA_DIR = Path(__file__).resolve().parent
FIG_DIR = DATA_DIR / "figuras"

# Edition -> ISO 3 code of the country used as its geographic reference
COUNTRY = {
    "AR": "SAU", "DE": "DEU", "ES": "ESP", "FR": "FRA", "HU": "HUN",
    "IT": "ITA", "JA": "JPN", "PT": "PRT", "RU": "RUS", "VI": "VNM",
    "ZH": "CHN",
}

EARTH_KM_PER_DEG = 111.195      # length of one degree of arc (mean radius 6371 km)
LAND, SEA = "#ececec", "#f4f8fb"
CIRCLE_FILL, CIRCLE_EDGE = "#c0392b", "#8e2a20"


def load_countries(path):
    """Return {iso_a3: (name, [polygons])}; French Guiana is discarded."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for feat in data["features"]:
        geom = shape(feat["geometry"])
        parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        iso = feat["properties"]["iso_a3"]
        if iso == "FRA":
            # Overseas territory (French Guiana, lon about -53): not part of
            # the territory considered.
            parts = [p for p in parts if p.centroid.x > -20]
        out[iso] = (feat["properties"]["name"], parts)
    return out


def centroid_and_area(parts):
    """Centroid (lon, lat) and area (km^2) of a set of polygons.

    The computation is done in a Lambert azimuthal equal-area projection
    centred on the largest polygon, so that the area and centroid are not
    distorted by the map projection.
    """
    main = max(parts, key=lambda p: p.area)
    lon0, lat0 = main.centroid.x, main.centroid.y
    crs = f"+proj=laea +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m"
    fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform
    projected = unary_union([transform(fwd, p) for p in parts])
    c = projected.centroid
    lon, lat = inv(c.x, c.y)
    return lon, lat, projected.area / 1e6


def main():
    countries = load_countries(DATA_DIR / "countries_110m.geojson")

    rows = []
    for ed, iso in sorted(COUNTRY.items()):
        name, parts = countries[iso]
        lon, lat, area = centroid_and_area(parts)
        rows.append(dict(edition=ed, country=name, lat=lat, lon=lon,
                         area_km2=area, radius_km=sqrt(area / pi)))

    with open(DATA_DIR / "centroides_paises.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v)
                        for k, v in r.items()})
    for r in rows:
        print(f"{r['edition']}  {r['country']:<13} lat={r['lat']:7.2f} "
              f"lon={r['lon']:7.2f}  radius={r['radius_km']:6.0f} km")

    # ---- map (Lambert azimuthal equal-area, centred on Eurasia)
    fig, ax = plt.subplots(figsize=(11, 6.6))
    m = Basemap(projection="laea", lon_0=62, lat_0=47, width=15.5e6,
                height=9.5e6, resolution="l", ax=ax)
    m.drawmapboundary(fill_color=SEA)
    m.fillcontinents(color=LAND, lake_color=SEA)
    m.drawcoastlines(linewidth=0.4, color="#777777")
    m.drawcountries(linewidth=0.3, color="#999999")

    for r in rows:
        m.tissot(r["lon"], r["lat"], r["radius_km"] / EARTH_KM_PER_DEG, 100,
                 facecolor=CIRCLE_FILL, alpha=0.22, edgecolor=CIRCLE_EDGE,
                 linewidth=0.9, zorder=4)
        x, y = m(r["lon"], r["lat"])
        m.plot(x, y, "o", ms=3.5, mfc=CIRCLE_EDGE, mec="white", mew=0.5, zorder=6)
        ax.annotate(r["edition"], (x, y), xytext=(0, 5),
                    textcoords="offset points", ha="center", fontsize=8,
                    fontweight="bold", color="#222222", zorder=7)

    FIG_DIR.mkdir(exist_ok=True)
    out = FIG_DIR / "mapa_paises.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
