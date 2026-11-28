"""
Which country the pipeline is configured for, and everything that changes with it.

Pick with an environment variable; Iran is the default:

    python run_analysis.py check                 # Iran
    REGION=eritrea python run_analysis.py check  # the original Eritrea setup

Everything region-specific lives here, so the analysis modules stay generic.
What differs between the two:

  watersheds    Eritrea: the 12 polygons digitized from the ministry map sheets.
                Iran: basins cut from HydroBASINS by make_watersheds.py.
  projection    Eritrea: UTM 37N for all 12. Iran spans UTM 38N-41N, so the zone
                is picked from the mean vertex of the watershed file.
  "a year"      Eritrea: the calendar year (the June-October kremti rains sit
                inside it). Iran: the WATER YEAR, October of Y-1 to September of
                Y. Rainfed wheat and barley are sown in Oct-Dec and harvested in
                May-July, so a calendar year would cut one season in half.
                (Iran's official water year starts on 1 Mehr, about 23
                September; whole months are used here, so it starts 1 October.)
  growing season  months whose VCI is averaged into the season score.
                Eritrea Jun-Nov. Iran Nov-May (wraps across New Year).
  snow          Iran's Zagros and Alborz carry winter snow; Eritrea never does.
                Snow pixels are masked out of Sentinel-2, and snowfall is removed
                from the precipitation that drives erosion.
  R factor      Eritrea: Hurni (1985), fitted to the Ethiopian highlands.
                Iran: Renard & Freimund (1994) on liquid precipitation.
  yield table   reference yields for yield_calib.py; Iran's is left empty on
                purpose (see YIELD_REF below).
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

_PROFILES = {
    "eritrea": {
        "name": "eritrea",
        "title": "Eritrea",
        "watersheds": "eritrea_watersheds_12.geojson",
        "crs": "EPSG:32637",               # all 12 watersheds fall in 36-42 E
        "year_start_month": 1,             # calendar year
        "gs_months": (6, 11),              # kremti
        "default_year": 2025,
        "default_zone": "Mehandus",        # what run_one_watershed.sh runs
        "scene_scale_m": 10,               # per-scene timeseries; zones <= 71 km2
        "mask_snow": False,
        "r_method": "hurni",
        "irrigation_split": False,
        "yield_ref": {2019: 640, 2020: 640, 2021: 640, 2022: 640, 2023: 640},
        "yield_ref_source": "FAOSTAT Eritrea national cereal yield (flat FAO "
                            "estimate)",
        "epoch_notes": {
            4: "end of the long dry season, before the rains. What is still "
               "green is living on stored water: irrigation, springs, shallow "
               "groundwater.",
            10: "end of the kremti season, near peak green, and mostly "
                "cloud-free. Shows how good the season was.",
        },
    },
    "iran": {
        "name": "iran",
        "title": "Iran",
        "watersheds": "iran_watersheds.geojson",   # written by make_watersheds.py
        "crs": "auto",                     # UTM zone from the watersheds' centroid
        "year_start_month": 10,            # water year Oct(Y-1) .. Sep(Y)
        # Rainfed winter cereals, Nov-May; wraps New Year. Caveats: Dec-Feb is
        # dormant (and snow-masked in the highlands), where VCI ranges are
        # small and noisy; in the NW and Khorasan highlands the crop peaks in
        # May-June, so June falls outside. For a yield proxy, a peak-season
        # window such as (3, 5), or (4, 6) in the highlands, is sharper.
        "gs_months": (11, 5),
        # Water year 2026 = Oct 2025 - Sep 2026, the last COMPLETE one as of
        # late 2026. Bump this once a newer water year has finished.
        "default_year": 2026,
        "default_zone": None,              # first basin in the file
        # HydroBASINS basins are ~100+ km2, bigger than the Eritrea set; the
        # per-scene distribution step already timed out at 10 m on 71 km2.
        "scene_scale_m": 30,
        "mask_snow": True,
        "r_method": "renard_freimund_liquid",
        "irrigation_split": True,
        # Deliberately empty. A flat national figure cannot calibrate anything
        # (that is what happened with Eritrea). Fill this with provincial
        # yields for your watersheds' province, e.g. from the Ministry of
        # Agriculture Jihad statistics, keyed by WATER year: {2021: 1450, ...}.
        "yield_ref": {},
        "yield_ref_source": "none yet; add provincial cereal yields (kg/ha)",
        "epoch_notes": {
            4: "near the peak of the rainfed winter-cereal season (sown Oct-Dec,"
               " harvested May-Jul). Shows how good the season is.",
            10: "end of the dry season, before sowing. What is still green is "
                "irrigated (mostly from groundwater), riparian, or orchard.",
        },
    },
}

NAME = (os.environ.get("REGION") or "iran").strip().lower()
if NAME not in _PROFILES:
    raise SystemExit(f"REGION={NAME!r} is not configured. "
                     f"Valid: {', '.join(sorted(_PROFILES))}")
P = _PROFILES[NAME]

TITLE = P["title"]
WATERSHEDS_GEOJSON = os.path.join(HERE, P["watersheds"])
YEAR_START_MONTH = P["year_start_month"]
GS_MONTHS = P["gs_months"]
DEFAULT_YEAR = P["default_year"]
DEFAULT_ZONE = P["default_zone"]
SCENE_SCALE_M = P["scene_scale_m"]
MASK_SNOW = P["mask_snow"]
R_METHOD = P["r_method"]
IRRIGATION_SPLIT = P["irrigation_split"]
YIELD_REF = P["yield_ref"]
YIELD_REF_SOURCE = P["yield_ref_source"]
EPOCH_NOTES = P["epoch_notes"]


# ---------------------------------------------------------------------------
# Time windows
# ---------------------------------------------------------------------------
def year_window(year):
    """(start, end) ISO dates of analysis year `year`, end exclusive.

    Calendar year when YEAR_START_MONTH == 1. Otherwise the water year that
    ENDS in `year`: with October as the start month, 2026 means
    2025-10-01 .. 2026-10-01.
    """
    m = YEAR_START_MONTH
    if m == 1:
        return f"{year}-01-01", f"{year + 1}-01-01"
    return f"{year - 1}-{m:02d}-01", f"{year}-{m:02d}-01"


def season_window(year, gs_months=None):
    """(start, end) ISO dates of the growing season belonging to `year`.

    A season that wraps New Year (Nov-May) starts in year-1. The end is the
    first day after the season's last month, so it is exclusive.
    """
    s, e = gs_months or GS_MONTHS
    y0 = year - 1 if s > e else year
    end_y, end_m = (year, e + 1) if e < 12 else (year + 1, 1)
    return f"{y0}-{s:02d}-01", f"{end_y}-{end_m:02d}-01"


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------
def _iter_coords(geom):
    t, c = geom["type"], geom["coordinates"]
    if t == "Polygon":
        rings = c
    elif t == "MultiPolygon":
        rings = [r for poly in c for r in poly]
    else:
        raise ValueError(f"unsupported geometry type {t}")
    for ring in rings:
        for lon, lat, *_ in ring:
            yield lon, lat


def utm_epsg(lon, lat):
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def utm_scale(code, lon, lat):
    """Approximate UTM point scale factor at (lon, lat) in zone `code`:
    k = 0.9996 * (1 + (dlon * cos(lat))^2 / 2), dlon in radians from the
    zone's central meridian. Good to ~1e-5 within a few degrees of it."""
    import math
    zone = int(code.split(":")[1]) % 100
    cm = -183 + 6 * zone
    x = math.radians(lon - cm) * math.cos(math.radians(lat))
    return 0.9996 * (1 + x * x / 2)


_CRS_CACHE = {}


def auto_crs(path):
    """UTM zone from the mean vertex of a GeoJSON, whatever the region."""
    if path not in _CRS_CACHE:
        with open(path) as f:
            gj = json.load(f)
        pts = [xy for ft in gj["features"] for xy in _iter_coords(ft["geometry"])]
        if not pts:
            raise SystemExit(f"{path} has no polygon vertices")
        lon = sum(p[0] for p in pts) / len(pts)
        lat = sum(p[1] for p in pts) / len(pts)
        code = utm_epsg(lon, lat)
        k = max(utm_scale(code, x, y) for x, y in pts)
        if k > 1.002:
            print(f"warning: in {code} the farthest watershed vertex is "
                  f"stretched {100 * (k - 1):.2f}% in length "
                  f"({100 * (k * k - 1):.2f}% in area). Pixel-count areas in "
                  f"the GIS package run high by up to that much; split the "
                  f"set by UTM zone if that matters.")
        _CRS_CACHE[path] = code
    return _CRS_CACHE[path]


def crs(path=None):
    """Projected CRS for rasters and shapefiles.

    One CRS for the whole package (a GeoPackage layer can only have one), taken
    from the mean vertex of all watersheds. Outside its own 6-degree zone UTM
    stretches distances: for Khorasan-Razavi in zone 40N the east edge
    (~61.3E) is stretched about 0.15% in length, 0.3% in area. That only
    touches areas gis_package.py derives from pixel counts; Earth Engine
    tables use true pixel areas. Over all of Iran (44-63E) one zone would
    stretch the far edges about 1.6-1.7% in length, so a warning is printed
    when any vertex is stretched more than 0.2%.
    """
    if P["crs"] != "auto":
        return P["crs"]
    return auto_crs(path or WATERSHEDS_GEOJSON)


def crs_label(code=None):
    code = code or crs()
    n = int(code.split(":")[1])
    hemi = "N" if n < 32700 else "S"
    return f"WGS 84 / UTM zone {n % 100}{hemi} ({code})"
