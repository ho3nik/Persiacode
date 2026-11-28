#!/usr/bin/env python
"""
Offline GIS package: GeoTIFF rasters + shapefiles + CSV tables for the
region's watersheds (region.py), workable in ArcGIS/QGIS with no internet and
no Earth Engine.

Two phases, so the slow one never has to be repeated:

    python gis_package.py fetch     # Earth Engine -> gis_cache/   (slow, resumable)
    python gis_package.py build     # gis_cache/  -> gis_package/  (local, minutes)
    python gis_package.py all       # both

    --zones ws_001,hb2100543210     subset (ids or names)
    --workers 6                     parallel EE requests
    --threshold 0.10                NDVI change that counts as loss/gain
    --min-ha 0.5                    smallest change polygon kept
    --analysis-dir DIR              where run_analysis.py wrote its tables (its
                                    --out-dir). Default: Eritrea analysis/all12;
                                    Iran analysis/<name> for one --zones,
                                    else analysis/all
    --year 2026                     which year's erosion/hotspot tables to join

Projection: one UTM zone for the whole package, picked by region.crs() (37N
for Eritrea; for Iran, from the watersheds' centroid, 38N-41N).

What `fetch` pulls per watershed:
  - one 10 m stack per epoch (April + October, 2020 -> last complete month):
    NDVI, SAVI, NDMI, NDWI, MNDWI, VCI, NDVI_z, n_obs, dw_label, B4/B3/B2
  - static themes at 30 m: elevation, slope, aspect, TWI, HAND, soil texture,
    organic carbon, K factor, RUSLE soil loss + severity class
  - ESA WorldCover 2021 at 10 m

Shapefile is a vector format, so rasters ship as GeoTIFF (the GIS-standard
raster equivalent) and vectors as shapefile, with a GeoPackage copy that keeps
full-length field names (shapefile caps them at 10 characters; see
vectors/field_dictionary.csv for the mapping).

Requires (beyond the EE stack): numpy, scipy, rasterio, geopandas, pyproj.
"""

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import time

import numpy as np

import core
import region
import seasonal


def _crs():
    """Projected CRS (region.crs). A function, not a constant, so importing
    this module does not require the watershed file to exist yet."""
    return region.crs(core.WATERSHEDS_GEOJSON)


SCALE_10, SCALE_30 = 10, 30
REQUEST_BUDGET = 30e6         # bytes per computePixels call (EE caps at ~48 MB)
CACHE = "gis_cache"
OUT = "gis_package"
HERE = os.path.dirname(os.path.abspath(__file__))
# Where run_analysis.py wrote the tables to join (its --out-dir). Eritrea:
# analysis/all12. Iran: analysis/<name> for a single --zones (what
# run_one_watershed.sh writes), otherwise analysis/all; set in main().
ANALYSIS_DIR = os.path.join(HERE, "analysis",
                            "all12" if region.NAME == "eritrea" else "all")
_ANALYSIS_DIR_DEFAULT = ANALYSIS_DIR
YEAR = region.DEFAULT_YEAR     # which erosion/hotspot tables to join; --year

SEASON_NAMES = {4: "april", 10: "october"}
WORLDCOVER = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
              50: "Built-up", 60: "Bare / sparse", 70: "Snow and ice",
              80: "Permanent water", 90: "Herbaceous wetland", 95: "Mangroves",
              100: "Moss and lichen"}


# ---------------------------------------------------------------------------
# geometry / grids
# ---------------------------------------------------------------------------
def _features(zones=None):
    gj = core.load_geojson()
    keep = set(core.resolve_zones(zones)) if zones else None
    return [ft for ft in gj["features"]
            if not keep or ft["properties"]["field_id"] in keep]


def _utm_geom(ft):
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform
    tr = Transformer.from_crs("EPSG:4326", _crs(), always_xy=True).transform
    return transform(tr, shape(ft["geometry"]))


def _grid(geom, scale):
    """Snap the polygon's UTM bounds outward to the pixel grid, 1 px of margin."""
    xmin, ymin, xmax, ymax = geom.bounds
    x0 = np.floor(xmin / scale) * scale - scale
    y0 = np.ceil(ymax / scale) * scale + scale
    x1 = np.ceil(xmax / scale) * scale + scale
    y1 = np.floor(ymin / scale) * scale - scale
    return {"x0": float(x0), "y0": float(y0), "scale": scale,
            "w": int(round((x1 - x0) / scale)), "h": int(round((y0 - y1) / scale))}


def _transform(g):
    from rasterio.transform import from_origin
    return from_origin(g["x0"], g["y0"], g["scale"], g["scale"])


def _poly_mask(geom, g):
    """True inside the watershed."""
    from rasterio.features import geometry_mask
    return geometry_mask([geom], out_shape=(g["h"], g["w"]),
                         transform=_transform(g), invert=True)


# ---------------------------------------------------------------------------
# Earth Engine -> numpy
# ---------------------------------------------------------------------------
_RETRYABLE_SIZE = ("too large", "timed out", "memory", "limit", "exceeded")


def _pixels(img, bands, g, row0, nrows):
    import ee
    s = g["scale"]
    req = {"expression": img.select(bands), "fileFormat": "NUMPY_NDARRAY",
           "bandIds": bands,
           "grid": {"dimensions": {"width": g["w"], "height": nrows},
                    "affineTransform": {"scaleX": s, "shearX": 0,
                                        "translateX": g["x0"], "shearY": 0,
                                        "scaleY": -s,
                                        "translateY": g["y0"] - row0 * s},
                    "crsCode": _crs()}}
    arr = ee.data.computePixels(req)
    return np.stack([arr[b] for b in bands]).astype(np.float32)


def fetch_array(img, bands, g, tag=""):
    """Whole grid, in row strips sized to the request budget; halves on a
    size/timeout error and retries transient ones."""
    rows = max(1, int(REQUEST_BUDGET // (g["w"] * len(bands) * 4)))
    out = np.empty((len(bands), g["h"], g["w"]), np.float32)
    r, tries = 0, 0
    while r < g["h"]:
        n = min(rows, g["h"] - r)
        try:
            out[:, r:r + n] = _pixels(img, bands, g, r, n)
            r += n
            tries = 0
        except Exception as e:
            msg = str(e).lower()
            if any(k in msg for k in _RETRYABLE_SIZE) and rows > 1:
                rows = max(1, rows // 2)
                continue
            tries += 1
            if tries > 4:
                raise RuntimeError(f"{tag}: {str(e)[:200]}") from e
            time.sleep(5 * tries)
    return out


def write_tif(path, arr, g, dtype="float32", nodata=seasonal.NODATA,
              descriptions=None):
    import rasterio
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prof = {"driver": "GTiff", "width": g["w"], "height": g["h"],
            "count": arr.shape[0], "dtype": dtype, "crs": _crs(),
            "transform": _transform(g), "nodata": nodata, "compress": "deflate",
            "predictor": 3 if dtype.startswith("float") else 2,
            "tiled": True, "blockxsize": 256, "blockysize": 256}
    tmp = path + ".part"
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(arr.astype(dtype))
        for i, d in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, d)
    os.replace(tmp, path)          # never leave a half-written file in the cache


def read_tif(path):
    import rasterio
    with rasterio.open(path) as src:
        return src.read(), list(src.descriptions)


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------
def _zone_cache(fid):
    """Per-zone cache folder. Where the projection is auto-picked (Iran), the
    EPSG code is part of the path: a rerun with a different set of basins can
    move the mean vertex into another UTM zone, and cached tiles on the old
    grid must not be re-labelled with the new one."""
    if region.P["crs"] == "auto":
        return os.path.join(CACHE, _crs().replace(":", ""), fid)
    return os.path.join(CACHE, fid)


def _static_name():
    """Static-theme cache file. The soil-loss band depends on the rainfall
    window, so the year is in the name; Eritrea's original 2025 cache keeps
    its old name."""
    if region.NAME == "eritrea" and YEAR == 2025:
        return "static30.tif"
    return f"static30_{YEAR}.tif"


def _fetch_job(kind, ft, epoch=None):
    p = ft["properties"]
    fid = p.get("name") or p["field_id"]
    geom = _utm_geom(ft)
    zone = core.watersheds(zones=[p["field_id"]])
    if kind == "epoch":
        path = os.path.join(_zone_cache(fid), "epochs", f"{epoch}.tif")
        if os.path.exists(path):
            return f"{fid} {epoch} cached"
        y, m = map(int, epoch.split("-"))
        img, bands, g = seasonal.composite(zone, y, m), seasonal.BANDS, \
            _grid(geom, SCALE_10)
    elif kind == "static":
        path = os.path.join(_zone_cache(fid), _static_name())
        if os.path.exists(path):
            return f"{fid} static cached"
        img, bands, g = seasonal.static_30m(zone, year=YEAR), seasonal.STATIC_30M, \
            _grid(geom, SCALE_30)
    else:
        path = os.path.join(_zone_cache(fid), "worldcover10.tif")
        if os.path.exists(path):
            return f"{fid} worldcover cached"
        img, bands, g = seasonal.landcover_10m(zone), ["landcover"], \
            _grid(geom, SCALE_10)
    t0 = time.time()
    arr = fetch_array(img, bands, g, tag=f"{fid} {kind} {epoch or ''}")
    write_tif(path, arr, g, descriptions=bands)
    return f"{fid} {kind} {epoch or ''} {g['w']}x{g['h']} [{time.time() - t0:.0f}s]"


def fetch(args):
    feats = _features(args.zones)
    eps = seasonal.epochs()
    jobs = [("static", ft, None) for ft in feats] + \
           [("worldcover", ft, None) for ft in feats] + \
           [("epoch", ft, e) for ft in feats for e in eps]
    print(f"fetch: {len(feats)} zone(s) x {len(eps)} epochs "
          f"({eps[0]} .. {eps[-1]}) + static -> {len(jobs)} jobs")
    failed = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_fetch_job, *j): j for j in jobs}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            kind, ft, e = futs[fu]
            try:
                print(f"  [{i}/{len(jobs)}] {fu.result()}", flush=True)
            except Exception as ex_:
                failed.append((ft["properties"].get("name"), kind, e))
                print(f"  [{i}/{len(jobs)}] FAILED {ft['properties'].get('name')}"
                      f" {kind} {e or ''}: {str(ex_)[:160]}", flush=True)
    if failed:
        print(f"\n{len(failed)} job(s) failed — re-run `fetch`; cached ones are "
              f"skipped, so only these repeat.")
    return failed


# ---------------------------------------------------------------------------
# build: local, no EE
# ---------------------------------------------------------------------------
def _nan(a):
    a = a.astype(np.float32, copy=True)
    a[a == seasonal.NODATA] = np.nan
    return a


def sen_slope(stack, years):
    """Per-pixel Theil-Sen slope (units per year) over a (n, H, W) stack.

    Median of all pairwise slopes, so one unusually wet or dry year cannot drive
    the trend the way it drives a two-date difference. NaN where fewer than 3
    epochs are valid.
    """
    n = stack.shape[0]
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((stack[j] - stack[i]) / float(years[j] - years[i]))
    slopes = np.stack(slopes)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = np.nanmedian(slopes, axis=0)
    out[np.sum(np.isfinite(stack), axis=0) < 3] = np.nan
    return out.astype(np.float32)


def _polygons(cls, d, g, min_px, attrs):
    """Connected loss(1)/gain(2) regions >= min_px -> list of dict rows."""
    from scipy import ndimage as ndi
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union
    rows = []
    for code, label in ((1, "loss"), (2, "gain")):
        lab, n = ndi.label(cls == code, structure=np.ones((3, 3)))
        if n == 0:
            continue
        idx = np.arange(1, n + 1)
        sizes = ndi.sum(np.ones_like(lab), lab, idx)
        means = ndi.mean(np.nan_to_num(d), lab, idx)
        keep = {int(i): (s, m) for i, s, m in zip(idx, sizes, means)
                if s >= min_px}
        if not keep:
            continue
        lab = np.where(np.isin(lab, list(keep)), lab, 0).astype(np.int32)
        parts = {}
        for geom, v in shapes(lab, mask=lab > 0, transform=_transform(g),
                              connectivity=8):
            parts.setdefault(int(v), []).append(shape(geom))
        for v, geoms in parts.items():
            s, m = keep[v]
            rows.append({**attrs, "change": label,
                         "area_ha": round(s * g["scale"] ** 2 / 1e4, 2),
                         "mean_dndvi": round(float(m), 4),
                         "geometry": unary_union(geoms)})
    return rows


def _zonal(a, inside):
    v = a[inside]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": np.nan, "p10": np.nan, "p50": np.nan, "p90": np.nan,
                "valid_pct": 0.0}
    p10, p50, p90 = np.percentile(v, [10, 50, 90])
    return {"mean": float(v.mean()), "p10": float(p10), "p50": float(p50),
            "p90": float(p90), "valid_pct": 100.0 * v.size / inside.sum()}


def build_zone(ft, args):
    """Everything local for one watershed. Returns tables + change polygons."""
    p = ft["properties"]
    fid = p.get("name") or p["field_id"]
    geom = _utm_geom(ft)
    cache = _zone_cache(fid)
    zdir = os.path.join(OUT, "rasters", fid)
    stats, transitions, change_rows, polys = [], [], [], []

    # --- epochs -------------------------------------------------------------
    g10 = _grid(geom, SCALE_10)
    inside = _poly_mask(geom, g10)
    eps = [e for e in seasonal.epochs()
           if os.path.exists(os.path.join(cache, "epochs", f"{e}.tif"))]
    data = {}
    for e in eps:
        arr, desc = read_tif(os.path.join(cache, "epochs", f"{e}.tif"))
        bands = {d: _nan(arr[i]) for i, d in enumerate(desc)}
        data[e] = bands
        for b in seasonal.INDEX_BANDS + seasonal.ANOM_BANDS:
            write_tif(os.path.join(zdir, b, f"{fid}_{b}_{e}.tif"),
                      np.nan_to_num(bands[b], nan=seasonal.NODATA), g10,
                      descriptions=[f"{b} {e}"])
            stats.append({"watershed": fid, "zone_id": p["field_id"],
                          "epoch": e, "season": SEASON_NAMES[int(e[-2:])],
                          "index": b, **_zonal(bands[b], inside)})
        nobs = np.nan_to_num(bands["n_obs"], nan=-1).astype(np.int16)
        write_tif(os.path.join(zdir, "n_obs", f"{fid}_n_obs_{e}.tif"),
                  nobs, g10, dtype="int16", nodata=-1,
                  descriptions=[f"clear Sentinel-2 observations, {e}"])
        dw = np.nan_to_num(bands["dw_label"], nan=255).astype(np.uint8)
        write_tif(os.path.join(zdir, "landcover_dw", f"{fid}_dw_{e}.tif"),
                  dw, g10, dtype="uint8", nodata=255,
                  descriptions=[f"Dynamic World label (mode), {e}"])
        # true color, 8-bit, linear stretch 0..0.3 reflectance: an offline
        # 10 m backdrop for each epoch, since online basemaps can't be cached
        rgb = np.stack([bands[b] for b in seasonal.RGB_BANDS])
        rgb8 = np.where(np.isfinite(rgb),
                        np.clip(rgb / 0.3 * 254, 1, 255), 0).astype(np.uint8)
        write_tif(os.path.join(zdir, "true_color", f"{fid}_rgb_{e}.tif"),
                  rgb8, g10, dtype="uint8", nodata=0,
                  descriptions=["red (B4)", "green (B3)", "blue (B2)"])

    # --- change, per season: first vs last epoch + Sen trend ----------------
    for month, season in SEASON_NAMES.items():
        s_eps = [e for e in eps if int(e[-2:]) == month]
        if len(s_eps) < 2:
            continue
        a, b = s_eps[0], s_eps[-1]
        tag = f"{season}_{a[:4]}_{b[:4]}"
        cdir = os.path.join(zdir, "change")
        for idx in ("NDVI", "SAVI", "NDMI", "MNDWI"):
            d = data[b][idx] - data[a][idx]
            write_tif(os.path.join(cdir, f"{fid}_d{idx}_{tag}.tif"),
                      np.nan_to_num(d, nan=seasonal.NODATA), g10,
                      descriptions=[f"{idx} {b} minus {a}"])
            change_rows.append({"watershed": fid, "season": season,
                                "from": a, "to": b, "index": idx,
                                **{f"change_{k}": v for k, v in
                                   _zonal(d, inside).items()}})
        years = [int(e[:4]) for e in s_eps]
        trend = sen_slope(np.stack([data[e]["NDVI"] for e in s_eps]), years)
        write_tif(os.path.join(cdir, f"{fid}_NDVI_trend_per_yr_{season}_"
                                     f"{a[:4]}_{b[:4]}.tif"),
                  np.nan_to_num(trend, nan=seasonal.NODATA), g10,
                  descriptions=[f"NDVI Theil-Sen slope per year, {season}s "
                                f"{a[:4]}-{b[:4]}"])

        # Persistent change: the two-date difference passes the threshold AND
        # the multi-year trend agrees in sign. A wet first year and a dry last
        # year alone (rainfall, not land change) fail the second test.
        d = data[b]["NDVI"] - data[a]["NDVI"]
        cls = np.zeros(d.shape, np.uint8)
        with np.errstate(invalid="ignore"):
            cls[(d <= -args.threshold) & (trend < 0) & inside] = 1
            cls[(d >= args.threshold) & (trend > 0) & inside] = 2
        cls[~inside | ~np.isfinite(d)] = 255
        write_tif(os.path.join(cdir, f"{fid}_NDVI_change_class_{tag}.tif"),
                  cls, g10, dtype="uint8", nodata=255,
                  descriptions=["0 stable, 1 persistent loss, 2 persistent gain"])
        px_ha = SCALE_10 ** 2 / 1e4
        change_rows.append({"watershed": fid, "season": season, "from": a,
                            "to": b, "index": "NDVI_persistent",
                            "loss_ha": round(float((cls == 1).sum() * px_ha), 2),
                            "gain_ha": round(float((cls == 2).sum() * px_ha), 2),
                            "stable_ha": round(float((cls == 0).sum() * px_ha), 2)})
        polys += _polygons(np.where(cls == 255, 0, cls), d, g10,
                           min_px=int(np.ceil(args.min_ha / px_ha)),
                           attrs={"watershed": fid, "season": season,
                                  "from_ep": a, "to_ep": b})

        # Dynamic World transitions, same-season first -> last
        fa, fb = data[a]["dw_label"], data[b]["dw_label"]
        ok = inside & np.isfinite(fa) & np.isfinite(fb)
        code = np.full(fa.shape, 255, np.uint8)
        code[ok] = (fa[ok] * 10 + fb[ok]).astype(np.uint8)
        write_tif(os.path.join(cdir, f"{fid}_dw_transition_{tag}.tif"),
                  code, g10, dtype="uint8", nodata=255,
                  descriptions=["from_class*10 + to_class (Dynamic World codes)"])
        u, c = np.unique(code[ok], return_counts=True)
        for v, n in zip(u, c):
            fr, to = divmod(int(v), 10)
            transitions.append({"watershed": fid, "season": season,
                                "from": a, "to": b,
                                "from_class": seasonal.DW_CLASSES.get(fr, fr),
                                "to_class": seasonal.DW_CLASSES.get(to, to),
                                "changed": fr != to,
                                "ha": round(n * px_ha, 2)})

    # --- static themes ------------------------------------------------------
    sp = os.path.join(cache, _static_name())
    if os.path.exists(sp):
        g30 = _grid(geom, SCALE_30)
        arr, desc = read_tif(sp)
        for i, bname in enumerate(desc):
            if bname == "severity":
                v = np.where(arr[i] == seasonal.NODATA, 255, arr[i]).astype(np.uint8)
                write_tif(os.path.join(zdir, "static", f"{fid}_{bname}.tif"), v,
                          g30, dtype="uint8", nodata=255,
                          descriptions=["RUSLE severity class (1 = lowest)"])
            else:
                write_tif(os.path.join(zdir, "static", f"{fid}_{bname}.tif"),
                          arr[i], g30, descriptions=[bname])
    wp = os.path.join(cache, "worldcover10.tif")
    if os.path.exists(wp):
        arr, _ = read_tif(wp)
        v = np.where(arr[0] == seasonal.NODATA, 255, arr[0]).astype(np.uint8)
        write_tif(os.path.join(zdir, "static", f"{fid}_worldcover2021.tif"), v,
                  g10, dtype="uint8", nodata=255,
                  descriptions=["ESA WorldCover 2021 class code"])
    return stats, transitions, change_rows, polys


# Shapefile field names are capped at 10 characters. One explicit mapping
# (shapefile name, long name, unit, source) instead of letting the driver
# truncate silently into collisions like 'soil_loss_' / 'soil_los_1'.
WS_FIELDS = [
    ("name", "name", "", "Eritrea: MoA/AMGI watershed maps; Iran: hb<HYBAS_ID>"),
    ("zone_id", "zone_id", "", "project id (Eritrea ws_01..; Iran ws_001..)"),
    ("area_ha", "digitized_area_ha", "ha", "polygon area (Iran: geodesic, EE)"),
    ("map_ha", "map_area_ha", "ha", "Eritrea: area printed on the MoA map; "
                                    "Iran: HydroBASINS SUB_AREA"),
    ("elev_mean", "elevation_mean", "m", "terrain_zonal.csv (Copernicus DEM 30 m)"),
    ("relief_m", "relief_m", "m", "terrain_zonal.csv"),
    ("slope_mean", "slope_pct_mean", "%", "terrain_zonal.csv"),
    ("twi_mean", "twi_mean", "", "terrain_zonal.csv (MERIT Hydro 90 m)"),
    ("hand_mean", "hand_mean", "m", "terrain_zonal.csv (MERIT Hydro 90 m)"),
    ("stream_km", "stream_km", "km", "terrain_zonal.csv"),
    ("clay_pct", "clay", "%", "soil_zonal.csv (OpenLandMap 250 m)"),
    ("sand_pct", "sand", "%", "soil_zonal.csv"),
    ("silt_pct", "silt", "%", "soil_zonal.csv"),
    ("soc_gkg", "soc", "g/kg", "soil_zonal.csv"),
    ("k_factor", "k_factor", "t h/(MJ mm)", "soil_zonal.csv (RUSLE K)"),
    ("loss_tha", "soil_loss_t_ha_yr", "t/ha/yr", "erosion_zonal_<year>.csv"),
    ("loss_p90", "soil_loss_p90", "t/ha/yr", "erosion_zonal_<year>.csv"),
    ("gross_t", "gross_erosion_t_yr", "t/yr", "erosion_zonal_<year>.csv"),
    ("sdr", "sdr", "fraction", "erosion_zonal_<year>.csv"),
    ("sed_t", "sediment_yield_t_yr", "t/yr", "erosion_zonal_<year>.csv"),
    ("sed_prac_t", "sediment_yield_with_practice_t_yr", "t/yr",
     "erosion_zonal_with_practice_<year>.csv (terracing credited)"),
    ("vci_mi", "vci_morans_i", "", "hotspots_vci_<year>.csv"),
    ("vci_hot_ha", "vci_hot_ha_95", "ha", "hotspots_vci_<year>.csv (Gi* 95%)"),
    ("vci_cld_ha", "vci_cold_ha_95", "ha", "hotspots_vci_<year>.csv (Gi* 95%)"),
    ("tree_pct", "worldcover_tree_pct", "%", "landcover_classes.csv"),
    ("shrub_pct", "worldcover_shrub_pct", "%", "landcover_classes.csv"),
    ("grass_pct", "worldcover_grass_pct", "%", "landcover_classes.csv"),
    ("crop_pct", "worldcover_crop_pct", "%", "landcover_classes.csv"),
    ("bare_pct", "worldcover_bare_pct", "%", "landcover_classes.csv"),
    ("ndvi_oct_a", "ndvi_october_first", "", "seasonal_zonal_stats.csv"),
    ("ndvi_oct_b", "ndvi_october_last", "", "seasonal_zonal_stats.csv"),
    ("ndvi_apr_a", "ndvi_april_first", "", "seasonal_zonal_stats.csv"),
    ("ndvi_apr_b", "ndvi_april_last", "", "seasonal_zonal_stats.csv"),
    ("loss_oc_ha", "ndvi_persistent_loss_october_ha", "ha", "change_summary.csv"),
    ("gain_oc_ha", "ndvi_persistent_gain_october_ha", "ha", "change_summary.csv"),
    ("loss_ap_ha", "ndvi_persistent_loss_april_ha", "ha", "change_summary.csv"),
    ("gain_ap_ha", "ndvi_persistent_gain_april_ha", "ha", "change_summary.csv"),
]


def _watershed_attrs(feats, stats, changes):
    import pandas as pd

    missing = []

    def csv(name):
        path = os.path.join(ANALYSIS_DIR, name)
        if not os.path.exists(path):
            missing.append(name)
            return pd.DataFrame()
        return pd.read_csv(path).set_index("field_id")

    terr, soil = csv("terrain_zonal.csv"), csv("soil_zonal.csv")
    ero = csv(f"erosion_zonal_{YEAR}.csv")
    ero_p = csv(f"erosion_zonal_with_practice_{YEAR}.csv")
    hot = csv(f"hotspots_vci_{YEAR}.csv")
    lcp = os.path.join(ANALYSIS_DIR, "landcover_classes.csv")
    lc = pd.read_csv(lcp) if os.path.exists(lcp) else pd.DataFrame()
    st = pd.DataFrame(stats)
    ch = pd.DataFrame(changes)

    def get(df, k, col):
        try:
            v = df.loc[k, col]
            return None if pd.isna(v) else float(v)
        except (KeyError, TypeError):
            return None

    rows = []
    for ft in feats:
        p = ft["properties"]
        k = p.get("name") or p["field_id"]
        r = {"name": k, "zone_id": p["field_id"],
             "digitized_area_ha": p.get("digitized_area_ha"),
             "map_area_ha": p.get("map_area_ha")}
        for col in ("elevation_mean", "relief_m", "slope_pct_mean", "twi_mean",
                    "hand_mean", "stream_km"):
            r[col] = get(terr, k, col)
        for col in ("clay", "sand", "silt", "soc", "k_factor"):
            r[col] = get(soil, k, col)
        for col in ("soil_loss_t_ha_yr", "soil_loss_p90", "gross_erosion_t_yr",
                    "sdr", "sediment_yield_t_yr"):
            r[col] = get(ero, k, col)
        r["sediment_yield_with_practice_t_yr"] = get(ero_p, k, "sediment_yield_t_yr")
        r["vci_morans_i"] = get(hot, k, "morans_i")
        r["vci_hot_ha_95"] = get(hot, k, "hot_ha_95")
        r["vci_cold_ha_95"] = get(hot, k, "cold_ha_95")
        for code, key in ((10, "tree"), (20, "shrub"), (30, "grass"),
                          (40, "crop"), (60, "bare")):
            v = lc[(lc.get("field_id") == k) & (lc.get("class_code") == code)] \
                if len(lc) else lc
            r[f"worldcover_{key}_pct"] = float(v["pct"].sum()) if len(v) else 0.0
        if len(st):
            nd = st[(st.watershed == k) & (st["index"] == "NDVI")].sort_values("epoch")
            for season in ("october", "april"):
                s = nd[nd.season == season]
                r[f"ndvi_{season}_first"] = float(s["mean"].iloc[0]) if len(s) else None
                r[f"ndvi_{season}_last"] = float(s["mean"].iloc[-1]) if len(s) else None
        if len(ch):
            c = ch[(ch.watershed == k) & (ch["index"] == "NDVI_persistent")]
            for season in ("october", "april"):
                s = c[c.season == season]
                for kind in ("loss", "gain"):
                    r[f"ndvi_persistent_{kind}_{season}_ha"] = \
                        float(s[f"{kind}_ha"].iloc[0]) if len(s) else None
        rows.append(r)
    if missing:
        print(f"  warning: not in {ANALYSIS_DIR}, so these shapefile columns "
              f"are empty: {', '.join(sorted(set(missing)))}. Run "
              f"run_analysis.py with --out-dir pointing there, or pass "
              f"--analysis-dir.")
    return rows


def build(args):
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import shape

    feats = _features(args.zones)
    stats, trans, changes, polys = [], [], [], []
    for ft in feats:
        name = ft["properties"].get("name")
        t0 = time.time()
        s, t, c, pl = build_zone(ft, args)
        stats += s; trans += t; changes += c; polys += pl
        print(f"  {name}: {len(s)} stats, {len(pl)} change polygons "
              f"[{time.time() - t0:.0f}s]", flush=True)

    tdir = os.path.join(OUT, "tables")
    os.makedirs(tdir, exist_ok=True)
    for rows, fname in ((stats, "seasonal_zonal_stats.csv"),
                        (changes, "change_summary.csv"),
                        (trans, "landcover_transitions_dynamicworld.csv")):
        pd.DataFrame(rows).round(4).to_csv(os.path.join(tdir, fname), index=False)
    if os.path.isdir(ANALYSIS_DIR):
        # Only the CSVs sitting directly in ANALYSIS_DIR, not sub-folders
        # (other zones' or years' runs would otherwise ride along).
        dst = os.path.join(tdir, f"analysis_{YEAR}")
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(ANALYSIS_DIR):
            src = os.path.join(ANALYSIS_DIR, fn)
            if fn.endswith(".csv") and os.path.isfile(src):
                shutil.copy2(src, dst)

    vdir = os.path.join(OUT, "vectors")
    os.makedirs(vdir, exist_ok=True)
    gpkg = os.path.join(vdir, f"{region.NAME}_watersheds.gpkg")
    if os.path.exists(gpkg):
        os.remove(gpkg)

    # watersheds, attributes joined from the analysis tables
    long = pd.DataFrame(_watershed_attrs(feats, stats, changes))
    geoms = [_utm_geom(ft) for ft in feats]
    gl = gpd.GeoDataFrame(long, geometry=geoms, crs=_crs())
    gl.to_file(gpkg, layer="watersheds", driver="GPKG")
    rename = {lng: shp for shp, lng, _, _ in WS_FIELDS}
    gs = gl.rename(columns=rename)[[f[0] for f in WS_FIELDS if f[0] in
                                    gl.rename(columns=rename).columns] + ["geometry"]]
    gs.to_file(os.path.join(vdir, "watersheds_12.shp" if region.NAME == "eritrea"
                            else "watersheds.shp"))
    pd.DataFrame(WS_FIELDS, columns=["shapefile_field", "long_name", "unit",
                                     "source"]).to_csv(
        os.path.join(vdir, "field_dictionary.csv"), index=False)

    # change polygons, one layer per season
    if polys:
        gp = gpd.GeoDataFrame(polys, crs=_crs())
        for season, sub in gp.groupby("season"):
            a, b = sub["from_ep"].iloc[0][:4], sub["to_ep"].iloc[0][:4]
            layer = f"ndvi_change_{season}_{a}_{b}"
            sub.to_file(os.path.join(vdir, f"{layer}.shp"))
            sub.to_file(gpkg, layer=layer, driver="GPKG")

    write_readme(feats, args)
    print(f"\nbuilt {OUT}/  ({_du(OUT)})")


def _du(path):
    n = sum(os.path.getsize(os.path.join(d, f))
            for d, _, fs in os.walk(path) for f in fs)
    return f"{n / 1e6:.0f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


def write_readme(feats, args):
    eps = seasonal.epochs()
    names = ", ".join(ft["properties"].get("name") for ft in feats)
    dw = ", ".join(f"{k} {v}" for k, v in seasonal.DW_CLASSES.items())
    wc = ", ".join(f"{k} {v}" for k, v in WORLDCOVER.items())
    shp = "watersheds_12.shp" if region.NAME == "eritrea" else "watersheds.shp"
    head = f"{region.TITLE.upper()} WATERSHEDS - OFFLINE GIS PACKAGE"
    notes = "\n".join(f"  {('April' if m == 4 else 'October'):8s} {t}"
                      for m, t in sorted(region.EPOCH_NOTES.items()))
    snow = ("\nSnow pixels (Sentinel-2 scene class 11) are masked out, so "
            "winter composites\nin the mountains can be thin; check n_obs.\n"
            if region.MASK_SNOW else "")
    txt = f"""{head}
{"=" * len(head)}

Opens in ArcGIS or QGIS with no internet connection. All layers share one
projection: {region.crs_label(_crs())}, metres.

Watersheds: {names}
Epochs: every April and October, {eps[0]} to {eps[-1]} ({len(eps)} in all).
Each epoch is the median of all cloud-free Sentinel-2 views in that month.
What the two months show here:
{notes}
{snow}
FOLDERS
-------
vectors/
  {shp:<28} the boundaries with summary attributes
                               (terrain, soil, erosion, land cover, NDVI change)
  ndvi_change_<season>_*.shp   areas of persistent vegetation loss / gain
  {region.NAME}_watersheds.gpkg  the same layers, with full-length field names
  field_dictionary.csv         what each shapefile column means, units, source

rasters/<watershed>/
  NDVI/    greenness, -1..1
  SAVI/    soil-adjusted greenness (L = 0.5), better than NDVI over sparse
           cover and bright soil, i.e. most of these watersheds
  NDMI/    vegetation water content
  NDWI/    open water (McFeeters); > 0 is usually water
  MNDWI/   open water, less confused by bare soil; preferred for reservoirs
  VCI/     vegetation condition, 0 = worst on record for that month, 1 = best
  NDVI_z/  NDVI anomaly in standard deviations from normal for that month
  n_obs/   number of clear satellite views behind each pixel; 1-2 = treat with care
  true_color/    8-bit colour image per epoch: an offline backdrop
  landcover_dw/  Dynamic World land cover per epoch
  change/  first-vs-last differences per season (dNDVI, dSAVI, dNDMI, dMNDWI),
           NDVI trend per year, NDVI change class, land-cover transitions
  static/  elevation, slope_pct, aspect, twi, hand, clay, sand, silt, soc,
           k_factor, soil_loss (t/ha/yr), severity, worldcover2021

tables/
  seasonal_zonal_stats.csv     mean, p10, median, p90 of every index, per
                               watershed and epoch, plus % of area with data
  change_summary.csv           first-vs-last change per season and index; loss /
                               gain / stable hectares for persistent NDVI change
  landcover_transitions_dynamicworld.csv   hectares moving from class to class
  analysis_{YEAR}/               the earlier analysis tables (erosion, terrain ...)

Missing values are -9999 (float layers) or 255 / -1 (integer layers), and are
flagged as NoData in every file. Pixels outside a watershed are NoData.

CODES
-----
Dynamic World: {dw}
WorldCover:    {wc}
Transition rasters: from_class * 10 + to_class, so 24 = Grass -> Crops.
Change class: 0 stable, 1 persistent loss, 2 persistent gain.

HOW "PERSISTENT CHANGE" IS DEFINED
----------------------------------
A pixel is loss (gain) only if BOTH
  - NDVI fell (rose) by at least {args.threshold} between the first and last
    epoch of that season, AND
  - the NDVI trend over all years of that season (Theil-Sen slope) has the same
    sign.
The second test matters: a wet first year and a dry last year produce a big
two-date difference that is rainfall, not land change. Polygons smaller than
{args.min_ha} ha are dropped.

READ BEFORE USING THE NUMBERS
-----------------------------
- Resolution is 10 m (Sentinel-2), the finest free imagery. MNDWI and NDMI use
  a 20 m band. Elevation is 30 m; TWI and HAND 90 m; soil 250 m. The static
  layers are resampled to 30 m for convenience, not made sharper.
- VCI compares against 2019-2025. If that stretch was mostly dry for this
  area, good years sit near 1 and VCI stops discriminating; use NDVI_z instead.
- Year-to-year NDVI change in rain-fed land is mostly rainfall. Use the
  persistent-change layers, or compare against rainfall, before calling a
  difference land-use change. Irrigated land is the exception: there it tracks
  water allocation and groundwater, not rain.
- Dynamic World is a per-image machine-learning classification. It is noisy at
  pixel level, and grass, shrub and crops are easily confused in dry months.
  Use the transition table for direction and rough magnitude, not exact hectares.
- Soil loss is modelled (RUSLE, global inputs, no local calibration): roughly
  a factor of two either way in absolute terms; the ranking is more reliable.
- April composites can be thin where clouds or haze persist; check n_obs.
"""
    with open(os.path.join(OUT, "README.txt"), "w") as f:
        f.write(txt)


def main(argv=None):
    global CACHE, OUT, ANALYSIS_DIR, YEAR
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=["fetch", "build", "all"])
    p.add_argument("--zones", default=None, help="comma list of ids or names")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threshold", type=float, default=0.10)
    p.add_argument("--min-ha", type=float, default=0.5)
    p.add_argument("--cache", default=CACHE)
    p.add_argument("--out", default=OUT)
    p.add_argument("--analysis-dir", default=None,
                   help="run_analysis.py output to join into the shapefile")
    p.add_argument("--year", type=int, default=YEAR,
                   help="year of the erosion/hotspot tables to join")
    p.add_argument("--project", default=None,
                   help="Earth Engine project id; default: EE_PROJECT env var "
                        "or `earthengine set_project`")
    args = p.parse_args(argv)
    args.zones = [z.strip() for z in args.zones.split(",")] if args.zones else None

    CACHE, OUT = args.cache, args.out
    YEAR = args.year
    if args.analysis_dir:
        ANALYSIS_DIR = args.analysis_dir
    elif region.NAME != "eritrea" and args.zones and len(args.zones) == 1:
        # run_one_watershed.sh writes analysis/<what was typed>; accept that
        # or the canonical name (hb<id>), whichever exists.
        typed = args.zones[0]
        name = _features(args.zones)[0]["properties"].get("name") or typed
        cands = [os.path.join(HERE, "analysis", d) for d in (name, typed)]
        ANALYSIS_DIR = next((c for c in cands if os.path.isdir(c)), cands[0])
    else:
        ANALYSIS_DIR = _ANALYSIS_DIR_DEFAULT
        flat = os.path.join(HERE, "analysis")
        if not os.path.isdir(ANALYSIS_DIR) and os.path.isdir(flat):
            ANALYSIS_DIR = flat            # run_analysis's own default --out-dir
    t0 = time.time()
    if args.phase in ("fetch", "all"):
        core.init(args.project)
        failed = fetch(args)
        if failed and args.phase == "all":
            print("not building: fetch incomplete")
            return 1
    if args.phase in ("build", "all"):
        build(args)
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
