"""
Watershed monitoring — shared core (EE init, AOI, Sentinel-2).

The country (Iran by default, Eritrea with REGION=eritrea) is set in region.py.

Everything the notebook's Step-1 cell defines, lifted into an importable module
so the analysis scripts don't have to live inside `bands.ipynb`. The notebook
keeps working unchanged; this is the same code, callable from a terminal.

Usage:
    import core
    core.init()
    aoi = core.watersheds()                       # the region's watershed polygons
    s2  = core.build_s2(aoi, "2025-01-01", "2026-01-01")

Requires: earthengine-api, geemap, pandas
"""

import json
import os

import ee

import region

# ---------------------------------------------------------------------------
# Config — mirrors bands.ipynb Step 1
# ---------------------------------------------------------------------------
# No project is written into the code. The Earth Engine project comes from, in
# order: --project on the command line, the EE_PROJECT environment variable,
# or the default saved once with `earthengine set_project <your-project-id>`.
EE_PROJECT = os.environ.get("EE_PROJECT") or None
CS_THRESHOLD = 0.60          # Cloud Score+ keep-pixels >= this
SCALE_M = 10                 # S2 native
WATERSHEDS_GEOJSON = region.WATERSHEDS_GEOJSON
SCL_SNOW = 11                # Sen2Cor scene classification: snow / ice

S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7",
            "B8", "B8A", "B9", "B11", "B12"]


_SETUP = """
Earth Engine setup (once):
  1. Register a project for the Google account you sign in with:
       https://code.earthengine.google.com/register   (noncommercial is fine)
  2. Make it the default:
       earthengine set_project YOUR_PROJECT_ID
  3. If you signed in with a different account than the project's owner:
       earthengine authenticate --force
Or pass --project YOUR_PROJECT_ID to any script."""


def init(project=None):
    """Connect to Earth Engine with your own project (see EE_PROJECT above).

    Signs in only when no saved credentials exist. A project problem (none
    set, no permission, not registered) stops with the setup steps instead of
    looping through the browser sign-in.
    """
    project = project or EE_PROJECT
    try:
        ee.Initialize(project=project)
        return
    except ee.EEException as e:
        msg = str(e)
    if "earthengine authenticate" in msg and "authorize" in msg.lower():
        ee.Authenticate()
        try:
            ee.Initialize(project=project)
            return
        except ee.EEException as e:
            msg = str(e)
    which = f"project {project!r}" if project else "no project set"
    raise SystemExit(f"Earth Engine refused to start ({which}):\n  "
                     f"{msg.splitlines()[0][:300]}\n{_SETUP}")


# ---------------------------------------------------------------------------
# AOI
# ---------------------------------------------------------------------------
def load_geojson(path=None):
    """Read the watershed file, with a useful message when it isn't there yet."""
    path = path or WATERSHEDS_GEOJSON
    if not os.path.exists(path):
        hint = ("build it first:  python make_watersheds.py --province <name>"
                if region.NAME == "iran" else "it should ship with the code")
        raise SystemExit(f"watershed file not found: {path}\n{hint}")
    with open(path) as f:
        return json.load(f)


def aoi_from_geojson(path, id_property="field_id"):
    """Watershed polygons from a local GeoJSON, with a stable field_id."""
    with open(path) as f:
        gj = json.load(f)
    feats = []
    for i, ft in enumerate(gj["features"]):
        props = ft.get("properties", {})
        fid = props.get(id_property, f"field_{i}")
        keep = {"field_id": fid}
        for k in ("name", "map_area_ha", "digitized_area_ha"):
            if k in props:
                keep[k] = props[k]
        feats.append(ee.Feature(ee.Geometry(ft["geometry"]), keep))
    return ee.FeatureCollection(feats)


def resolve_zones(zones, path=WATERSHEDS_GEOJSON):
    """Accept ids OR names, in any case, and return canonical field_ids.

    So `--zones Mehandus` and `--zones ws_08` and `--zones mehandus` all work.
    Raises with the valid options rather than silently returning nothing, which
    is the failure mode that wastes a 30-minute run.
    """
    gj = load_geojson(path)
    by_id, by_name = {}, {}
    for ft in gj["features"]:
        p = ft["properties"]
        by_id[p["field_id"].lower()] = p["field_id"]
        if p.get("name"):
            by_name[p["name"].lower()] = p["field_id"]
    out = []
    for z in zones:
        key = str(z).strip().lower()
        fid = by_id.get(key) or by_name.get(key)
        if not fid:
            opts = ", ".join(f"{v} ({k})" for k, v in
                             zip(by_name, by_name.values()))
            raise SystemExit(f"unknown zone {z!r}. Valid: {opts}")
        out.append(fid)
    return out


def label_for(props, label="name"):
    """How a watershed is identified in output tables, folders and dropdowns."""
    fid, name = props["field_id"], props.get("name") or props["field_id"]
    if label == "id":
        return fid
    if label == "name":
        return name
    return f"{fid}_{name}"          # 'both'


def watersheds(path=WATERSHEDS_GEOJSON, zones=None, label="name"):
    """The region's watershed polygons (region.WATERSHEDS_GEOJSON).

    `zones` filters to a subset, by id or name. `label` sets what goes in the
    field_id property downstream — 'name' (Mehandus), 'id' (ws_08) or 'both'
    (ws_08_Mehandus). Names read better in tables and viewer dropdowns; ids stay
    available as the 'zone_id' property either way, so nothing is lost.
    """
    gj = load_geojson(path)
    keep_ids = set(resolve_zones(zones, path)) if zones else None
    feats = []
    for ft in gj["features"]:
        p = ft["properties"]
        if keep_ids and p["field_id"] not in keep_ids:
            continue
        props = {"field_id": label_for(p, label),
                 "zone_id": p["field_id"],
                 "name": p.get("name", "")}
        for k in ("map_area_ha", "digitized_area_ha"):
            if k in p:
                props[k] = p[k]
        feats.append(ee.Feature(ee.Geometry(ft["geometry"]), props))
    return ee.FeatureCollection(feats)


def zone_ids(path=WATERSHEDS_GEOJSON, zones=None, label="name"):
    """Local (no EE call) list of labels, in file order — matches watersheds()."""
    gj = load_geojson(path)
    keep = set(resolve_zones(zones, path)) if zones else None
    return [label_for(ft["properties"], label) for ft in gj["features"]
            if not keep or ft["properties"]["field_id"] in keep]


def zone_names(path=WATERSHEDS_GEOJSON):
    gj = load_geojson(path)
    return {ft["properties"]["field_id"]: ft["properties"].get("name", "")
            for ft in gj["features"]}


def zone_geom(fc, field_id):
    return ee.Feature(fc.filter(ee.Filter.eq("field_id", field_id)).first()).geometry()


# ---------------------------------------------------------------------------
# Sentinel-2
# ---------------------------------------------------------------------------
def _scale_reflectance(img):
    return img.addBands(img.select(S2_BANDS).multiply(0.0001), overwrite=True)


def _mask_clouds(img):
    """Cloud Score+ mask, plus snow where the region has it.

    Cloud Score+ scores cloud and haze; it does not reliably flag snow, and
    snow has NDVI near zero, so an unmasked snowy January reads as a crop
    failure. The Sen2Cor scene classification (SCL) marks snow/ice as 11.
    """
    out = img.updateMask(img.select("cs").gte(CS_THRESHOLD))
    if region.MASK_SNOW:
        out = out.updateMask(img.select("SCL").neq(SCL_SNOW))
    return out


SAVI_L = 0.5                 # soil-adjustment factor (Huete 1988; 0.5 = intermediate cover)


def add_indices(img):
    """On scaled reflectance. NDVI/NDRE/NDMI/NDWI/MNDWI scale-invariant;
    EVI2/GCVI/SAVI not.

    Water indices, since "water-related indices" was the ask:
      NDMI  (B8, B11)  vegetation/canopy water content (Gao 1996)
      NDWI  (B3, B8)   open water, McFeeters 1996; > 0 is water
      MNDWI (B3, B11)  open water with built-up/bare-soil noise suppressed
                       (Xu 2006) — the better one for reservoirs here, where
                       bright bare soil gives NDWI false positives. MNDWI is
                       effectively 20 m (B11).
    """
    nir, red, green, re1, swir1 = "B8", "B4", "B3", "B5", "B11"
    ndvi = img.normalizedDifference([nir, red]).rename("NDVI")
    ndre = img.normalizedDifference([nir, re1]).rename("NDRE")
    ndmi = img.normalizedDifference([nir, swir1]).rename("NDMI")
    ndwi = img.normalizedDifference([green, nir]).rename("NDWI")
    mndwi = img.normalizedDifference([green, swir1]).rename("MNDWI")
    evi2 = img.expression("2.5 * (N - R) / (N + 2.4 * R + 1.0)",
                          {"N": img.select(nir), "R": img.select(red)}).rename("EVI2")
    gcvi = img.expression("(N / G) - 1.0",
                          {"N": img.select(nir), "G": img.select(green)}).rename("GCVI")
    savi = img.expression("(1 + L) * (N - R) / (N + R + L)",
                          {"N": img.select(nir), "R": img.select(red),
                           "L": SAVI_L}).rename("SAVI")
    return img.addBands([ndvi, ndre, ndmi, ndwi, mndwi, evi2, gcvi, savi])


def build_s2(aoi, start, end):
    """Cloud-masked S2 L2A with indices over aoi/time window."""
    cs_plus = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(aoi)
            .filterDate(start, end)
            .linkCollection(cs_plus, ["cs"])
            .map(_mask_clouds)
            .map(_scale_reflectance)
            .map(add_indices))


def growing_season_ndvi(aoi, year, start_month=None, end_month=None):
    """Median NDVI over the growing season of `year` — the standard input for
    the thematic cross-tabs and the RUSLE cover factor. One image.

    Defaults to region.GS_MONTHS. A season that wraps New Year (Iran: Nov-May)
    starts in year-1, so 2026 means Nov 2025 - May 2026.
    """
    gs = (start_month, end_month) if start_month and end_month else None
    s, e = region.season_window(year, gs)
    return build_s2(aoi, s, e).select("NDVI").median().rename("NDVI")


# ---------------------------------------------------------------------------
# Zonal extraction
# ---------------------------------------------------------------------------
def to_df(fc):
    """FeatureCollection -> pandas DataFrame (properties only)."""
    import pandas as pd
    rows = [f["properties"] for f in fc.getInfo()["features"]]
    return pd.DataFrame(rows)
