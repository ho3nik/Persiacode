"""
Watershed monitoring — terrain & hydrology theme.

The gap this closes: every layer in the original stack was optical greenness or
moisture. MoA's own map sheets are DEM-shaded, carry a stream network with
stream-order coding, and mark proposed check-dam sites — i.e. the questions they
actually ask are topographic and hydrological. This module supplies that theme.

What you get:
  elevation, slope (degrees AND percent), aspect, hillshade   <- Copernicus DEM 30 m
  upstream drainage area, height-above-nearest-drainage (HAND),
  topographic wetness index (TWI), stream mask                <- MERIT Hydro 90 m

Two resolutions on purpose. Slope/aspect come from the 30 m DEM because slope is
what terracing and the erosion model need at field scale. Flow accumulation and
HAND come from MERIT Hydro because Earth Engine has NO flow-routing operator —
you cannot derive drainage area from a DEM inside EE, and MERIT Hydro is the
best global pre-routed product. Its 90 m grid is honest for Mehandus (7,105 ha,
~9,000 cells) and coarse for Adi_Tsenaf (172 ha, ~200 cells) — read HAND/TWI as
indicative there, and prefer MoA's own surveyed stream lines if they share them.

Slope classes follow the FAO / Ethiopian-highlands SWC breaks that the regional
conservation guidelines are written around (terracing decisions change at 8%,
15%, 30%, 50%).

Usage:
    import core, terrain
    core.init()
    aoi = core.watersheds()
    t = terrain.image(aoi)                     # multiband terrain image
    stats = terrain.zonal(aoi, t)              # per-watershed table (EE FC)

Requires: earthengine-api
"""

import ee

COP_DEM = "COPERNICUS/DEM/GLO30_2024_1"   # GLO30 (unsuffixed) is deprecated
SRTM = "USGS/SRTMGL1_003"
MERIT = "MERIT/Hydro/v1_0_1"

# Slope classes (percent). Break points used by FAO/MoA SWC guidance.
SLOPE_BREAKS = [2, 5, 8, 15, 30, 50]
SLOPE_LABELS = ["0-2% flat", "2-5% gentle", "5-8% sloping", "8-15% moderate",
                "15-30% steep", "30-50% very steep", ">50% extreme"]

# Stream definition: MERIT upstream area (km2) above this is treated as channel.
# 0.5 km2 keeps the 1st-order gullies that check dams actually sit on.
STREAM_MIN_UPA_KM2 = 0.5


def dem(source="copernicus"):
    """Elevation image with a real projection attached.

    Copernicus GLO-30 ships as an ImageCollection; mosaicking drops the
    projection, and ee.Terrain.slope on a projection-less image silently returns
    garbage (it falls back to 1 degree/pixel). setDefaultProjection is the fix
    and is NOT optional.
    """
    if source == "srtm":
        return ee.Image(SRTM).select("elevation").rename("elevation")
    return (ee.ImageCollection(COP_DEM).select("DEM").mosaic()
            .setDefaultProjection("EPSG:3857", None, 30)
            .rename("elevation"))


def image(aoi=None, source="copernicus"):
    """Multiband terrain+hydrology image. Bands:
       elevation, slope (deg), slope_pct, aspect, hillshade,
       upa (km2), hand (m), twi, stream (0/1), slope_class (1..7)
    """
    el = dem(source)
    slope_deg = ee.Terrain.slope(el).rename("slope")
    aspect = ee.Terrain.aspect(el).rename("aspect")
    hillshade = ee.Terrain.hillshade(el).rename("hillshade")
    # tan(deg) -> rise/run -> percent
    slope_pct = slope_deg.multiply(3.141592653589793 / 180).tan() \
                         .multiply(100).rename("slope_pct")

    mh = ee.Image(MERIT)
    upa = mh.select("upa").rename("upa")            # upstream area, km2
    hand = mh.select("hnd").rename("hand")          # height above nearest drainage, m
    stream = upa.gte(STREAM_MIN_UPA_KM2).rename("stream")

    # TWI = ln(a / tan(beta)); a = upslope area per unit contour width.
    # upa is km2 -> m2; divide by cell width (90 m) for specific catchment area.
    # Caveat: a 3-arcsec MERIT cell is ~89 m wide at Eritrea's 15N but ~73-75 m
    # east-west at Iran's 36-38N; dividing by 90 m makes the specific catchment
    # area too small there, so TWI reads about 0.18 LOW (ln 90/75). The
    # erosion LS factor uses the same 90 m but is mostly capped at 100 m.
    # tan(beta) floored so flat cells don't divide by zero.
    tanb = slope_deg.multiply(3.141592653589793 / 180).tan().max(0.001)
    twi = upa.multiply(1e6).divide(90).divide(tanb).log().rename("twi")

    sc = ee.Image(len(SLOPE_BREAKS) + 1)
    for i, b in enumerate(reversed(SLOPE_BREAKS)):
        sc = sc.where(slope_pct.lt(b), len(SLOPE_BREAKS) - i)
    slope_class = sc.rename("slope_class").toInt()

    out = ee.Image.cat([el, slope_deg, slope_pct, aspect, hillshade,
                        upa, hand, twi, stream, slope_class])
    return out.clip(aoi.geometry()) if aoi is not None else out


def zonal(aoi, terr=None, scale=30):
    """Per-watershed terrain summary: mean/min/max elevation, mean & p90 slope,
    mean HAND/TWI, and stream length proxy. Returns an ee.FeatureCollection."""
    t = terr if terr is not None else image(aoi)
    base = t.select(["elevation", "slope_pct", "twi", "hand"])
    red = (ee.Reducer.mean()
           .combine(ee.Reducer.minMax(), sharedInputs=True)
           .combine(ee.Reducer.percentile([90]), sharedInputs=True))
    stats = base.reduceRegions(collection=aoi, reducer=red, scale=scale)

    # Stream cells -> length proxy (cells x 90 m), and relief.
    stream_px = t.select("stream").selfMask().reduceRegions(
        collection=aoi, reducer=ee.Reducer.count(), scale=90)
    lookup = ee.Dictionary.fromLists(
        stream_px.aggregate_array("field_id"),
        stream_px.aggregate_array("count"))

    def finish(f):
        n = ee.Number(lookup.get(f.get("field_id"), 0))
        return f.set({
            "stream_km": n.multiply(90).divide(1000),
            "relief_m": ee.Number(f.get("elevation_max")).subtract(f.get("elevation_min")),
        })

    return stats.map(finish)


def slope_class_area(aoi, terr=None, scale=30):
    """Hectares per slope class, per watershed — the table that tells MoA how
    much of each catchment is terraceable vs too steep to cultivate."""
    t = terr if terr is not None else image(aoi)
    px_ha = ee.Image.pixelArea().divide(1e4)
    img = px_ha.addBands(t.select("slope_class"))
    red = ee.Reducer.sum().group(groupField=1, groupName="slope_class")

    def per_zone(f):
        d = img.reduceRegion(reducer=red, geometry=f.geometry(), scale=scale,
                             maxPixels=1e10, bestEffort=True)
        return f.set("groups", d.get("groups"))

    return aoi.map(per_zone)


# Viewer layers — plug straight into ndvi_webviewer.build_explorer.
ELEV_PALETTE = ["#f7fcb9", "#addd8e", "#41ab5d", "#238443", "#005a32", "#8c510a", "#543005"]
SLOPE_PALETTE = ["#ffffcc", "#c7e9b4", "#7fcdbb", "#41b6c4", "#2c7fb8", "#253494"]
TWI_PALETTE = ["#8c510a", "#dfc27d", "#f6e8c3", "#c7eae5", "#5ab4ac", "#01665e"]
HAND_PALETTE = ["#08306b", "#2171b5", "#6baed6", "#c6dbef", "#f7f7f7"]

LAYERS = [
    {"key": "Elevation (m)", "slug": "elev", "bands": ["elevation"],
     "palette": ELEV_PALETTE, "min": 500, "max": 2500, "static": True},
    {"key": "Slope (%)", "slug": "slope", "bands": ["slope_pct"],
     "palette": SLOPE_PALETTE, "min": 0, "max": 60, "static": True},
    {"key": "Wetness index (TWI)", "slug": "twi", "bands": ["twi"],
     "palette": TWI_PALETTE, "min": 2, "max": 14, "static": True},
    {"key": "Height above drainage (m)", "slug": "hand", "bands": ["hand"],
     "palette": HAND_PALETTE, "min": 0, "max": 120, "static": True},
]
